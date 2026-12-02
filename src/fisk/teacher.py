"""One compressed teacher target contract for offline and live inference."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from fisk.artifacts import json_digest, tensor_digest, utc_now, write_json
from fisk.data import read_records
from fisk.tokens import Sequence, load_tokenizer, reference_sequence, tokenizer_digest


def compressed_distribution(logits: torch.Tensor, top_k: int, temperature: float) -> dict[str, torch.Tensor]:
    if not 0 < top_k < logits.shape[-1] or temperature <= 0:
        raise ValueError("Require 0 < top_k < vocabulary size and temperature > 0")
    scaled = logits.float() / temperature
    normalizer = scaled.logsumexp(-1)
    values, indices = scaled.topk(top_k, dim=-1)
    tail_logits = scaled.clone().scatter_(-1, indices, -torch.inf)
    return {
        "indices": indices.cpu().contiguous(),
        "log_probs": (values - normalizer.unsqueeze(-1)).cpu().contiguous(),
        "tail_log_prob": (tail_logits.logsumexp(-1) - normalizer).cpu().contiguous(),
    }


def topk_tail_kl(
    logits: torch.Tensor, targets: dict[str, torch.Tensor], temperature: float,
) -> torch.Tensor:
    scaled = logits.float() / temperature
    indices = targets["indices"].to(logits.device)
    log_q = targets["log_probs"].to(logits.device)
    log_q_tail = targets["tail_log_prob"].to(logits.device)
    if indices.shape[:-1] != scaled.shape[:-1] or indices.shape != log_q.shape:
        raise ValueError("Soft targets are not aligned to student prediction positions")
    if indices.shape[-1] >= scaled.shape[-1] or log_q_tail.shape != scaled.shape[:-1]:
        raise ValueError("Invalid Top-k size or tail shape")
    if (indices < 0).any() or (indices >= scaled.shape[-1]).any():
        raise ValueError("Teacher token IDs outside student vocabulary")
    if (indices.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Duplicate Top-k token IDs")
    mass = log_q.exp().sum(-1) + log_q_tail.exp()
    if not torch.isfinite(mass).all() or not torch.allclose(mass, torch.ones_like(mass), atol=2e-5):
        raise ValueError("Teacher category probabilities must sum to one")
    normalizer = scaled.logsumexp(-1)
    log_p = scaled.gather(-1, indices) - normalizer.unsqueeze(-1)
    log_p_tail = scaled.scatter(-1, indices, -torch.inf).logsumexp(-1) - normalizer
    main = torch.where(log_q.isfinite(), log_q.exp() * (log_q - log_p), 0).sum(-1)
    tail = torch.where(log_q_tail.isfinite(), log_q_tail.exp() * (log_q_tail - log_p_tail), 0)
    # No T^2 multiplier: this metric is the categorical KL of temperature-scaled distributions.
    return main + tail


class Teacher:
    """Frozen HF teacher, hosted in an explicit Ray resource allocation when online."""

    def __init__(self, model_path: str, top_k: int, temperature: float) -> None:
        self.model_path = model_path
        self.top_k = top_k
        self.temperature = temperature
        self.tokenizer = load_tokenizer(model_path)
        self.tokenizer_hash = tokenizer_digest(self.tokenizer)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.vocab_size = int(self.model.get_output_embeddings().weight.shape[0])
        # Identify actual weights, including local checkpoints whose directory name is reused.
        hashes = [(name, tensor_digest(value)) for name, value in self.model.named_parameters()]
        self.fingerprint = json_digest(hashes)

    def metadata(self) -> dict[str, object]:
        return {
            "format": "fisk-topk-tail-v1", "teacher": self.model_path,
            "teacher_fingerprint": self.fingerprint, "tokenizer": self.tokenizer_hash,
            "top_k": self.top_k, "temperature": self.temperature,
            "vocab_size": self.vocab_size,
        }

    @torch.no_grad()
    def predict(self, sequences: list[Sequence]) -> list[dict[str, torch.Tensor]]:
        result = []
        device = self.model.get_input_embeddings().weight.device
        for sequence in sequences:
            ids = torch.tensor([sequence.ids], device=device)
            logits = self.model(input_ids=ids, use_cache=False).logits[0, :-1]
            target = compressed_distribution(logits, self.top_k, self.temperature)
            target["token_ids"] = torch.tensor(sequence.ids, dtype=torch.long)
            target["answer_mask"] = torch.arange(len(sequence.ids) - 1) >= sequence.prompt_length - 1
            result.append(target)
        return result


class TeacherCache:
    def __init__(self, root: str, tokenizer_hash: str, model: str, top_k: int, temperature: float) -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text("utf-8"))
        expected = {
            "format": "fisk-topk-tail-v1", "tokenizer": tokenizer_hash,
            "teacher": model, "top_k": top_k, "temperature": temperature,
        }
        if any(self.manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Teacher cache model, tokenizer or distribution configuration mismatch")

    def predict(self, sequences: list[Sequence]) -> list[dict[str, torch.Tensor]]:
        result = []
        for sequence in sequences:
            key = sequence.fingerprint()
            entry = self.manifest["samples"].get(sequence.sample_id)
            if entry is None or entry["sequence_fingerprint"] != key:
                raise ValueError(f"Missing or stale teacher target for {sequence.sample_id}")
            tensors = load_file(str(self.root / entry["file"]), device="cpu")
            expected_keys = {"indices", "log_probs", "tail_log_prob", "token_ids", "answer_mask"}
            if set(tensors) != expected_keys:
                raise ValueError("Incomplete teacher cache tensors")
            if any(tensor_digest(t) != entry["hashes"][name] for name, t in tensors.items()):
                raise ValueError(f"Corrupted teacher target for {sequence.sample_id}")
            if tensors["token_ids"].tolist() != sequence.ids:
                raise ValueError("Teacher cache token sequence mismatch")
            result.append(tensors)
        return result


def export_teacher(
    model: str, student: str, data: str, destination: str,
    top_k: int = 64, temperature: float = 1.0, max_length: int = 2048,
) -> None:
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    teacher = Teacher(model, top_k, temperature)
    tokenizer = load_tokenizer(student)
    if tokenizer_digest(tokenizer) != teacher.tokenizer_hash:
        raise ValueError("Teacher and student tokenizers differ")
    samples = {}
    for row in read_records(data, {"train"}):
        sequence = reference_sequence(row, tokenizer, max_length)
        tensors = teacher.predict([sequence])[0]
        filename = hashlib.sha256(row.id.encode()).hexdigest() + ".safetensors"
        save_file(tensors, str(root / filename))
        samples[row.id] = {
            "sequence_fingerprint": sequence.fingerprint(), "file": filename,
            "hashes": {name: tensor_digest(tensor) for name, tensor in tensors.items()},
        }
    write_json(root / "manifest.json", {
        **teacher.metadata(), "created_at": utc_now(), "samples": samples,
    })
