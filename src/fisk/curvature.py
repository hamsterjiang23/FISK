"""Offline conditional-score Fisher and explicitly approximate sequence K-FAC."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from fisk.artifacts import json_digest, save_parameter, utc_now, write_json
from fisk.data import read_records, records_digest
from fisk.tokens import load_tokenizer, tokenizer_digest


class FactorCollector:
    """For a single token score: A averages prefix uses, S sums their adjoints.

    The factor product drops cross-position terms and factor correlations. Diagonal
    fallback uses the actual full conditional-score gradient before squaring.
    """

    def __init__(self, model: torch.nn.Module, excluded_weights: set[int]) -> None:
        aliases: dict[int, list[str]] = {}
        for name, parameter in model.named_parameters(remove_duplicate=False):
            aliases.setdefault(id(parameter), []).append(name)
        self.factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.weight: float = 0.0
        for name, module in model.named_modules():
            if (
                isinstance(module, torch.nn.Linear)
                and id(module.weight) not in excluded_weights
                and len(aliases[id(module.weight)]) == 1
            ):
                key = f"{name}.weight" if name else "weight"
                self.handles.append(module.register_forward_hook(self._hook(key)))

    def _hook(
        self, name: str,
    ) -> Callable[[torch.nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
        def forward(
            module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor,
        ) -> None:
            if not torch.is_grad_enabled() or self.weight == 0:
                return
            activation = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).double().cpu()
            weight = self.weight

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                adjoint = gradient.detach().reshape(-1, gradient.shape[-1]).double().cpu()
                a = activation.T @ activation / activation.shape[0]
                s = adjoint.T @ adjoint
                if name not in self.factors:
                    self.factors[name] = (torch.zeros_like(a), torch.zeros_like(s))
                self.factors[name][0].add_(a, alpha=weight)
                self.factors[name][1].add_(s, alpha=weight)
                return gradient

            output.register_hook(backward)

        return forward

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def eigensystem(matrix: torch.Tensor, rank: int, zero_threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    values, vectors = torch.linalg.eigh((matrix + matrix.T) * 0.5)
    values = values.clamp_min(0)
    values[values <= zero_threshold] = 0
    count = min(rank, len(values))
    return values[-count:].contiguous(), vectors[:, -count:].contiguous()


def prepare_curvature(
    model_path: str,
    data_path: str,
    destination: str,
    rank: int = 128,
    zero_threshold: float = 1e-12,
    max_new_tokens: int = 64,
    seed: int = 42,
    code_weight: float = 0.5,
    device: str = "cuda:0",
) -> None:
    if rank < 1 or zero_threshold < 0 or not 0 < code_weight < 1:
        raise ValueError("Invalid curvature configuration")
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=False)
    rows = read_records(data_path, {"curvature"})
    if {row.domain for row in rows} != {"code", "math"}:
        raise ValueError("Curvature data must contain exactly code and math domains")
    torch.manual_seed(seed)
    tokenizer = load_tokenizer(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32).to(device)
    model.eval()
    model.gradient_checkpointing_disable()
    parameters = dict(model.named_parameters(remove_duplicate=True))
    # A vocabulary-sized output covariance would be quadratic in vocabulary size.
    # Cover the output head with diagonal Fisher even when it is not tied.
    collector = FactorCollector(model, {id(model.get_output_embeddings().weight)})
    diagonal: dict[str, torch.Tensor] = {}
    prefixes: list[dict[str, object]] = []
    counts = {"code": 0, "math": 0}
    # Freeze old contexts with base-generated trajectories, not reference answer labels.
    for row in rows:
        ids = tokenizer.encode(row.prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            generated = model.generate(
                ids, do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
            )[0].tolist()
        start = ids.shape[1]
        for position in range(start, len(generated)):
            prefixes.append({"id": row.id, "domain": row.domain, "ids": generated[:position]})
            counts[row.domain] += 1
    if min(counts.values()) == 0:
        raise ValueError("Both domains need generated conditional-score positions")
    domain_weights = {"code": code_weight, "math": 1 - code_weight}
    try:
        for prefix in prefixes:
            domain = str(prefix["domain"])
            collector.weight = domain_weights[domain] / counts[domain]
            ids = torch.tensor([prefix["ids"]], device=device, dtype=torch.long)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
            sample = torch.multinomial(logits.softmax(-1), 1)
            score = logits.log_softmax(-1)[sample].sum()
            score.backward()
            for name, parameter in parameters.items():
                if name in collector.factors:
                    continue
                if name not in diagonal:
                    diagonal[name] = torch.zeros(parameter.shape, dtype=torch.float64)
                if parameter.grad is not None:
                    diagonal[name].add_(
                        parameter.grad.detach().double().cpu().square(), alpha=collector.weight,
                    )
    finally:
        collector.close()
    entries: dict[str, object] = {}
    for name, parameter in parameters.items():
        tensors = {"anchor": parameter.detach().float().cpu()}
        if name in collector.factors:
            a, s = collector.factors[name]
            tensors["a"], tensors["u_a"] = eigensystem(a, rank, zero_threshold)
            tensors["s"], tensors["u_s"] = eigensystem(s, rank, zero_threshold)
        else:
            values = diagonal[name]
            values[values <= zero_threshold] = 0
            tensors["diagonal"] = values
        entries[name] = save_parameter(target, name, tensors)
    manifest = {
        "format": "fisk-curvature-v1", "created_at": utc_now(), "model": model_path,
        "tokenizer": tokenizer_digest(tokenizer), "parameters": entries,
        "units": "nat/token", "data_fingerprint": records_digest(rows),
        "curvature_ids": [row.id for row in rows],
        "curvature_prompt_hashes": [hashlib.sha256(" ".join(row.prompt.split()).encode()).hexdigest() for row in rows],
        "domain_weights": domain_weights, "position_counts": counts,
        "rank": rank, "zero_threshold": zero_threshold, "seed": seed,
        "kfac_approximation": "E[mean_prefix(a*aT)] x E[sum_prefix(s*sT)]; cross-position terms omitted",
    }
    manifest["fingerprint"] = json_digest(manifest)
    write_json(target / "prefixes.json", prefixes)
    write_json(target / "manifest.json", manifest)
