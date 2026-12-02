"""Token alignment shared by teacher, actor, and caches."""

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from fisk.data import Record

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def load_tokenizer(path: str) -> "PreTrainedTokenizerBase":
    from verl.utils import hf_tokenizer

    return hf_tokenizer(path, use_fast=True, trust_remote_code=False)


@dataclass
class Sequence:
    sample_id: str
    ids: list[int]
    prompt_length: int
    weight: float = 1.0
    old_log_probs: list[float] | None = None
    advantage: float = 0.0

    def fingerprint(self) -> str:
        raw = json.dumps([self.sample_id, self.ids, self.prompt_length])
        return hashlib.sha256(raw.encode()).hexdigest()

    def tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 < self.prompt_length < len(self.ids):
            raise ValueError("Sequences need a nonempty prompt and response")
        ids = torch.tensor([self.ids], dtype=torch.long, device=device)
        mask = torch.arange(len(self.ids) - 1, device=device) >= self.prompt_length - 1
        return ids, mask


def tokenizer_digest(tokenizer: "PreTrainedTokenizerBase") -> str:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("A fast tokenizer is required for an exact tokenizer fingerprint")
    raw = {
        "backend": json.loads(backend.to_str()),
        "special_tokens": tokenizer.special_tokens_map,
        "chat_template": tokenizer.chat_template,
    }
    # These runtime batching settings do not change tokenization semantics.
    raw["backend"]["padding"] = None
    raw["backend"]["truncation"] = None
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def reference_sequence(
    row: Record, tokenizer: "PreTrainedTokenizerBase", max_length: int,
) -> Sequence:
    # Append explicitly tokenized targets: the same boundary is used by teacher and rollout.
    prompt = tokenizer.encode(row.prompt, add_special_tokens=True)
    answer = tokenizer.encode(row.answer, add_special_tokens=False)
    if not prompt or not answer:
        raise ValueError(f"Empty token sequence: {row.id}")
    ids = prompt + answer
    if len(ids) > max_length:
        raise ValueError(f"{row.id} exceeds max_length; silent target truncation is forbidden")
    return Sequence(row.id, ids, len(prompt))
