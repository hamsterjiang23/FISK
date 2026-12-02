"""Validated run configuration. Paths and resource counts are deliberately required."""

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class ProjectionConfig:
    mode: Literal["fisher", "euclidean", "none"] = "fisher"
    budget: float = 0.001
    absolute_tolerance: float = 1e-10
    relative_tolerance: float = 1e-6
    max_iterations: int = 100


@dataclass
class TeacherConfig:
    source: Literal["offline", "online"] = "offline"
    model: str = ""
    cache: str = ""
    gpus: int = 1
    top_k: int = 64
    temperature: float = 1.0


@dataclass
class RunConfig:
    model: str
    train_data: str
    curvature: str
    output: str
    actor_gpus: int
    rollout_gpus: int
    mode: Literal["supervised", "grpo"] = "grpo"
    objective: Literal["ce", "topk_tail_kl"] = "ce"
    calibration_data: str = ""
    test_data: str = ""
    old_calibration_data: str = ""
    old_test_data: str = ""
    resume: str = ""
    seed: int = 42
    rounds: int = 100
    prompt_batch_size: int = 16
    generations: int = 8
    max_length: int = 2048
    max_new_tokens: int = 64
    buffer_batch_size: int = 16
    injection_steps: int = 1
    grpo_epochs: int = 1
    grpo_mini_batch_size: int = 32
    sft_lr: float = 1e-5
    grpo_lr: float = 1e-6
    weight_decay: float = 0.0
    clip_grad: float = 1.0
    clip_ratio: float = 0.2
    sampling_temperature: float = 1.0
    checkpoint_every: int = 25
    evaluate_every: int = 25
    rollout_memory_fraction: float = 0.8
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)

    def validate(self) -> None:
        for name in ("model", "train_data", "curvature", "output"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be supplied")
        positive = (
            "actor_gpus", "rounds", "prompt_batch_size", "max_length", "max_new_tokens",
            "buffer_batch_size", "injection_steps", "grpo_epochs", "grpo_mini_batch_size",
            "checkpoint_every", "evaluate_every",
        )
        for name in positive:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("rollout_gpus", "generations", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "sampling_temperature", "clip_ratio", "sft_lr", "grpo_lr", "clip_grad",
            "weight_decay", "rollout_memory_fraction",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.mode not in ("supervised", "grpo"):
            raise ValueError("mode must be supervised or grpo")
        if self.objective not in ("ce", "topk_tail_kl"):
            raise ValueError("Unknown injection objective")
        if self.mode == "grpo" and (self.rollout_gpus < 1 or self.generations < 2):
            raise ValueError("GRPO requires rollout GPUs and generations >= 2")
        if self.sampling_temperature <= 0 or self.clip_ratio <= 0:
            raise ValueError("Sampling temperature and clip ratio must be positive")
        if self.projection.mode not in ("fisher", "euclidean", "none"):
            raise ValueError("Unknown projection mode")
        if self.projection.budget < 0:
            raise ValueError("Budget must be nonnegative")
        if not math.isfinite(self.projection.budget):
            raise ValueError("Budget must be finite; use projection.mode=none to disable")
        if (
            self.projection.absolute_tolerance <= 0
            or self.projection.relative_tolerance <= 0
            or not math.isfinite(self.projection.absolute_tolerance)
            or not math.isfinite(self.projection.relative_tolerance)
            or type(self.projection.max_iterations) is not int
            or self.projection.max_iterations < 1
        ):
            raise ValueError("Root tolerances and iteration limit must be positive")
        if not 0 < self.rollout_memory_fraction < 1:
            raise ValueError("rollout_memory_fraction must be between zero and one")
        if min(self.sft_lr, self.grpo_lr, self.clip_grad) <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer configuration")
        if self.objective == "topk_tail_kl":
            if self.teacher.source not in ("offline", "online"):
                raise ValueError("Unknown teacher source")
            if not self.teacher.model:
                raise ValueError("Teacher model identity is required, including offline mode")
            if self.teacher.source == "offline" and not self.teacher.cache:
                raise ValueError("Offline soft targets require a cache")
            if (
                type(self.teacher.gpus) is not int or self.teacher.gpus < 1
                or type(self.teacher.top_k) is not int or self.teacher.top_k < 1
                or not math.isfinite(self.teacher.temperature) or self.teacher.temperature <= 0
            ):
                raise ValueError("Invalid teacher configuration")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def load_config(path: str) -> RunConfig:
    with Path(path).open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Expected a YAML mapping")
    config = RunConfig(
        **{
            **raw,
            "projection": ProjectionConfig(**raw.get("projection", {})),
            "teacher": TeacherConfig(**raw.get("teacher", {})),
        }
    )
    config.validate()
    return config
