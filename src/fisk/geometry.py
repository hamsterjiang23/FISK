"""Closest Euclidean projection of cumulative displacement onto one fixed budget."""

import math
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.distributed.fsdp import FSDPModule

from fisk.artifacts import CurvatureStore, tensor_digest
from fisk.config import ProjectionConfig


class ParameterAccess(Protocol):
    def names(self) -> list[str]: ...
    def full(self, name: str) -> torch.Tensor: ...
    def write(self, name: str, value: torch.Tensor) -> None: ...
    def snapshot(self) -> dict[str, torch.Tensor]: ...
    def restore(self, values: dict[str, torch.Tensor]) -> None: ...


class FSDP2Parameters:
    """Collect one named tensor at a time. Writes preserve FSDP2 Parameter identities."""

    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module
        self.parameters = dict(module.named_parameters(remove_duplicate=True))
        if any(not value.requires_grad for value in self.parameters.values()):
            raise ValueError("This adapter requires full-parameter training")

    def names(self) -> list[str]:
        return list(self.parameters)

    def reshard(self) -> None:
        # Inference may leave the root unsharded. Invalidate those views before read/write.
        for module in self.module.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

    def full(self, name: str) -> torch.Tensor:
        self.reshard()
        parameter = self.parameters[name]
        value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
        return value.detach().cpu().to(torch.float64)

    @torch.no_grad()
    def write(self, name: str, value: torch.Tensor) -> None:
        self.reshard()
        parameter = self.parameters[name]
        if isinstance(parameter, DTensor):
            full = value.to(device=parameter.device, dtype=parameter.dtype)
            sharded = distribute_tensor(full, parameter.device_mesh, parameter.placements)
            parameter.to_local().copy_(sharded.to_local())
        else:
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))

    def snapshot(self) -> dict[str, torch.Tensor]:
        self.reshard()
        return {
            name: (p.to_local() if isinstance(p, DTensor) else p).detach().cpu().clone()
            for name, p in self.parameters.items()
        }

    @torch.no_grad()
    def restore(self, values: dict[str, torch.Tensor]) -> None:
        self.reshard()
        if set(values) != set(self.parameters):
            raise ValueError("Checkpoint parameter coverage mismatch")
        for name, parameter in self.parameters.items():
            local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
            source = values[name]
            if source.shape != local.shape:
                raise ValueError(f"Shard shape changed for {name}; resume requires same topology")
            local.copy_(source.to(local.device, local.dtype))


@dataclass
class SpectralTerm:
    curvature: torch.Tensor
    coordinate: torch.Tensor

    def cost(self, damping: float | None) -> float:
        scale = retention(self.curvature, damping)
        return float((self.curvature * (self.coordinate * scale).square()).sum() * 0.5)


def retention(curvature: torch.Tensor, damping: float | None) -> torch.Tensor:
    if damping is None:
        return torch.ones_like(curvature)
    if damping == 0:
        return (curvature == 0).to(curvature.dtype)
    return damping / (curvature + damping)


def solve_budget(terms: list[SpectralTerm], config: ProjectionConfig) -> float | None:
    candidate = sum(term.cost(None) for term in terms)
    if not math.isfinite(candidate):
        raise FloatingPointError("Non-finite candidate budget")
    if candidate <= config.budget:
        return None
    if config.budget == 0:
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(config.max_iterations):
        if sum(term.cost(high) for term in terms) > config.budget:
            break
        high *= 2
    else:
        raise ArithmeticError("Could not bracket shared multiplier")
    tolerance = config.absolute_tolerance + config.relative_tolerance * config.budget
    for _ in range(config.max_iterations):
        midpoint = (low + high) / 2
        cost = sum(term.cost(midpoint) for term in terms)
        if not math.isfinite(cost):
            raise FloatingPointError("Non-finite root evaluation")
        if cost <= config.budget:
            low = midpoint
            if config.budget - cost <= tolerance:
                return low
        else:
            high = midpoint
    raise ArithmeticError("Shared multiplier did not converge within tolerance")


class Projector:
    def __init__(
        self, access: ParameterAccess, store: CurvatureStore, config: ProjectionConfig,
    ) -> None:
        self.access = access
        self.store = store
        self.config = config
        if set(access.names()) != set(store.names()):
            raise ValueError("Curvature must cover every unique trainable parameter")
        # Keep only each rank's anchor shards in memory; full tensors are streamed from artifacts.
        self.anchor_shards = access.snapshot()
        for name in access.names():
            full = access.full(name).float()
            if tensor_digest(full) != store.manifest["parameters"][name]["hashes"]["anchor"]:
                raise ValueError(f"Base weights do not match curvature: {name}")

    def _terms(self) -> tuple[list[SpectralTerm], float]:
        terms: list[SpectralTerm] = []
        norm = 0.0
        for name in self.access.names():
            tensors = self.store.load(name)
            displacement = self.access.full(name) - tensors["anchor"].double()
            if not torch.isfinite(displacement).all():
                raise FloatingPointError(f"Non-finite parameter: {name}")
            norm += float(displacement.square().sum())
            if self.config.mode == "euclidean":
                terms.append(SpectralTerm(torch.ones_like(displacement), displacement))
            elif "u_a" in tensors:
                coordinate = tensors["u_s"].double().T @ displacement @ tensors["u_a"].double()
                curvature = tensors["s"].double()[:, None] * tensors["a"].double()[None, :]
                terms.append(SpectralTerm(curvature, coordinate))
            else:
                terms.append(SpectralTerm(tensors["diagonal"].double(), displacement))
        return terms, math.sqrt(norm)

    @torch.no_grad()
    def project(self) -> dict[str, float]:
        terms, norm = self._terms()
        before = sum(term.cost(None) for term in terms)
        damping = None if self.config.mode == "none" else solve_budget(terms, self.config)
        if damping is not None:
            for name, term in zip(self.access.names(), terms, strict=True):
                tensors = self.store.load(name)
                anchor = tensors["anchor"].double()
                displacement = self.access.full(name) - anchor
                scale = retention(term.curvature, damping)
                if self.config.mode == "euclidean" or "u_a" not in tensors:
                    accepted = displacement * scale
                else:
                    removed = (1 - scale) * term.coordinate
                    accepted = displacement - tensors["u_s"].double() @ removed @ tensors["u_a"].double().T
                self.access.write(name, anchor + accepted)
        accepted_terms, accepted_norm = self._terms()
        after = sum(term.cost(None) for term in accepted_terms)
        tolerance = self.config.absolute_tolerance + self.config.relative_tolerance * self.config.budget
        if not math.isfinite(after):
            raise FloatingPointError("Non-finite accepted budget")
        if self.config.mode != "none" and after > self.config.budget + tolerance:
            raise ArithmeticError("Projection exceeds budget after parameter writeback")
        # Every rank visits the same unique full tensors: do not sum duplicated DP costs.
        return {
            "projection/candidate_cost": before,
            "projection/accepted_cost": after,
            "projection/active": float(damping is not None),
            "projection/lambda": -1.0 if damping is None else damping,
            "projection/candidate_norm": norm,
            "projection/accepted_norm": accepted_norm,
        }


def collective_success(success: bool, device: torch.device) -> bool:
    status = torch.tensor(int(success), dtype=torch.int32, device=device)
    if dist.is_initialized():
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
    return bool(status.item())
