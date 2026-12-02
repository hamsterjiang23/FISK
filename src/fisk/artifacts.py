"""Content-addressed, tensor-only artifacts; timestamps are UTC ISO 8601."""

import hashlib
import json
import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import torch
from torch.distributed.tensor import DTensor
from safetensors.torch import load_file, save_file


class ParameterEntry(TypedDict):
    file: str
    shape: list[int]
    kind: str
    hashes: dict[str, str]


class CurvatureManifest(TypedDict):
    format: str
    fingerprint: str
    tokenizer: str
    parameters: dict[str, ParameterEntry]
    curvature_ids: list[str]
    curvature_prompt_hashes: list[str]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def tensor_digest(tensor: torch.Tensor) -> str:
    data = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def pack_state(value: Any) -> Any:
    """Snapshot heterogeneous third-party optimizer state as local CPU tensors."""
    if isinstance(value, DTensor):
        return {
            "__fisk_shard__": value.to_local().detach().cpu().clone(),
            "shape": tuple(value.shape), "stride": value.stride(),
        }
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: pack_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [pack_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(pack_state(item) for item in value)
    return copy.deepcopy(value)


def unpack_state(value: Any, parameter: torch.Tensor) -> Any:
    if isinstance(value, dict) and "__fisk_shard__" in value:
        if not isinstance(parameter, DTensor):
            raise ValueError("Checkpoint expected a sharded parameter")
        return DTensor.from_local(
            value["__fisk_shard__"].to(parameter.device), parameter.device_mesh,
            parameter.placements, shape=torch.Size(value["shape"]), stride=value["stride"],
        )
    if isinstance(value, dict):
        return {key: unpack_state(item, parameter) for key, item in value.items()}
    if isinstance(value, list):
        return [unpack_state(item, parameter) for item in value]
    if isinstance(value, tuple):
        return tuple(unpack_state(item, parameter) for item in value)
    return value


def restore_optimizer(optimizer: torch.optim.Optimizer, packed: dict[str, Any]) -> None:
    for group, stored_group in zip(optimizer.param_groups, packed["param_groups"], strict=True):
        for parameter, parameter_id in zip(group["params"], stored_group["params"], strict=True):
            if parameter_id in packed["state"]:
                packed["state"][parameter_id] = unpack_state(packed["state"][parameter_id], parameter)
    optimizer.load_state_dict(packed)


def json_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


class CurvatureStore:
    """One file per canonical parameter; tied parameters appear exactly once."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.manifest: CurvatureManifest = json.loads((self.root / "manifest.json").read_text("utf-8"))
        if self.manifest.get("format") != "fisk-curvature-v1":
            raise ValueError("Unsupported curvature format")
        identity = dict(self.manifest)
        expected = identity.pop("fingerprint")
        if json_digest(identity) != expected:
            raise ValueError("Curvature manifest fingerprint mismatch")

    @property
    def fingerprint(self) -> str:
        return str(self.manifest["fingerprint"])

    def names(self) -> list[str]:
        return list(self.manifest["parameters"])

    def load(self, name: str) -> dict[str, torch.Tensor]:
        entry = self.manifest["parameters"][name]
        path = self.root / entry["file"]
        tensors = load_file(str(path), device="cpu")
        expected = {"anchor", "u_a", "u_s", "a", "s"} if entry["kind"] == "kfac" else {"anchor", "diagonal"}
        if set(tensors) != expected or set(entry["hashes"]) != expected:
            raise ValueError(f"Incomplete curvature coverage for {name}")
        for key, value in tensors.items():
            if tensor_digest(value) != entry["hashes"][key]:
                raise ValueError(f"Corrupted curvature tensor {name}:{key}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite curvature tensor {name}:{key}")
        if list(tensors["anchor"].shape) != entry["shape"]:
            raise ValueError(f"Curvature anchor shape mismatch: {name}")
        spectra = ("a", "s") if entry["kind"] == "kfac" else ("diagonal",)
        if any((tensors[key] < 0).any() for key in spectra):
            raise ValueError(f"Negative curvature: {name}")
        return tensors


def save_parameter(root: Path, name: str, tensors: dict[str, torch.Tensor]) -> ParameterEntry:
    filename = hashlib.sha256(name.encode()).hexdigest() + ".safetensors"
    tensors = {key: value.detach().contiguous().cpu() for key, value in tensors.items()}
    save_file(tensors, str(root / filename))
    return {
        "file": filename,
        "shape": list(tensors["anchor"].shape),
        "kind": "kfac" if "u_a" in tensors else "diagonal",
        "hashes": {key: tensor_digest(value) for key, value in tensors.items()},
    }
