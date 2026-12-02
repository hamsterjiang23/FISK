"""The sole verl boundary. No monkey patches or changes to upstream model code."""

import importlib.metadata
import json
import math
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist
from verl.trainer.config import CheckpointConfig
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

from fisk import VERL_COMMIT
from fisk.artifacts import CurvatureStore, pack_state, restore_optimizer
from fisk.config import RunConfig
from fisk.geometry import FSDP2Parameters, Projector, collective_success
from fisk.teacher import topk_tail_kl
from fisk.tokens import Sequence, tokenizer_digest


def require_pinned_verl() -> None:
    distribution = importlib.metadata.distribution("verl")
    direct = distribution.read_text("direct_url.json")
    if direct:
        info = json.loads(direct)
        if info.get("vcs_info", {}).get("commit_id") == VERL_COMMIT:
            return
    import verl

    source = Path(verl.__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Install the locked verl VCS dependency") from error
    if sha != VERL_COMMIT or dirty:
        raise RuntimeError(f"Expected clean verl commit {VERL_COMMIT}, found {sha}")


def constant_learning_rate(step: int) -> float:
    return 1.0


class FISKEngine(FSDPEngine):
    """verl model construction/optimizer machinery with an explicit projected exit.

    Regular padded single-sequence forwards deliberately avoid fused logits kernels,
    token packing and sequence parallelism, so both objectives share exact token masks.
    """

    def __init__(self, config: RunConfig) -> None:
        require_pinned_verl()
        self.fisk_config = config
        model = HFModelConfig(
            path=config.model, use_remove_padding=False, use_fused_kernels=False,
            enable_gradient_checkpointing=False, lora_rank=0, trust_remote_code=False,
            override_config={"attn_implementation": "sdpa"},
        )
        hf = model.hf_config
        if getattr(hf, "num_local_experts", 0) or getattr(hf, "num_experts", 0):
            raise ValueError("MoE models are outside this implementation")
        if getattr(hf, "vision_config", None) is not None:
            raise ValueError("Multimodal models are outside this implementation")
        engine = FSDPEngineConfig(
            strategy="fsdp2", model_dtype="fp32", use_torch_compile=False,
            use_remove_padding=False, use_fused_kernels=False, fsdp_size=-1,
            mixed_precision={"param_dtype": "bf16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
            param_offload=False, optimizer_offload=False, offload_policy=False,
        )
        optimizer = FSDPOptimizerConfig(
            lr=config.grpo_lr, weight_decay=config.weight_decay, clip_grad=config.clip_grad,
            total_training_steps=config.rounds * config.grpo_epochs,
        )
        super().__init__(model, engine, optimizer, CheckpointConfig())
        self.initialize()
        self.module.eval()  # Disable dropout for behavior log-probs and score comparisons.
        self.access = FSDP2Parameters(self.module)
        self.store = CurvatureStore(config.curvature)
        self.tokenizer_hash = tokenizer_digest(model.tokenizer)
        if self.tokenizer_hash != self.store.manifest["tokenizer"]:
            raise ValueError("Base tokenizer differs from curvature tokenizer")
        self.projector = Projector(self.access, self.store, config.projection)
        self.optimizers = {"grpo": self.optimizer}
        self.schedulers = {"grpo": self.lr_scheduler}
        self.optimizers["sft"] = torch.optim.AdamW(
            self.module.parameters(), lr=config.sft_lr, weight_decay=config.weight_decay,
        )
        self.schedulers["sft"] = torch.optim.lr_scheduler.LambdaLR(
            self.optimizers["sft"], constant_learning_rate,
        )
        self.branch = "grpo"
        self.projection_metrics: dict[str, float] = {}

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", torch.cuda.current_device())

    def logits(self, sequence: Sequence) -> torch.Tensor:
        ids, _ = sequence.tensors(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.module(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        return output.logits[0, :-1].float()

    def select_branch(self, branch: str) -> None:
        self.branch = branch
        self.optimizer = self.optimizers[branch]
        self.lr_scheduler = self.schedulers[branch]

    def optimizer_step(self) -> float:
        before_parameters = self.access.snapshot()
        before_optimizer = pack_state(self.optimizer.state_dict())
        error: Exception | None = None
        grad_norm = float("nan")
        try:
            grad_norm = float(super().optimizer_step())
            if not math.isfinite(grad_norm):
                raise FloatingPointError("Non-finite gradient norm; update rejected")
        except Exception as caught:
            error = caught
        if collective_success(error is None, self.device):
            try:
                self.projection_metrics = self.projector.project()
            except Exception as caught:
                error = caught
        else:
            error = error or RuntimeError("Another actor rank rejected optimizer update")
        accepted = collective_success(error is None, self.device)
        if not accepted:
            self.access.restore(before_parameters)
            restore_optimizer(self.optimizer, before_optimizer)
            self.optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("FISK update rolled back on all ranks; training stopped") from error
        return grad_norm

    def update(
        self, sequences: list[Sequence], branch: str,
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> dict[str, float]:
        if not sequences:
            raise ValueError("Worker batches must be padded to equal nonzero lengths")
        self.select_branch(branch)
        self.module.eval()
        local_count = sum(
            sequence.weight * (len(sequence.ids) - sequence.prompt_length if branch == "sft" else 1)
            for sequence in sequences
        )
        denominator = torch.tensor(local_count, dtype=torch.float64, device=self.device)
        dist.all_reduce(denominator)
        if denominator.item() == 0:
            return {"update/skipped": 1.0}
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for index, sequence in enumerate(sequences):
            logits = self.logits(sequence)
            ids, mask = sequence.tensors(self.device)
            if branch == "sft":
                if self.fisk_config.objective == "ce":
                    per_token = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none")
                else:
                    if targets is None:
                        raise ValueError("Soft objective requires teacher targets")
                    if (
                        targets[index]["token_ids"].tolist() != sequence.ids
                        or not torch.equal(targets[index]["answer_mask"].to(mask.device), mask)
                    ):
                        raise ValueError("Teacher token sequence or answer mask mismatch")
                    per_token = topk_tail_kl(logits, targets[index], self.fisk_config.teacher.temperature)
                total = per_token[mask].sum()
            else:
                log_probs = (logits / self.fisk_config.sampling_temperature).log_softmax(-1)
                chosen = log_probs.gather(-1, ids[0, 1:, None]).squeeze(-1)[mask]
                old = torch.tensor(sequence.old_log_probs, dtype=torch.float32, device=self.device)
                if old.shape != chosen.shape:
                    raise ValueError("Behavior log-probabilities must cover every response token")
                ratio = (chosen - old).exp()
                clipped = ratio.clamp(1 - self.fisk_config.clip_ratio, 1 + self.fisk_config.clip_ratio)
                total = -torch.minimum(ratio * sequence.advantage, clipped * sequence.advantage).mean()
            weighted = total * sequence.weight
            (weighted * dist.get_world_size() / denominator).backward()
            loss_sum += float(weighted.detach())
        norm = self.optimizer_step()
        self.lr_scheduler.step()
        loss_tensor = torch.tensor(loss_sum, dtype=torch.float64, device=self.device)
        dist.all_reduce(loss_tensor)
        return {
            "loss": float(loss_tensor / denominator), "grad_norm": norm,
            **self.projection_metrics,
        }
