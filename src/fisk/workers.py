"""Ray-owned resources. Collective actor methods must be issued to all ranks together."""

import os
import random
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from fisk import VERL_COMMIT
from fisk.artifacts import pack_state, restore_optimizer
from fisk.config import RunConfig
from fisk.tokens import Sequence


class ActorWorker:
    def __init__(self, rank: int, world_size: int, config: RunConfig) -> None:
        self.rank = rank
        self.world_size = world_size
        self.config = config
        self.reservation: socket.socket | None = None

    def reserve_port(self) -> int:
        self.reservation = socket.socket()
        self.reservation.bind(("127.0.0.1", 0))
        return int(self.reservation.getsockname()[1])

    def initialize(self, port: int) -> dict[str, object]:
        from fisk.verl_engine import FISKEngine

        if self.reservation is not None:
            self.reservation.close()
        os.environ.update(RANK=str(self.rank), WORLD_SIZE=str(self.world_size), LOCAL_RANK="0")
        torch.cuda.set_device(0)
        torch.manual_seed(self.config.seed)
        random.seed(self.config.seed + self.rank)
        np.random.seed(self.config.seed + self.rank)
        dist.init_process_group(
            "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=self.rank,
            world_size=self.world_size, timeout=timedelta(minutes=10),
        )
        self.engine = FISKEngine(self.config)
        return {
            "names": self.engine.access.names(), "tokenizer": self.engine.tokenizer_hash,
            "curvature": self.engine.store.fingerprint,
            "vocab_size": int(self.engine.module.get_output_embeddings().weight.shape[0]),
        }

    def update(
        self, sequences: list[Sequence], branch: str,
        targets: list[dict[str, torch.Tensor]] | None,
    ) -> dict[str, float]:
        return self.engine.update(sequences, branch, targets)

    def weight(self, name: str) -> torch.Tensor | None:
        value = self.engine.access.full(name).float()
        return value if self.rank == 0 else None

    def save(self, directory: str) -> None:
        state = {
            "format": "fisk-actor-v1", "verl": VERL_COMMIT,
            "world_size": self.world_size, "rank": self.rank,
            "curvature": self.engine.store.fingerprint,
            "parameters": self.engine.access.snapshot(),
            "optimizers": {key: pack_state(opt.state_dict()) for key, opt in self.engine.optimizers.items()},
            "schedulers": {key: scheduler.state_dict() for key, scheduler in self.engine.schedulers.items()},
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        }
        path = Path(directory) / f"actor-{self.rank}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def load(self, directory: str) -> None:
        # Only load checkpoints produced locally by this program, not untrusted pickle files.
        state = torch.load(Path(directory) / f"actor-{self.rank}.pt", map_location="cpu", weights_only=False)
        if (
            state["format"] != "fisk-actor-v1" or state["verl"] != VERL_COMMIT
            or state["world_size"] != self.world_size or state["rank"] != self.rank
            or state["curvature"] != self.engine.store.fingerprint
        ):
            raise ValueError("Checkpoint topology, verl or fixed curvature mismatch")
        self.engine.access.restore(state["parameters"])
        for branch, optimizer in self.engine.optimizers.items():
            restore_optimizer(optimizer, state["optimizers"][branch])
            self.engine.schedulers[branch].load_state_dict(state["schedulers"][branch])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])

    @torch.no_grad()
    def generate_greedy(self, sequence: Sequence) -> list[int]:
        prompt = torch.tensor([sequence.ids[:sequence.prompt_length]], device=self.engine.device)
        output = self.engine.module.generate(
            prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
            max_new_tokens=min(self.config.max_new_tokens, self.config.max_length - sequence.prompt_length),
            use_cache=False, synced_gpus=True,
            pad_token_id=self.engine.model_config.tokenizer.eos_token_id,
        )
        ids = output[0, sequence.prompt_length:].cpu().tolist()
        eos = self.engine.model_config.tokenizer.eos_token_id
        if eos in ids:
            ids = ids[:ids.index(eos) + 1]
        return ids

    @torch.no_grad()
    def evaluate(self, sequences: list[Sequence]) -> list[dict[str, object]]:
        """Greedy task output and full-vocabulary KL on deterministic base-generated prefixes.

        This calibration distribution uses greedy base trajectories, whereas curvature
        preparation samples them. Both are explicit, distinct fixed old-prefix estimators.
        """
        current_logits = [self.engine.logits(sequence).cpu() for sequence in sequences]
        completions = [self.generate_greedy(sequence) for sequence in sequences]
        snapshot = self.engine.access.snapshot()
        try:
            self.engine.access.restore(self.engine.projector.anchor_shards)
            base_sequences = []
            for sequence in sequences:
                answer = self.generate_greedy(sequence)
                base_sequences.append(Sequence(
                    sequence.sample_id, sequence.ids[:sequence.prompt_length] + answer,
                    sequence.prompt_length,
                ))
            base_logits = [self.engine.logits(sequence).cpu() for sequence in base_sequences]
        finally:
            self.engine.access.restore(snapshot)
        current_on_base = [self.engine.logits(sequence).cpu() for sequence in base_sequences]
        output = []
        for sequence, current, base, on_base, base_sequence, completion in zip(
            sequences, current_logits, base_logits, current_on_base, base_sequences, completions,
            strict=True,
        ):
            ids, mask = sequence.tensors(torch.device("cpu"))
            log_p = current.log_softmax(-1)
            log_q = base.log_softmax(-1)
            _, base_mask = base_sequence.tensors(torch.device("cpu"))
            kl = (log_q.exp() * (log_q - on_base.log_softmax(-1))).sum(-1)
            chosen = log_p.gather(-1, ids[0, 1:, None]).squeeze(-1)
            output.append({
                "kl_sum": float(kl[base_mask].sum()), "tokens": float(base_mask.sum()),
                "answer_nll": float(-chosen[mask].mean()),
                "answer_token_accuracy": float((current.argmax(-1)[mask] == ids[0, 1:][mask]).float().mean()),
                "completion_ids": completion,
                "base_completion_ids": base_sequence.ids[base_sequence.prompt_length:],
            })
        return output


def begin_reload(worker: Any) -> None:
    from vllm.model_executor.model_loader.reload import start_reload

    start_reload(worker.model_runner.model)


def load_weight(worker: Any, name: str, value: torch.Tensor) -> None:
    worker.model_runner.model.load_weights([(name, value.to(worker.device))])


def finish_reload(worker: Any) -> None:
    from vllm.model_executor.model_loader.reload import finish_reload as finalize

    finalize(worker.model_runner.model, worker.model_runner.model_config, worker.device)


class RolloutWorker:
    def __init__(self, config: RunConfig) -> None:
        from vllm import LLM

        self.config = config
        self.llm = LLM(
            model=config.model, dtype="bfloat16", tensor_parallel_size=config.rollout_gpus,
            distributed_executor_backend="mp", gpu_memory_utilization=config.rollout_memory_fraction,
            max_model_len=config.max_length, enforce_eager=True, enable_prefix_caching=False,
            trust_remote_code=False, logprobs_mode="processed_logprobs", generation_config="vllm",
        )
        self.version: int = -1
        self.syncing = False

    def begin(self) -> None:
        self.syncing = True
        self.llm.collective_rpc(begin_reload)

    def weight(self, name: str, value: torch.Tensor) -> None:
        if not self.syncing:
            raise RuntimeError("Weight update outside synchronization")
        self.llm.collective_rpc(load_weight, args=(name, value))

    def finish(self, version: int) -> None:
        self.llm.collective_rpc(finish_reload)
        self.version = version
        self.syncing = False

    def generate(
        self, prompts: list[list[int]], version: int, seed: int, generations: int,
    ) -> list[list[dict[str, list[int] | list[float]]]]:
        from vllm import SamplingParams

        if self.syncing or version != self.version:
            raise RuntimeError("Rollout weights are incomplete or stale")
        params = SamplingParams(
            n=generations, temperature=self.config.sampling_temperature,
            top_p=1.0, top_k=-1, max_tokens=self.config.max_new_tokens,
            seed=seed, detokenize=False, logprobs=1,
        )
        outputs = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False,
        )
        groups = []
        for output in outputs:
            group = []
            for completion in output.outputs:
                if completion.logprobs is None:
                    raise ValueError("vLLM did not return behavior log-probabilities")
                ids = list(completion.token_ids)
                log_probs = [
                    float(position[token].logprob)
                    for token, position in zip(ids, completion.logprobs, strict=True)
                ]
                group.append({"ids": ids, "log_probs": log_probs})
            groups.append(group)
        return groups
