"""Synchronous FISK orchestration over actual verl FSDP2 training engines."""

import copy
import hashlib
import json
import math
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any

import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from fisk import VERL_COMMIT
from fisk.artifacts import CurvatureStore, json_digest, utc_now, write_json
from fisk.config import RunConfig
from fisk.data import Record, read_records, records_digest, reward_value, validate_disjoint
from fisk.teacher import Teacher, TeacherCache
from fisk.tokens import Sequence, load_tokenizer, reference_sequence, tokenizer_digest
from fisk.workers import ActorWorker, RolloutWorker


def shard_sequences(sequences: list[Sequence], workers: int) -> tuple[list[list[Sequence]], int]:
    padded = list(sequences)
    if not padded:
        return [[] for _ in range(workers)], 0
    while len(padded) % workers:
        duplicate = copy.deepcopy(padded[-1])
        duplicate.weight = 0.0
        padded.append(duplicate)
    size = len(padded) // workers
    return [padded[index * size:(index + 1) * size] for index in range(workers)], len(sequences)


class Runner:
    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.tokenizer = load_tokenizer(config.model)
        self.tokenizer_hash = tokenizer_digest(self.tokenizer)
        self.train = read_records(config.train_data, {"train"})
        self.by_id = {row.id: row for row in self.train}
        self.calibration = read_records(config.calibration_data, {"calibration"}) if config.calibration_data else []
        self.test = read_records(config.test_data, {"test"}) if config.test_data else []
        self.old_calibration = read_records(config.old_calibration_data, {"calibration"}) if config.old_calibration_data else []
        self.old_test = read_records(config.old_test_data, {"test"}) if config.old_test_data else []
        validate_disjoint({
            "train": self.train, "calibration": self.calibration, "test": self.test,
            "old_calibration": self.old_calibration, "old_test": self.old_test,
        })
        self.curvature = CurvatureStore(config.curvature)
        curvature_ids = set(self.curvature.manifest["curvature_ids"])
        curvature_prompts = set(self.curvature.manifest["curvature_prompt_hashes"])
        for row in self.train + self.calibration + self.test + self.old_calibration + self.old_test:
            prompt_hash = hashlib.sha256(" ".join(row.prompt.split()).encode()).hexdigest()
            if row.id in curvature_ids or prompt_hash in curvature_prompts:
                raise ValueError(f"Curvature data overlaps training/evaluation: {row.id}")
        self.references = {row.id: reference_sequence(row, self.tokenizer, config.max_length) for row in self.train}
        self.buffer: OrderedDict[str, int] = OrderedDict()
        self.rng = random.Random(config.seed)
        self.order: list[int] = []
        self.cursor = 0
        self.round = 0
        self.version = 0
        self.handles: list[Any] = []
        self.actors: list[Any] = []
        self.rollout: Any = None
        self.teacher: Any = None
        self.teacher_identity: dict[str, object] = {}
        self.cache: TeacherCache | None = None
        self.pool: Any = None
        self.output = Path(config.output)
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / "run.json").exists() and not config.resume:
            raise ValueError("Output already contains a run; supply resume or a fresh directory")

    def setup(self) -> None:
        config = self.config
        if not ray.is_initialized():
            ray.init()
        teacher_gpus = config.teacher.gpus if config.objective == "topk_tail_kl" and config.teacher.source == "online" else 0
        rollout_gpus = config.rollout_gpus if config.mode == "grpo" else 0
        needed = config.actor_gpus + teacher_gpus + rollout_gpus
        if ray.cluster_resources().get("GPU", 0) < needed:
            raise ValueError(f"Need {needed} disjoint GPU slots for actor, rollout and live teacher")
        bundles = [{"GPU": 1, "CPU": 1} for _ in range(config.actor_gpus)]
        if rollout_gpus:
            bundles.append({"GPU": rollout_gpus, "CPU": 1})
        if teacher_gpus:
            bundles.append({"GPU": teacher_gpus, "CPU": 1})
        self.pool = placement_group(bundles, strategy="STRICT_PACK")
        ray.get(self.pool.ready(), timeout=120)

        def strategy(index: int) -> PlacementGroupSchedulingStrategy:
            return PlacementGroupSchedulingStrategy(
                placement_group=self.pool, placement_group_bundle_index=index,
                placement_group_capture_child_tasks=False,
            )

        worker_class = ray.remote(ActorWorker)
        for rank in range(config.actor_gpus):
            actor = worker_class.options(num_gpus=1, num_cpus=1, scheduling_strategy=strategy(rank)).remote(
                rank, config.actor_gpus, config,
            )
            self.actors.append(actor)
            self.handles.append(actor)
        port = ray.get(self.actors[0].reserve_port.remote())
        metadata = ray.get([actor.initialize.remote(port) for actor in self.actors])
        if any(meta != metadata[0] for meta in metadata):
            raise ValueError("Actor rank model/curvature metadata differ")
        self.names = metadata[0]["names"]
        if metadata[0]["tokenizer"] != self.tokenizer_hash:
            raise ValueError("Driver and actor tokenizer mismatch")
        next_bundle = config.actor_gpus
        if rollout_gpus:
            self.rollout = ray.remote(RolloutWorker).options(
                num_gpus=rollout_gpus, num_cpus=1, scheduling_strategy=strategy(next_bundle),
            ).remote(config)
            self.handles.append(self.rollout)
            next_bundle += 1
        if config.objective == "topk_tail_kl":
            if teacher_gpus:
                self.teacher = ray.remote(Teacher).options(
                    num_gpus=teacher_gpus, num_cpus=1, scheduling_strategy=strategy(next_bundle),
                ).remote(config.teacher.model, config.teacher.top_k, config.teacher.temperature)
                self.handles.append(self.teacher)
                self.teacher_identity = ray.get(self.teacher.metadata.remote())
                if self.teacher_identity["tokenizer"] != self.tokenizer_hash:
                    raise ValueError("Teacher and student tokenizers differ")
            else:
                self.cache = TeacherCache(
                    config.teacher.cache, self.tokenizer_hash, config.teacher.model,
                    config.teacher.top_k, config.teacher.temperature,
                )
                self.teacher_identity = {k: v for k, v in self.cache.manifest.items() if k not in ("samples", "created_at")}
            if self.teacher_identity["vocab_size"] != metadata[0]["vocab_size"]:
                raise ValueError("Teacher and student output vocabulary dimensions differ")
        self.identity = {
            "verl": VERL_COMMIT, "curvature": self.curvature.fingerprint,
            "train": records_digest(self.train), "calibration": records_digest(self.calibration),
            "test": records_digest(self.test), "teacher": self.teacher_identity,
            "old_calibration": records_digest(self.old_calibration),
            "old_test": records_digest(self.old_test),
            "config": {k: v for k, v in config.as_dict().items() if k not in ("output", "resume")},
        }
        if config.resume:
            self.load(config.resume)
        write_json(self.output / "run.json", {
            "created_at": utc_now(), "identity": self.identity,
            "runtime_validation": "not established by implementation delivery",
        })
        if self.rollout is not None:
            self.sync_weights()

    def sync_weights(self) -> None:
        ray.get(self.rollout.begin.remote())
        for name in self.names:
            values = ray.get([actor.weight.remote(name) for actor in self.actors])
            ray.get(self.rollout.weight.remote(name, values[0]))
        ray.get(self.rollout.finish.remote(self.version))

    def next_batch(self) -> list[Record]:
        if self.cursor >= len(self.order):
            self.order = list(range(len(self.train)))
            self.rng.shuffle(self.order)
            self.cursor = 0
        end = min(self.cursor + self.config.prompt_batch_size, len(self.order))
        rows = [self.train[index] for index in self.order[self.cursor:end]]
        self.cursor = end
        return rows

    def update(self, sequences: list[Sequence], branch: str) -> dict[str, float]:
        shards, _ = shard_sequences(sequences, len(self.actors))
        flat = [sequence for shard in shards for sequence in shard]
        targets = None
        if branch == "sft" and self.config.objective == "topk_tail_kl":
            targets = self.cache.predict(flat) if self.cache else ray.get(self.teacher.predict.remote(flat))
        size = len(shards[0])
        metrics = ray.get([
            actor.update.remote(shard, branch, None if targets is None else targets[i * size:(i + 1) * size])
            for i, (actor, shard) in enumerate(zip(self.actors, shards, strict=True))
        ])[0]
        self.version += 1
        self.log({"branch": branch, **metrics})
        return metrics

    def grpo_round(self, rows: list[Record]) -> None:
        prompts = [self.references[row.id].ids[:self.references[row.id].prompt_length] for row in rows]
        if any(len(prompt) + self.config.max_new_tokens > self.config.max_length for prompt in prompts):
            raise ValueError("Rollout prompt plus response allowance exceeds max_length")
        groups = ray.get(self.rollout.generate.remote(
            prompts, self.version, self.config.seed + self.round, self.config.generations,
        ))
        counts = {"all_wrong": 0, "mixed": 0, "all_correct": 0}
        mixed: list[Sequence] = []
        for row, prompt, group in zip(rows, prompts, groups, strict=True):
            if len(group) != self.config.generations or any(not response["ids"] for response in group):
                raise ValueError("Incomplete rollout group")
            for response in group:
                if (
                    len(response["ids"]) != len(response["log_probs"])
                    or any(not math.isfinite(value) for value in response["log_probs"])
                ):
                    raise ValueError("Missing or non-finite behavior log-probabilities")
            rewards = [
                reward_value(row, self.tokenizer.decode(response["ids"], skip_special_tokens=True))
                for response in group
            ]
            successes = sum(rewards)
            if successes == 0:
                counts["all_wrong"] += 1
                self.buffer.setdefault(row.id, self.round)
                continue
            self.buffer.pop(row.id, None)
            if successes == len(group):
                counts["all_correct"] += 1
                continue
            counts["mixed"] += 1
            mean = successes / len(group)
            std = math.sqrt(sum((value - mean) ** 2 for value in rewards) / len(group))
            for response, reward in zip(group, rewards, strict=True):
                mixed.append(Sequence(
                    row.id, prompt + response["ids"], len(prompt),
                    old_log_probs=response["log_probs"], advantage=(reward - mean) / std,
                ))
        if mixed:
            for _ in range(self.config.grpo_epochs):
                for begin in range(0, len(mixed), self.config.grpo_mini_batch_size):
                    self.update(mixed[begin:begin + self.config.grpo_mini_batch_size], "grpo")
        # No further use of this rollout after the injection branch begins.
        if len(self.buffer) >= self.config.buffer_batch_size:
            selected = list(self.buffer)[:self.config.buffer_batch_size]
            age = sum(self.round - self.buffer[key] for key in selected) / len(selected)
            for _ in range(self.config.injection_steps):
                self.update([self.references[key] for key in selected], "sft")
            for key in selected:
                del self.buffer[key]
            self.log({"buffer/consumed": len(selected), "buffer/mean_age": age})
        self.log({**{f"routing/{key}": value for key, value in counts.items()}, "buffer/size": len(self.buffer)})

    def evaluate(self, rows: list[Record], label: str) -> None:
        if not rows:
            return
        totals: dict[str, list[dict[str, float]]] = {}
        for offset in range(0, len(rows), self.config.actor_gpus):
            batch = rows[offset:offset + self.config.actor_gpus]
            sequences = [reference_sequence(row, self.tokenizer, self.config.max_length) for row in batch]
            shards, count = shard_sequences(sequences, len(self.actors))
            results = ray.get([actor.evaluate.remote(shard) for actor, shard in zip(self.actors, shards, strict=True)])
            results = [item for shard in results for item in shard][:count]
            for row, result in zip(batch, results, strict=True):
                completion = self.tokenizer.decode(result.pop("completion_ids"), skip_special_tokens=True)
                result["generation_accuracy"] = reward_value(row, completion)
                base_completion = self.tokenizer.decode(result.pop("base_completion_ids"), skip_special_tokens=True)
                result["base_generation_accuracy"] = reward_value(row, base_completion)
            for row, result in zip(batch, results, strict=True):
                totals.setdefault(row.domain, []).append(result)
        for domain, results in totals.items():
            metrics = {
                f"{label}/{domain}/base_greedy_prefix_kl_nat_per_token": sum(r["kl_sum"] for r in results) / sum(r["tokens"] for r in results),
                f"{label}/{domain}/answer_nll": sum(r["answer_nll"] for r in results) / len(results),
                f"{label}/{domain}/answer_token_accuracy": sum(r["answer_token_accuracy"] for r in results) / len(results),
            }
            if "generation_accuracy" in results[0]:
                metrics[f"{label}/{domain}/generation_accuracy"] = sum(r["generation_accuracy"] for r in results) / len(results)
                metrics[f"{label}/{domain}/base_generation_accuracy"] = sum(r["base_generation_accuracy"] for r in results) / len(results)
                metrics[f"{label}/{domain}/accuracy_change"] = (
                    metrics[f"{label}/{domain}/generation_accuracy"]
                    - metrics[f"{label}/{domain}/base_generation_accuracy"]
                )
            self.log(metrics)

    def log(self, metrics: dict[str, object]) -> None:
        entry = {"time": utc_now(), "round": self.round, "policy_version": self.version, **metrics}
        with (self.output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")

    def save(self) -> None:
        directory = self.output / f"checkpoint-{self.round:06d}"
        directory.mkdir(exist_ok=False)
        ray.get([actor.save.remote(str(directory.resolve())) for actor in self.actors])
        state = {
            "identity": json_digest(self.identity), "round": self.round, "version": self.version,
            "buffer": list(self.buffer.items()), "order": self.order, "cursor": self.cursor,
            "random": self.rng.getstate(),
        }
        write_json(directory / "controller.json", state)
        write_json(directory / "complete.json", {"complete": True, "created_at": utc_now()})

    def load(self, directory: str) -> None:
        path = Path(directory)
        if not (path / "complete.json").exists():
            raise ValueError("Incomplete checkpoint cannot be resumed")
        state = json.loads((path / "controller.json").read_text("utf-8"))
        if state["identity"] != json_digest(self.identity):
            raise ValueError("Resume configuration, data, teacher or curvature mismatch")
        ray.get([actor.load.remote(str(path.resolve())) for actor in self.actors])
        self.round, self.version = state["round"], state["version"]
        self.buffer = OrderedDict(state["buffer"])
        self.order, self.cursor = state["order"], state["cursor"]
        rng = state["random"]
        self.rng.setstate((rng[0], tuple(rng[1]), rng[2]))

    def run(self) -> None:
        try:
            self.setup()
            while self.round < self.config.rounds:
                before_version = self.version
                rows = self.next_batch()
                if self.config.mode == "supervised":
                    self.update([self.references[row.id] for row in rows], "sft")
                else:
                    self.grpo_round(rows)
                self.round += 1
                if self.rollout is not None and self.version != before_version:
                    self.sync_weights()
                if self.round % self.config.evaluate_every == 0:
                    self.evaluate(self.calibration, "calibration")
                    self.evaluate(self.old_calibration, "old_calibration")
                if self.round % self.config.checkpoint_every == 0:
                    self.save()
            self.evaluate(self.test, "test")
            self.evaluate(self.old_test, "old_test")
            if self.round % self.config.checkpoint_every != 0:
                self.save()
        finally:
            for handle in self.handles:
                ray.kill(handle, no_restart=True)
            if self.pool is not None:
                remove_placement_group(self.pool)
