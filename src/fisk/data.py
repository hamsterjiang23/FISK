"""Stable records and explicit splits; no automatic network access."""

import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Record:
    id: str
    knowledge_id: str
    prompt: str
    answer: str
    split: str
    domain: str
    reward: dict[str, str] = field(default_factory=lambda: {"type": "exact"})

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "Record":
        fields = ("id", "knowledge_id", "prompt", "answer", "split", "domain")
        if any(not isinstance(value.get(key), str) or not value[key] for key in fields):
            raise ValueError(f"Record requires nonempty strings: {fields}")
        reward = value.get("reward", {"type": "exact"})
        if not isinstance(reward, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in reward.items()
        ):
            raise ValueError("reward must be a string mapping")
        return cls(**{key: str(value[key]) for key in fields}, reward=dict(reward))


def read_records(path: str, splits: set[str] | None = None) -> list[Record]:
    source = Path(path)
    if source.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(source).to_pylist()
    else:
        with source.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    result = [Record.from_dict(row) for row in rows]
    if len({row.id for row in result}) != len(result):
        raise ValueError(f"Duplicate sample IDs in {path}")
    if splits is not None:
        result = [row for row in result if row.split in splits]
    if not result:
        raise ValueError(f"No records selected from {path}")
    return result


def validate_disjoint(groups: dict[str, list[Record]]) -> None:
    seen_ids: dict[str, str] = {}
    seen_prompts: dict[str, str] = {}
    for group, rows in groups.items():
        for row in rows:
            prompt = " ".join(row.prompt.split())
            for key, seen in ((row.id, seen_ids), (prompt, seen_prompts)):
                if key in seen and seen[key] != group:
                    raise ValueError(f"Data leakage between {seen[key]} and {group}: {row.id}")
                seen[key] = group


def records_digest(rows: list[Record]) -> str:
    payload = json.dumps([asdict(row) for row in rows], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def reward_value(row: Record, completion: str) -> float:
    kind = row.reward.get("type", "exact")
    if kind == "api_name":
        # Only the leading completion is accepted; mentioning the API elsewhere is not success.
        pattern = r"^\s*" + re.escape(row.answer) + r"(?=\s|\(|$)"
        return float(re.search(pattern, completion) is not None)
    if kind == "exact":
        return float(" ".join(completion.split()) == " ".join(row.answer.split()))
    if kind == "numeric":
        match = re.search(r"####\s*([-+\d.,]+)", completion)
        if match is None:
            matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", completion)
            candidate = matches[-1] if matches else ""
        else:
            candidate = match.group(1)
        try:
            return float(float(candidate.replace(",", "")) == float(row.answer.replace(",", "")))
        except ValueError:
            return 0.0
    raise ValueError(f"Unsupported reward type: {kind}; generated code is never executed")


def convert_api(source: str, destination: str, seed: int = 42) -> None:
    with Path(source).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["api"])].append(row)
    output: list[Record] = []
    for api, examples in sorted(groups.items()):
        if len(examples) != 5:
            raise ValueError(f"Expected five contexts for {api}, found {len(examples)}")
        examples.sort(key=lambda row: str(row["prompt"]))
        random.Random(f"{seed}:{api}").shuffle(examples)
        for index, example in enumerate(examples):
            split = "train" if index < 3 else ("calibration" if index == 3 else "test")
            prompt = str(example["prompt"])
            sample_id = hashlib.sha256(f"{api}\n{prompt}".encode()).hexdigest()[:24]
            output.append(Record(
                id=sample_id,
                knowledge_id=api,
                prompt=prompt,
                answer=str(example["continuation"]),
                split=split,
                domain="code",
                reward={"type": "api_name", "task": "unseen_api_context"},
            ))
    validate_disjoint({split: [r for r in output if r.split == split]
                       for split in ("train", "calibration", "test")})
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        for record in output:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
