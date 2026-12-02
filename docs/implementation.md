# FISK-GRPO implementation

**Status: code written, not executed or tested.** No dependency installation, model inference,
curvature collection, training, evaluation or benchmark was run for this delivery. Commands
below are instructions for a later Linux/CUDA session, not evidence of successful execution.

## What is integrated

The implementation subclasses verl's `FSDPEngine` at commit
`769b3e600203af5257caad7b7cdb4588b75e4e2e`. It reuses model construction, FSDP2 wrapping,
FP32 optimizer parameters, BF16 forwards and gradient clipping. FISK supplies a synchronous
Ray controller, reference-prefix losses, clipped group-relative policy loss and the
post-optimizer projection. It does **not** run the stock verl PPO controller unchanged.
No upstream patch was needed at this pin; see `patches/README.md`.

Only dense causal text models, full-parameter updates, a single node and CUDA are in scope.
There is no LoRA, MoE, multimodal, sequence-parallel, asynchronous-rollout or EMA path.
Framework API compatibility and distributed execution remain unverified.

### Environment

Use a Linux machine with the CUDA/driver stack required by the pinned upstream environment.
The native packages and indexes are taken from **verl's own `uv.lock` and `pyproject.toml`**.
A dependency's `tool.uv` settings are not inherited by this project; the bootstrap command
therefore installs the upstream environment first, then installs FISK editable without
re-resolving that stack.

```bash
uv run --no-project scripts/bootstrap_verl.py --directory .deps/verl
.deps/verl/.venv/bin/python -m fisk.cli train --config configs/fisk.yaml
```

The bootstrap script only acts when explicitly invoked. It refuses an existing dirty or
wrong-version checkout. It does not run tests or launch training. The `training` extra in
this project's metadata records the integration dependency and principal version pins;
the bootstrap route is authoritative for upstream native wheels and transitive constraints.
No new FISK `uv.lock` was generated during this code-only delivery.

`actor_gpus`, `rollout_gpus`, model paths and data paths must be filled in. The template's
zero GPU counts and empty model deliberately fail validation. Resources are disjoint:

```text
required GPUs = actor_gpus
              + rollout_gpus, when mode=grpo
              + teacher.gpus, when objective=topk_tail_kl and teacher.source=online
```

Ray places the actors on one node. Actor ranks each own one GPU; vLLM owns a separate
tensor-parallel allocation, and a live frozen teacher owns a separate allocation.
No oversubscription, hidden colocation, memory-fit or throughput guarantee is provided.

## Data and preparation commands

All data entrypoints read local files. They do not discover or download datasets.
The general schema is one JSON object per line, or equivalent Parquet columns:

```json
{"id":"api-example-1","knowledge_id":"library.api","prompt":"Complete the call: ","answer":"library.api","split":"train","domain":"code","reward":{"type":"api_name"}}
```

- `id`: stable unique sample ID. `knowledge_id`: shared ID across contexts of the same knowledge.
- `split`: `train`, `calibration`, `test`, or `curvature` for old curvature records.
- `domain`: `code` or `math` for the protected distribution.
- `reward.type`: `api_name`, `exact`, or `numeric`. API matching accepts the leading API name
  at a token boundary, not a mention anywhere in the answer. Numeric scoring extracts a
  `####` answer when present, otherwise the final number. Exact code matching is a lexical
  metric, **not** execution correctness; generated programs are never executed.
- Prompts are supplied as rendered text. No automatic chat-template injection occurs.
  Prompt and answer are tokenized separately and concatenated; all training, caching and
  evaluation paths use that same boundary. Overlength answers are rejected, not truncated.
- IDs and normalized prompts cannot overlap across train, calibration, test and curvature
  roles. Sharing a knowledge ID between new training and unseen-context testing is intended.
  New supervision and old preservation must not encode contradictory targets.

Runtime timestamps use UTC ISO 8601. Model names alone are not artifact identities: curvature
files store hashes of anchor weights; teacher artifacts hash teacher weights, tokenization,
sample token IDs, masks, temperature and probability tensors.

### New API adapter

Source: [official code-completion dataset](https://github.com/princeton-pli/opd-objectives-analysis/tree/main/safety_calculator_code_experiments/data/code_completion).
The [author's README](https://github.com/princeton-pli/opd-objectives-analysis/tree/main/safety_calculator_code_experiments#dataset)
describes 96 APIs, five contexts per API, and fields `prompt`, `continuation`, `call_suffix`,
`api`, `lib`, `task_name`. Supply the original `prompts.jsonl` locally:

```bash
.deps/verl/.venv/bin/python -m fisk.cli convert-api \
  --source /data/source/prompts.jsonl --output data/api.jsonl --seed 42
```

The adapter requires five contexts per API and makes a deterministic 3/1/1
train/calibration/test split **inside each API**. It supervises `continuation`, the API name;
it does not append `call_suffix` and pretend to evaluate a complete program. These are
unseen usage contexts, not guaranteed pure paraphrases, unseen APIs or compositional tasks.
The paper's model/teacher choices are not automatically selected, and release dates alone
do not establish that a user-chosen student does not know an API.

### Old curvature

Supply independent old code and math questions, each with a reference answer and a
`curvature` split. Reference answers are not used as score labels during curvature fitting.

```bash
.deps/verl/.venv/bin/python -m fisk.cli prepare-curvature \
  --model /models/student-base --data data/old-curvature.jsonl \
  --output artifacts/old-curvature --rank 128 --code-weight 0.5
```

This preparation path uses one unsharded FP32 model on `--device` (default `cuda:0`), CPU
factor accumulation and CPU eigendecomposition. The preparation model must fit that
device; this is separate from the sharded training path. It generates frozen base
trajectories, then draws a fresh conditional token label at each visited prefix and
backpropagates **one score at a time**. It does not square a batch-summed gradient.
By default each domain gets half the weight and positions are uniform within a domain.

For an internal non-shared linear weight, `A` averages input outer products across prefix positions;
`S` sums the adjoint outer products for the selected conditional score. The product of
their weighted expectations is a specified K-FAC approximation: it drops cross-position
terms and factor correlations. Top-rank eigensystems are retained; all other trainable
parameters use conditional-score diagonal Fisher. The vocabulary output head always uses
diagonal Fisher to avoid a vocabulary-squared covariance. Shared weights are counted once.

Preparation is intentionally a transparent reference implementation, not a fast estimator.
Per-token backward passes, full CPU factor matrices, diagonal tensors and eigensolvers
can be expensive. There is no claim of minute-scale preparation or bounded host memory.
Each artifact includes per-parameter coverage, shapes, hashes, zero threshold, domain weights,
token counts and units (`nat/token`).

### Soft teacher targets

Teacher and student tokenizers, token ID mappings and output vocabulary sizes must match.
The teacher is a supplied frozen checkpoint; this project does not train or automatically
certify its knowledge. Both live and offline modes use reference-answer prefixes.

```bash
.deps/verl/.venv/bin/python -m fisk.cli export-teacher \
  --model /models/frozen-teacher --student /models/student-base \
  --data data/api.jsonl --output artifacts/teacher --top-k 64 --temperature 1
```

Set `objective: topk_tail_kl`. For offline targets set `teacher.source: offline`,
`teacher.model` to the export identity and `teacher.cache` to the cache directory.
For live targets set `teacher.source: online`, `teacher.model` and `teacher.gpus`.

The objective is the KL between K retained token categories and a single tail category:

$$L=\sum_{i\in K}q_i\log(q_i/p_i)+q_{\rm tail}\log(q_{\rm tail}/p_{\rm tail}).$$

The student's tail uses the **teacher's retained token set**. This is a coarsened KL,
not full-vocabulary forward KL. The tail is calculated with masked logsumexp, not an
unstable subtraction from one. The reported loss has no implicit temperature-squared
multiplier. The cache stores token IDs, prediction-position targets, answer masks and
content hashes. Default CE instead uses point-target token cross-entropy; the objectives
are selectable, not silently added together.

## Update, projection and recovery semantics

`mode: supervised` runs reference batches without rollout; `mode: grpo` runs the full loop.
Binary group rewards determine routing. Mixed groups use population-standardized group
advantages and a clipped token probability ratio, with response-length normalization per
sequence. Behavior log-probabilities come from vLLM's processed distribution, with top-p=1,
top-k disabled, no reward shaping and no extra reference-KL penalty. SFT and RL have
separate AdamW states; the SFT schedule is constant and the RL schedule uses the pinned
engine's constant schedule. Projection does not reset moments on a successful step.

All actor ranks execute the same number of micro-forwards. Incomplete batches are padded
with zero-weight replicas, and losses are normalized using globally reduced real-token
counts for supervision or real-sequence counts for GRPO. Zero-signal rounds never step an
optimizer, so momentum and weight decay cannot create an unrequested update.

After each optimizer substep, the projector uses cumulative `candidate - theta0` and one
global multiplier across K-FAC and diagonal blocks. Full parameters are materialized one
at a time; the implementation does not gather the entire model on GPU. Canonical tensors
are counted once, not summed repeatedly across data-parallel replicas. For transparency,
the initial implementation performs spectral algebra in CPU FP64 and keeps diagonal
coordinates on host memory; it is not optimized for throughput.

- `projection.mode: fisher`: fixed approximate functional budget. Zero budget removes only
  retained positive-curvature coordinates; the numerical tolerance is reported explicitly.
- `projection.mode: euclidean`: cumulative parameter-norm budget; its units are not KL units.
- `projection.mode: none`: ordinary updates; Fisher costs are still observable.

The accepted cost is recomputed after FP32 parameter writeback. Numerical rejection restores
the previous local parameter shards and the active optimizer state on all participating
ranks, then stops. This does not recover a crashed process or a failed NCCL collective;
those are job failures and require a previous completed checkpoint.

Once a round has finished GRPO and optional injection, accepted weights are streamed to
vLLM, inside its reload lifecycle, before the next generation. A policy-version gate rejects
stale or partial rollout weights. Prefix caching is disabled. A partially synchronized
rollout is never accepted as a completed checkpoint.

Checkpoints contain actor shards, both optimizers/schedulers, driver sampling order/cursor,
FIFO buffer ages, RNG states, policy version and data/teacher/curvature/config fingerprints.
The completion marker is written last. Resume requires the same GPU topology and training
configuration; it re-synchronizes vLLM from accepted actor weights. It does not claim
bitwise-identical future vLLM samples across different software or hardware. Checkpoint
`.pt` files are trusted local artifacts, not a format for untrusted third-party inputs.

## Measurements and outstanding runtime acceptance

`calibration_data` and `test_data` evaluate new knowledge. `old_calibration_data` and
`old_test_data` independently evaluate old code/math records. Missing paths mean those
measurements are omitted, not that retention has passed. Old calibration/test prompts
must not appear in the curvature estimator's data.

Metrics distinguish projection cost, cumulative norm, injection loss, routing fractions,
buffer age, teacher-forced answer NLL/token accuracy, greedy answer accuracy and its
change from the frozen base. Code exact-match accuracy is not unit-test pass rate.
Direct KL is full-vocabulary KL on **greedy base-generated prefixes of each evaluation
question**; curvature preparation uses sampled base prefixes. The distinct prefix estimators
are explicitly named and must not be described as an exact population KL guarantee.
Forgetting baselines are obtained by temporarily restoring fixed base shards, then restoring
accepted current shards without changing optimizer states.

No measurement listed above has been produced by this delivery. The following checks are
documented for a later authorized validation session, and were **not run**:

1. Import/dependency compatibility and launch of two FSDP2 workers with the pinned stack.
2. Projection feasibility/KKT checks for zero, inactive and positive budgets, including
   diagonal fallback, tied parameters, replicated counting and FP32 writeback.
3. Offline/live target equality, tokenizer and token-mask rejection, normalized tail mass.
4. All-correct/all-wrong/mixed routing, zero-signal no-op, stale-buffer and rollout handling.
5. Actor/vLLM weight agreement after both update types and numerical rollback.
6. Save/resume identity checks, both optimizers and RNG restoration, incomplete checkpoint rejection.
7. Matched-fit mechanism experiments and independent old-task evaluation, including negative results.

The existing V2 remains the research specification. Its baseline uses offline hard targets;
the optional live frozen teacher and coarsened soft target are implementation extensions
chosen in the subsequent interview. Neither extension is evidence that the theory holds.
