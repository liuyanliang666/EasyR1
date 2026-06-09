# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is EasyR1

EasyR1 is a clean fork of veRL for RL training of vision language models (VLMs). It supports GRPO, DAPO, Reinforce++, ReMax, RLOO, GSPO, CISPO algorithms on Qwen2-VL/Qwen2.5-VL/Qwen3-VL and text-only models. Built on Ray for distributed training and vLLM SPMD mode for rollout.

## Common Commands

```bash
pip install -e .                    # Install in dev mode
pip install -e ".[dev]"             # Install with dev deps (pre-commit, ruff)
make quality                        # Lint check (ruff check + format check)
make style                          # Auto-fix lint issues
make test                           # Run all tests: pytest -vv tests/
pytest -vv tests/test_dataset.py    # Run a single test
make license                        # Check license headers
python3 scripts/model_merger.py --local_dir checkpoints/easy_r1/exp_name/global_step_1/actor  # Merge FSDP checkpoint to HF format
```

## Training Entry Point

Training launches via `python3 -m verl.trainer.main` with a base config YAML overridden by CLI args:

```bash
python3 -m verl.trainer.main config=examples/config.yaml data.train_files=... worker.rollout.n=5 ...
```

Shell scripts in `examples/` are the standard way to launch experiments (e.g. `bash examples/qwen2_5_vl_7b_geo3k_grpo.sh`).

## Architecture

- `verl/trainer/main.py` → entry point, loads config
- `verl/trainer/ray_trainer.py` → main training loop orchestrating workers via Ray
- `verl/trainer/core_algos.py` → RL algorithm implementations (GRPO advantage computation, GAE, etc.)
- `verl/trainer/data_loader.py` → dataset loading and batch construction
- `verl/workers/` → worker implementations:
  - `actor/dp_actor.py` → policy model (FSDP-based data parallel)
  - `rollout/vllm_rollout_spmd.py` → vLLM-based generation in SPMD mode
  - `reward/function.py` → calls user-defined reward functions
  - `critic/` → value model (used by PPO, not GRPO)
  - `fsdp_workers.py` → combines actor/critic/ref/rollout into Ray workers

## Adding a New Task

1. Create a Jinja2 prompt template in `examples/format_prompt/` (formats dataset fields into chat messages)
2. Create a reward function in `examples/reward_function/` with a `compute_score(reward_input: dict) -> dict` function
3. Create a shell script in `examples/` referencing the base `examples/config.yaml` with task-specific overrides
4. Prepare dataset as JSONL with fields matching `data.prompt_key`, `data.answer_key`, `data.image_key`

## Reward Functions

- `reward_type=batch`: reward function receives a list of all samples (e.g. math tasks)
- `reward_type=sequential`: reward function receives one sample at a time (e.g. sequential decision tasks like ALFRED)
- Return dict must include `"overall"` key; other keys are logged as metrics

## ALFRED Task (sequential action prediction)

The main custom task in this fork. A VLM predicts the next discrete action for a household robot from a first-person RGB image — optionally augmented with a reconstructed top-down occupancy map and/or a textual history summary. Exactly one JSON action per turn, wrapped in `<think>...</think> <answer>[{...}]</answer>`.

### Action schema

- Navigation (parameter = direction string): `Move:{forward|backward}`, `Rotate:{left|right}`, `Look:{up|down}`
- Interaction (parameter = 2D pixel point `[x, y]` in the **600×600 first-person image**): `PickupObject`, `PutObject`, `OpenObject`, `CloseObject`, `ToggleObjectOn`, `ToggleObjectOff`, `SliceObject`

### Data pipeline (raw ALFRED → trainer JSONL)

1. **Convert**: `scripts/data/convert_alfred_to_dataset.py --alfred-root <dir> --output <jsonl>` walks `augmented_traj_data.json` trials and emits records with `prompt`, `images` (paths relative to `--alfred-root`), `answer`, `trial_id`, `low_idx`, plus optional `gt_bbox` / `gt_point` / `depth_images` / `instance_masks`. See `scripts/data/README.md` for the full flag list.
2. **Top-down map (optional)**: pass `--include-topdown-images` — generator lives in `scripts/data/alfred_topdown.py`. Switch the prompt template to `examples/format_prompt/alfred_topdown.jinja`.
3. **Downsample (optional)**: `scripts/data/downsample_alfred_actions.py` rebalances over-represented nav actions; `count_alfred_point_actions.py` gives the diagnostic histogram.
4. **Teacher summaries (optional, distillation)**: run one of the `generate_summaries*.py` scripts (see "Teacher-generated offline data" below) to append a `<summary>` field per step, then train with the matching summary template (`alfred_summary.jinja`, `alfred_summary_v3.jinja`, or `alfred_summary_v4.jinja`).

At training time set `data.image_dir=<ALFRED_ROOT>` to the same path used during conversion (paths in `images` are resolved relative to it — see `verl/utils/dataset.py:211`).

### Prompt templates (`examples/format_prompt/alfred*.jinja`)

Five variants, in increasing order of context richness. Pick the one that matches the fields in your JSONL and whether you have teacher summaries.

- `alfred.jinja` — **baseline**. One first-person RGB + task text. Model outputs `<think>...</think> <answer>[{...}]</answer>`. Use when the dataset has no top-down map and no summary field. Matched by the smoke-test script.
- `alfred_topdown.jinja` — same as baseline, but expects **two images**: first-person + reconstructed top-down occupancy map (blue arrow = robot pose/heading; white = obstacles, black = free space). Required when the JSONL was built with `--include-topdown-images`. Matched by the full training script.
- `alfred_summary.jinja` — adds a free-form history-summary loop. Consumes Jinja vars `held_object`, `last_action`, `prev_summary` (injected from the dataset row) and auto-switches between 1-image and 2-image layouts via `images | length`. Model is asked to emit a fresh `<summary>...</summary>` before `<think>` / `<answer>`, so the summary is carried forward across steps.
- `alfred_summary_v3.jinja` — same inputs as `alfred_summary.jinja` but with a **strict `<summary>` schema**: `<progress>` is a monotonic 4-state checklist (`[done] / [current] / [ready] / [todo]`) over the planned sub-goals, and `<spatial>` is 2–4 sentences on position, explored layout, tracked objects (carried forward once observed), blocked paths, and landmarks. This is the target output distribution for the distillation setup below.
- `alfred_summary_v4.jinja` — same runtime inputs as v3, but `<progress>` is natural-language task-progress prose instead of a strict checklist. Pair this with `generate_summaries_v4.py`, whose teacher labels progress retrospectively using the current step's ground-truth action while still describing the pre-action state.

The student's `<answer>` section is identical across all four — the reward function only parses that block, so swapping templates does not require reward-function changes.

### Teacher-generated offline data (distillation pipeline)

To teach the student to emit the spatial-memory summary used by `alfred_summary*.jinja`, a strong teacher VLM (default `gpt-4o`) is called step-by-step over converted trajectories to write high-quality summaries offline. The student then trains to reproduce that format on the same first-person + top-down inputs.

- **`scripts/data/generate_summaries.py` (v1, high_descs-driven)**: for each step, programmatically renders a `<progress>` checklist from the dataset's gold `high_descs` + `high_idx`, then asks the teacher to write `<spatial>` given task / previous action / held object / prev-summary / current image (+ top-down). Appends a `<summary>` field to each record. Flags: `--input` / `--output` JSONL, `--image-dir` (usually `<ALFRED_ROOT>`), `--model`, `--base-url` / `--api-key` (OpenAI-compatible), `--dry-run` (print prompts only), `--no-topdown`, `--resume` (skip keys already in output), `--max-trials` (debug).
- **`scripts/data/generate_summaries_v2.py` (v2, teacher self-plans)**: avoids leaking gold sub-goals. Calls the teacher once per trial to produce `teacher_subgoals` (3–8 ordered items) from the task + first image, then at each step the teacher also emits `current_subgoal_idx` alongside `<spatial>`; the progress checklist is rendered from the teacher's own plan. Adds `teacher_subgoals` and `teacher_current_idx` fields to each record. Full design, prompts, resume logic, and edge-case rules are in `scripts/data/teacher_pipeline_plan.md`.
- **`scripts/data/generate_summaries_v3.py` (v3, four-state sub-goal tracking)**: same two-phase (plan → per-step) structure as v2, but replaces the single `current_subgoal_idx` with a **four-state label per sub-goal** (`done` / `current` / `ready` / `todo`). At each step the teacher emits a `<subgoal_status>` block (one line per sub-goal) plus `<spatial>`; `ready` lets the checklist flag "target already spotted, awaiting its turn" (e.g. the lamp seen while searching for the alarm clock). Per-index rank is enforced to be monotonically non-decreasing across steps, `current` always sits at the earliest non-`done` sub-goal, and interaction sub-goals can only flip to `done` when the *most recent* action is the matching interaction action. Output records add `teacher_subgoal_status` (the per-step status list) alongside the v2 fields. Same CLI flags as v2 plus `--fallback-to-high-descs` (use dataset `high_descs` when the plan call fails). Pair with `alfred_summary_v3.jinja`.
- **`scripts/data/generate_summaries_v4.py` (v4, natural-language retrospective progress)**: keeps the v3 two-phase teacher self-plan, but the per-step teacher sees the current step's ground-truth action as an expert next action for retrospective labeling. It outputs `<progress>` directly as 1–3 sentences of natural-language pre-action progress plus `<spatial>`, with no `<subgoal_status>` block or checklist rendering. Output records keep `teacher_subgoals` and add `expert_next_action` for debugging. Same CLI flags as v3. Pair with `alfred_summary_v4.jinja`.
- **`scripts/data/count_alfred_point_actions.py`** helps audit the interaction/nav action distribution before/after downsampling.

Typical offline-data flow: `convert_alfred_to_dataset.py` (with `--include-topdown-images`) → `downsample_alfred_actions.py` → `generate_summaries_v4.py` → train with `alfred_summary_v4.jinja`. v1/v2/v3 are kept for backwards-compat; use v3 if you specifically want strict four-state checklist labels.

### Reward (`examples/reward_function/alfred.py:compute_score`)

**Must** run with `worker.reward.reward_type=sequential` — it raises `ValueError` otherwise. Parses the `<answer>` JSON, compares against `ground_truth`, and returns:

- `action_type_reward`: 1 if action type matches.
- `action_param_reward`: nav → 1 if direction matches; interaction → binary "point inside `gt_bbox`" when `gt_bbox` is present, else linear distance reward from `gt_point` (`max_dist=150`px). `gt_bbox` is in **300×300 annotation space**; predicted points are rescaled from 600×600 model space via env vars `ALFRED_MODEL_IMAGE_{WIDTH,HEIGHT}` / `ALFRED_ANNOTATION_{WIDTH,HEIGHT}`.
- `format_reward`: presence/order of `<think>`/`<answer>` tags and action-schema correctness.
- `point_reward`: only emitted for interaction-type ground truths (so the averaged metric stays meaningful).
- `overall = 0.1 * format_reward + 0.9 * (0.5 * action_type_reward + 0.5 * action_param_reward)`.

Every call appends a debug entry to `$REWARD_LOG_PATH` (default `reward_debug.jsonl` in CWD) — handy for diagnosing model outputs, but delete it periodically.

### Training scripts

- `examples/qwen2_5_vl_7b_alfred_grpo.sh` — full 8-GPU GRPO run with the top-down prompt, KL loss on, rollout `n=8`.
- `examples/qwen2_5_vl_7b_alfred_grpo_smoke.sh` — 1-GPU, 1-step end-to-end smoke test using the plain `alfred.jinja` template. Use this to validate new dataset JSONLs, reward edits, or prompt changes before scaling.

## Key Config Parameters

- `worker.rollout.n` → number of samples per prompt (GRPO group size)
- `worker.rollout.temperature` → sampling temperature
- `data.rollout_batch_size` → total samples per rollout step (n_prompts × n)
- `worker.actor.global_batch_size` → batch size for policy update
- `algorithm.adv_estimator` → algorithm choice: grpo, dapo, reinforce, remax, rloo, gspo, cispo
- `algorithm.disable_kl` / `algorithm.use_kl_loss` → KL divergence control

## Code Style

Ruff with line-length 119, target Python 3.9. Run `make style` before committing.
