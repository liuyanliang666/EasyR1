"""Generate teacher summaries for ALFRED trajectories (self-decomposing subgoals, v2).

Differences vs ``generate_summaries.py`` (v1):

* The teacher decomposes the task into its own ordered sub-goal list ONCE per
  trial (Phase 1 ``call_teacher_plan``) instead of receiving the dataset's
  ``high_descs`` as a privileged plan.
* At each step the teacher outputs both ``current_subgoal_idx`` and the
  ``<spatial>`` content (Phase 2). Progress text is rendered programmatically
  from the teacher's own plan + idx (Phase 3).
* Dataset fields ``high_descs`` / ``high_idx`` are preserved in the output
  records but no longer drive progress; they are only used for optional
  offline sanity checks.

Usage:
    # Dry run (inspect prompts without calling API)
    python generate_summaries_v2.py --input data.jsonl --output out.jsonl --dry-run

    # Actually call teacher model
    python generate_summaries_v2.py --input data.jsonl --output out.jsonl --model gpt-4o

    # Resume from a partially completed output file
    python generate_summaries_v2.py --input data.jsonl --output out.jsonl --model gpt-4o --resume
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
from collections import deque
from typing import Any, Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INTERACTION_ACTIONS = {
    "PickupObject",
    "PutObject",
    "CloseObject",
    "OpenObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
}

NAVIGATION_ACTION_MAP = {
    "Move": {"forward", "backward"},
    "Rotate": {"left", "right"},
    "Look": {"up", "down"},
}

RECENT_ACTIONS_WINDOW = 3
MIN_SUBGOALS = 2
MAX_SUBGOALS = 8

# ---------------------------------------------------------------------------
# Image encoding
# ---------------------------------------------------------------------------


def encode_image_from_path(image_path: str, image_dir: str | None = None) -> str:
    """Encode an image file to base64 JPEG string."""
    if not image_path.startswith("/") and image_dir:
        image_path = os.path.join(image_dir, image_path)

    from PIL import Image

    pil_image = Image.open(image_path).convert("RGB")
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Progress & state tracking
# ---------------------------------------------------------------------------


def build_progress(subgoals: list[str], current_idx: int) -> str:
    """Render [done]/[current]/[todo] checklist from an arbitrary subgoal list."""
    lines = []
    for i, desc in enumerate(subgoals):
        if i < current_idx:
            lines.append(f"[done] {desc}")
        elif i == current_idx:
            lines.append(f"[current] {desc}")
        else:
            lines.append(f"[todo] {desc}")
    return "\n".join(lines)


def get_action_description(action: dict) -> str:
    """Return a human-readable description from a parsed action dict."""
    action_type = action.get("action_type", "Unknown")
    parameter = action.get("parameter")
    if isinstance(parameter, list):
        return f"{action_type} at {parameter}"
    elif isinstance(parameter, str):
        return f"{action_type} {parameter}"
    return action_type


def track_held_object(
    held_object: str | None,
    action: dict,
    high_pddl_actions: dict | None,
    high_idx: int | None,
) -> str | None:
    """Track held object based on action type."""
    action_type = action.get("action_type", "")
    if action_type == "PickupObject":
        if high_pddl_actions and high_idx is not None:
            pddl = high_pddl_actions.get(str(high_idx)) or high_pddl_actions.get(high_idx)
            if pddl and pddl.get("args"):
                return pddl["args"][0]
        return "object"
    elif action_type == "PutObject":
        return None
    return held_object


# ---------------------------------------------------------------------------
# Plan prompt (Phase 1)
# ---------------------------------------------------------------------------

PLAN_PROMPT_TEMPLATE = """\
You are planning sub-goals for a household robot that will execute a task.

## Task
{task_desc}

## Current first-person view
The attached image is the robot's starting first-person view.

## Your job
Decompose the task into an ordered list of {min_subgoals}–{max_subgoals} short, action-oriented sub-goals that the robot should complete in order.

## Rules
- Each sub-goal must be a short imperative sentence (≤ 12 words).
- Sub-goals must be strictly ordered: completing sub-goal i is a prerequisite for i+1.
- Follow the task's natural order of mention: if the task says "Pick up X and turn on Y", plan X before Y unless the task explicitly states otherwise.
- Mention only objects that appear by name in the task description. Do NOT introduce intermediate landmarks (e.g., "the bed", "the kitchen counter") that the task does not mention. You MAY refine a task action into multiple sub-goals as long as they reference only task-named objects, e.g., "Find the lamp" followed by "Turn on the lamp".
- For each interaction in the task (pick up, turn on/off, open, close, put, place, slice), split into two sub-goals in order: first "Find the X" (locate/approach), then the interaction verb as its own sub-goal ("Pick up the X" / "Turn on the X" / "Open the X" / etc.). Do NOT combine them into one sub-goal like "Find and pick up X".
- Do NOT invent object locations. Only include a location phrase in a sub-goal if (a) the task text states it, or (b) the object is clearly visible in the attached first-person view. When unsure, use abstract verbs like "Pick up the alarm clock" instead of "Pick up the alarm clock on the bed".
- Cover the whole task — the last sub-goal corresponds to completing the task.
- Prefer verbs like "Find / Pick up / Open / Toggle on / Toggle off / Put / Place / Slice / Close".
- Do NOT include meta steps like "Plan route" or "Observe surroundings".
- Do NOT reference the top-down map or any external tool.

## Output
A single JSON array of strings, nothing else. Example:
["Navigate to the kitchen counter.", "Pick up the knife.", "Slice the apple on the counter.", "Put the knife back on the counter."]"""


def build_plan_prompt(task_desc: str) -> str:
    return PLAN_PROMPT_TEMPLATE.format(
        task_desc=task_desc,
        min_subgoals=MIN_SUBGOALS,
        max_subgoals=MAX_SUBGOALS,
    )


def _parse_plan_json(text: str) -> Optional[list[str]]:
    """Extract a JSON array of strings from a model response; returns None on failure."""
    stripped = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        stripped = fence_match.group(1).strip()

    # Try direct parse first, then fall back to finding the first [...] array.
    candidates = [stripped]
    bracket_match = re.search(r"\[.*\]", stripped, flags=re.DOTALL)
    if bracket_match:
        candidates.append(bracket_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and all(isinstance(s, str) for s in parsed):
            items = [s.strip() for s in parsed if s.strip()]
            if items:
                return items
    return None


def call_teacher_plan(
    client: Any,
    task_desc: str,
    first_image_path: str,
    image_dir: str | None,
    model: str,
    temperature: float = 0.2,
) -> list[str]:
    """Phase 1: teacher decomposes the task into its own sub-goal list.

    Raises RuntimeError if the call cannot produce a valid plan after retries.
    """
    prompt = build_plan_prompt(task_desc)
    b64 = encode_image_from_path(first_image_path, image_dir)
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]
    messages = [{"role": "user", "content": content}]

    last_error: Optional[str] = None
    for attempt, temp in enumerate([temperature, 0.0]):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temp,
                max_tokens=512,
            )
            raw = extract_teacher_content(response)
        except Exception as exc:
            last_error = str(exc)
            logger.warning("Plan call attempt %d failed: %s", attempt + 1, exc)
            continue

        plan = _parse_plan_json(raw)
        if plan is not None and MIN_SUBGOALS <= len(plan) <= MAX_SUBGOALS:
            return plan

        last_error = f"invalid plan response: {raw!r}"
        logger.warning("Plan call attempt %d produced invalid plan: %s", attempt + 1, raw)

    raise RuntimeError(f"Failed to obtain a valid plan from teacher: {last_error}")


# ---------------------------------------------------------------------------
# Step prompt (Phase 2)
# ---------------------------------------------------------------------------

TEACHER_PROMPT_TEMPLATE = """\
You are a spatial memory module for a household robot.

Decide which sub-goal the robot is currently on, and write a concise spatial memory that captures the robot's current spatial state before its next action.

## Context
- Task: {task_desc}
- Held object: {held_object}

## Planned sub-goals
{subgoals_block}

## Previous sub-goal index
{prev_idx_str}

## Recent actions (most recent last; the current image shows the result of the last one)
{recent_actions_block}

## Previous spatial memory
{prev_spatial}
{topdown_guidance}

## Your job
Produce exactly two things, in this order and format:

(A) The current sub-goal index, as a single line:
    current_subgoal_idx: <integer>

(B) The spatial memory, wrapped in tags:
    <spatial>
    2-4 short sentences covering:
    - Your current position and orientation relative to explored landmarks
    - Explored areas and room layout{topdown_instruction}
    - Locations of every task-relevant object using the three states defined in Rules
    - Blocked or failed paths (if any)
    - Key landmarks for navigation
    </spatial>

Do NOT output any other text, headings, or explanation outside these two blocks.

## Rules for current_subgoal_idx
- Must be a valid index into Planned sub-goals (0 to N-1).
- Must be >= Previous sub-goal index; may stay the same or advance by 1 or more.
- Advance only when you are confident the previous sub-goal has been completed — usually because the most recent action plus the current observation show completion.
- Concrete transition cues:
  * An interaction sub-goal ("Pick up X", "Turn on X", "Turn off X", "Open X", "Close X", "Put X", "Place X", "Slice X") is completed ONLY when the most recent action is the matching interaction action (e.g., "Pick up X" completes when the last action is PickupObject; "Turn on X" completes when the last action is ToggleObjectOn; "Open X" completes when the last action is OpenObject). Do NOT advance past such a sub-goal based on visibility, proximity, orientation, or any other observation alone — the matching interaction action must have actually fired.
  * A "Find X" or "Navigate to X" sub-goal is completed when X is clearly visible in the current image. Advance past it as soon as the object has been seen.

## Rules for <spatial>
- Do NOT merely list everything visible in the first-person image.
- Use the current image to initialize, verify, and correct spatial memory.
- For the first step, initialize spatial memory from the current observation.
- Do NOT mention the held object or previous action — those are provided separately.
- Use relative directions from the robot's current facing direction when possible.
- "front" refers to the direction the robot is currently looking (the center of the first-person view); "left" and "right" are the horizontal sides of that view; "behind" is opposite to "front".
- Use one clear relative direction at a time: front, left, right, behind, front-left, front-right, back-left, or back-right.
- Do NOT use "/" to combine directions or landmarks, such as "behind/right", "left/back-left", "below/front", or "wall/dresser".
- If direction is uncertain, choose the single best direction or describe the nearby landmark relationship in a separate sentence.
- Prefer observed facts over speculation; avoid uncertain wording such as "should", "likely", "maybe", or "probably".
- Use one of three states for every task-relevant object:
  (a) Observed — directly seen in the current or a previous step. Keep in spatial memory until the task ends; when the object leaves the field of view, re-express its direction relative to the robot's current pose (e.g., "lamp on the dresser, now behind-left") rather than dropping it or downgrading it.
  (b) Expected — not yet directly observed, but its location is explicitly implied by the task description or a sub-goal (e.g., sub-goal "Pick up the alarm clock from the dresser" implies the alarm clock is on the dresser). Mention it with an explicit source tag, e.g., "alarm clock expected on the dresser (from task description, not yet visually confirmed)". Once directly observed, upgrade it to state (a).
  (c) Unconfirmed — never observed and not implied by any task text. Mark its location as "unconfirmed" instead of guessing.
- Be concise. Every word should serve future navigation decisions.
- Update incrementally from the previous spatial memory: keep previously confirmed object locations and landmarks, drop only what has been directly contradicted by new observations, and add new observations."""


def _format_subgoals_block(subgoals: list[str]) -> str:
    return "\n".join(f"{i}: {s}" for i, s in enumerate(subgoals))


def _format_recent_actions_block(recent_actions: list[str]) -> str:
    if not recent_actions:
        return "(none yet — this is the first step)"
    lines = []
    for i, action in enumerate(recent_actions, start=1):
        suffix = " (most recent; current image shows its result)" if i == len(recent_actions) else ""
        lines.append(f"{i}. {action}{suffix}")
    return "\n".join(lines)


def build_teacher_prompt(
    task_desc: str,
    subgoals: list[str],
    prev_idx: Optional[int],
    recent_actions: list[str],
    held_object: str | None,
    prev_spatial: str,
    has_topdown: bool,
) -> str:
    topdown_instruction = " (from the top-down map)" if has_topdown else ""
    if has_topdown:
        topdown_guidance = (
            "\n## Image guide\n"
            "The first image is the robot's current first-person RGB view from its onboard camera, showing "
            "the indoor household scene directly in front of it. The robot itself is not in frame.\n"
            "The second image is a reconstructed top-down occupancy map accumulated from the trajectory "
            "observed so far.\n"
            "In the top-down map, the blue arrow marks the robot's current location and facing direction.\n"
            "White regions indicate occupied objects or obstacles, and black regions indicate free space that is "
            "more likely to be traversable.\n"
            "Use the top-down map to reason about explored free space, room layout, obstacles, and navigation progress."
        )
    else:
        topdown_guidance = (
            "\n## Image guide\n"
            "The image provided is the robot's current first-person RGB view from its onboard camera, showing "
            "the indoor household scene directly in front of it. The robot itself is not in frame, and areas "
            "behind or to the far sides are outside the field of view.\n"
            "Use this image to identify visible objects, the current room type, immediate obstacles, and "
            "navigable space in front of the robot. For anything not currently visible, rely on previous "
            "spatial memory rather than guessing."
        )

    prev_idx_str = "none (first step)" if prev_idx is None else str(prev_idx)

    return TEACHER_PROMPT_TEMPLATE.format(
        task_desc=task_desc,
        held_object=held_object or "nothing",
        subgoals_block=_format_subgoals_block(subgoals),
        prev_idx_str=prev_idx_str,
        recent_actions_block=_format_recent_actions_block(recent_actions),
        prev_spatial=prev_spatial if prev_spatial else "(first step, no previous memory)",
        topdown_instruction=topdown_instruction,
        topdown_guidance=topdown_guidance,
    )


def parse_teacher_step_response(
    text: str, prev_idx: int, num_subgoals: int
) -> tuple[int, str]:
    """Extract (current_subgoal_idx, spatial_text) from a teacher response.

    - idx is clamped to [prev_idx, num_subgoals - 1] to enforce monotonicity.
    - If the idx line is missing, falls back to prev_idx.
    - If the <spatial> tag is missing, falls back to the raw text (minus the idx line).
    """
    idx_match = re.search(r"current_subgoal_idx\s*[:=]\s*(-?\d+)", text, flags=re.IGNORECASE)
    if idx_match:
        try:
            raw_idx = int(idx_match.group(1))
        except ValueError:
            raw_idx = prev_idx
    else:
        logger.warning("Teacher response missing current_subgoal_idx line; falling back to prev_idx=%d", prev_idx)
        raw_idx = prev_idx

    clamped_idx = max(prev_idx, min(raw_idx, num_subgoals - 1))

    spatial_match = re.search(r"<spatial>\s*(.*?)\s*</spatial>", text, flags=re.DOTALL | re.IGNORECASE)
    if spatial_match:
        spatial_text = spatial_match.group(1).strip()
    else:
        logger.warning("Teacher response missing <spatial> tags; using raw text as spatial content")
        cleaned = re.sub(
            r"current_subgoal_idx\s*[:=]\s*-?\d+\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        spatial_text = cleaned.strip()

    return clamped_idx, spatial_text


# ---------------------------------------------------------------------------
# Teacher model call (shared)
# ---------------------------------------------------------------------------


def call_teacher_model(
    client: Any,
    prompt: str,
    image_paths: list[str],
    image_dir: str | None,
    model: str = "gpt-4o",
    temperature: float = 0.3,
    max_tokens: int = 512,
) -> str:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for img_path in image_paths:
        b64 = encode_image_from_path(img_path, image_dir)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    messages = [{"role": "user", "content": content}]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return extract_teacher_content(response)
    except Exception as e:
        logger.error("Teacher model call failed: %s", e)
        return f"[ERROR: {e}]"


def extract_teacher_content(response: Any) -> str:
    """Extract message content from OpenAI-compatible or loosely compatible responses."""
    if isinstance(response, str):
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            return response.strip()
        return extract_teacher_content(parsed)

    if isinstance(response, dict):
        try:
            choice = response["choices"][0]
        except (KeyError, IndexError, TypeError) as e:
            raise ValueError(f"Unexpected teacher response dict: {response}") from e
        content = _extract_content_from_choice(choice)
        if content is None:
            raise ValueError(f"Unexpected teacher response content type: NoneType; choice={choice}")
        return content.strip()

    try:
        choice = response.choices[0]
    except (AttributeError, IndexError, TypeError) as e:
        raise ValueError(f"Unexpected teacher response type: {type(response).__name__}: {response}") from e

    content = _extract_content_from_choice(choice)
    if content is None:
        raise ValueError(f"Unexpected teacher response content type: NoneType; choice={choice}")
    return content.strip()


def _extract_content_from_choice(choice: Any) -> str | None:
    if isinstance(choice, dict):
        message = choice.get("message") or {}
        if isinstance(message, dict):
            for key in ("content", "reasoning_content", "text"):
                value = message.get(key)
                if isinstance(value, str) and value.strip():
                    return value
        value = choice.get("text")
        if isinstance(value, str) and value.strip():
            return value
        return None

    message = getattr(choice, "message", None)
    if message is not None:
        for key in ("content", "reasoning_content", "text"):
            value = getattr(message, key, None)
            if isinstance(value, str) and value.strip():
                return value

    value = getattr(choice, "text", None)
    if isinstance(value, str) and value.strip():
        return value
    return None


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------


def parse_action(answer_str: str) -> dict:
    try:
        parsed = json.loads(answer_str)
        if isinstance(parsed, list) and len(parsed) == 1:
            return parsed[0]
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {"action_type": "Unknown", "parameter": None}


def extract_task(prompt: str) -> str:
    if "Task:" in prompt:
        return prompt.split("Task:", 1)[1].split("\n")[0].strip()
    return prompt.strip().split("\n")[0]


def _extract_spatial_from_summary(summary: str) -> str:
    match = re.search(r"<spatial>\s*(.*?)\s*</spatial>", summary, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else summary


def _recover_trial_state(
    trial_data: list[dict],
    completed_records: dict[str, dict],
) -> tuple[Optional[list[str]], int, str, Optional[str], deque]:
    """Replay completed steps to restore (subgoals, prev_idx, prev_spatial, held_object, recent_actions).

    Returns subgoals=None if no completed step for this trial (caller must plan).
    """
    teacher_subgoals: Optional[list[str]] = None
    prev_idx = 0
    prev_spatial = ""
    held_object: Optional[str] = None
    recent_actions: deque = deque(maxlen=RECENT_ACTIONS_WINDOW)

    any_completed = False
    for step_data in trial_data:
        trial_id = step_data.get("trial_id", "unknown")
        low_idx = step_data.get("low_idx", 0)
        key = f"{trial_id}:{low_idx}"
        rec = completed_records.get(key)
        if rec is None:
            break

        any_completed = True
        if teacher_subgoals is None:
            teacher_subgoals = rec.get("teacher_subgoals")

        if "teacher_current_idx" in rec:
            prev_idx = int(rec["teacher_current_idx"])
        prev_spatial = _extract_spatial_from_summary(rec.get("summary", ""))

        current_action = parse_action(step_data.get("answer", "[]"))
        high_idx = step_data.get("high_idx")
        high_pddl_actions = step_data.get("high_pddl_actions")
        held_object = track_held_object(held_object, current_action, high_pddl_actions, high_idx)
        recent_actions.append(get_action_description(current_action))

    if not any_completed:
        return None, 0, "", None, recent_actions

    return teacher_subgoals, prev_idx, prev_spatial, held_object, recent_actions


def process_trial(
    client: Any,
    trial_data: list[dict],
    output_file: str,
    image_dir: str | None,
    model: str,
    dry_run: bool,
    completed_keys: set[str],
    completed_records: dict[str, dict] | None = None,
    use_topdown: bool = True,
    fallback_to_high_descs: bool = False,
) -> list[dict]:
    """Process all steps in a single trial under the v2 pipeline."""
    completed_records = completed_records or {}
    results: list[dict] = []

    # --- Phase 1: plan ---
    teacher_subgoals, prev_idx, prev_spatial, held_object, recent_actions = _recover_trial_state(
        trial_data, completed_records
    )

    if teacher_subgoals is None:
        task_desc = extract_task(trial_data[0].get("prompt", ""))
        first_images = trial_data[0].get("images", [])
        first_image = first_images[0] if first_images else None

        if dry_run:
            teacher_subgoals = ["[DRY_RUN plan item] " + task_desc]
            logger.info("[DRY RUN] Skipping plan call; using placeholder plan.")
        elif first_image is None:
            raise RuntimeError(f"Trial {trial_data[0].get('trial_id')} has no first image; cannot plan.")
        else:
            try:
                teacher_subgoals = call_teacher_plan(
                    client=client,
                    task_desc=task_desc,
                    first_image_path=first_image,
                    image_dir=image_dir,
                    model=model,
                )
                logger.info("Plan for %s: %s", trial_data[0].get("trial_id"), teacher_subgoals)
            except RuntimeError as exc:
                if fallback_to_high_descs:
                    high_descs = trial_data[0].get("high_descs") or []
                    if not high_descs:
                        raise
                    logger.warning("Plan call failed, falling back to high_descs: %s", exc)
                    teacher_subgoals = list(high_descs)
                else:
                    raise

    # --- Phase 2: per-step iteration ---
    prev_action_desc: Optional[str] = None

    for step_data in tqdm(trial_data, desc="  Steps"):
        trial_id = step_data.get("trial_id", "unknown")
        low_idx = step_data.get("low_idx", 0)
        cache_key = f"{trial_id}:{low_idx}"

        task_desc = extract_task(step_data.get("prompt", ""))
        current_action = parse_action(step_data.get("answer", "[]"))
        images = step_data.get("images", [])
        high_descs = step_data.get("high_descs", [])
        high_idx = step_data.get("high_idx")
        high_pddl_actions = step_data.get("high_pddl_actions")
        has_topdown = use_topdown and len(images) >= 2
        teacher_images = images if has_topdown else images[:1]

        held_object_before_action = held_object
        held_object = track_held_object(held_object, current_action, high_pddl_actions, high_idx)

        action_desc = get_action_description(current_action)

        if cache_key in completed_keys:
            cached_rec = completed_records.get(cache_key, {})
            current_summary = cached_rec.get("summary", "")
            spatial = _extract_spatial_from_summary(current_summary)
            current_idx = int(cached_rec.get("teacher_current_idx", prev_idx))
            results.append(cached_rec)
            # Advance state for subsequent steps
            prev_idx = current_idx
            prev_spatial = spatial
            recent_actions.append(action_desc)
            prev_action_desc = action_desc
            continue

        prompt_for_step = build_teacher_prompt(
            task_desc=task_desc,
            subgoals=teacher_subgoals,
            prev_idx=None if prev_action_desc is None and not recent_actions else prev_idx,
            recent_actions=list(recent_actions),
            held_object=held_object_before_action,
            prev_spatial=prev_spatial,
            has_topdown=has_topdown,
        )

        if dry_run:
            logger.info("=== DRY RUN: %s step %d ===\n%s\n", trial_id, low_idx, prompt_for_step)
            current_idx = prev_idx
            spatial = "[DRY_RUN]"
        else:
            raw_response = call_teacher_model(client, prompt_for_step, teacher_images, image_dir, model)
            current_idx, spatial = parse_teacher_step_response(
                raw_response, prev_idx=prev_idx, num_subgoals=len(teacher_subgoals)
            )

        progress = build_progress(teacher_subgoals, current_idx)
        current_summary = (
            f"<summary>\n"
            f"<progress>\n{progress}\n</progress>\n"
            f"<spatial>\n{spatial}\n</spatial>\n"
            f"</summary>"
        )

        output_record: dict[str, Any] = {
            "prompt": step_data.get("prompt", ""),
            "images": images,
            "answer": step_data.get("answer", ""),
            "summary": current_summary,
            "held_object": held_object_before_action or "nothing",
            "last_action": prev_action_desc or "none (first step)",
            "recent_actions": list(recent_actions),
            "prev_summary": (
                results[-1]["summary"] if results else "(none, first step)"
            ),
            "teacher_subgoals": teacher_subgoals,
            "teacher_current_idx": current_idx,
            "trial_id": trial_id,
            "low_idx": low_idx,
        }
        if high_idx is not None:
            output_record["high_idx"] = high_idx
        if high_descs:
            output_record["high_descs"] = high_descs
        if step_data.get("gt_bbox") is not None:
            output_record["gt_bbox"] = step_data["gt_bbox"]
        if step_data.get("gt_point") is not None:
            output_record["gt_point"] = step_data["gt_point"]

        results.append(output_record)

        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(output_record, ensure_ascii=False) + "\n")

        # Advance state for next iteration
        prev_idx = current_idx
        prev_spatial = spatial
        recent_actions.append(action_desc)
        prev_action_desc = action_desc

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate teacher summaries for ALFRED trajectories with self-decomposing subgoals (v2).",
    )
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file (from convert_alfred_to_dataset.py).")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file with summaries.")
    parser.add_argument("--image-dir", type=str, default=None, help="Base directory for resolving relative image paths.")
    parser.add_argument("--model", type=str, default="gpt-4o", help="Teacher model name.")
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI API base URL.")
    parser.add_argument("--api-key", type=str, default=None, help="OpenAI API key.")
    parser.add_argument("--dry-run", action="store_true", help="Print teacher prompts without calling API.")
    parser.add_argument("--no-topdown", action="store_true", help="Do not send topdown maps to teacher model, even if present in data.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output file.")
    parser.add_argument("--max-trials", type=int, default=None, help="Process at most N trials (for debugging).")
    parser.add_argument(
        "--fallback-to-high-descs",
        action="store_true",
        help="If the teacher's plan call fails, fall back to dataset-provided high_descs as the subgoal list.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load input JSONL and group by trial_id (preserving step order within a trial).
    trials: dict[str, list[dict]] = {}
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            trial_id = data.get("trial_id", "unknown")
            trials.setdefault(trial_id, []).append(data)

    logger.info("Found %d trials in %s", len(trials), args.input)

    if args.max_trials is not None:
        trial_ids = list(trials.keys())[: args.max_trials]
        trials = {k: trials[k] for k in trial_ids}
        logger.info("Limiting to %d trials", len(trials))

    completed_keys: set[str] = set()
    completed_records: dict[str, dict] = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = f"{rec.get('trial_id', '')}:{rec.get('low_idx', '')}"
                completed_keys.add(key)
                completed_records[key] = rec
        logger.info("Resuming: %d steps already completed", len(completed_keys))
    elif not args.resume:
        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        open(args.output, "w").close()

    client = None
    if not args.dry_run:
        from openai import OpenAI

        client = OpenAI(
            base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
        )

    total_records = 0
    for trial_id, trial_data in trials.items():
        logger.info("Processing trial: %s (%d steps)", trial_id, len(trial_data))
        results = process_trial(
            client=client,
            trial_data=trial_data,
            output_file=args.output,
            image_dir=args.image_dir,
            model=args.model,
            dry_run=args.dry_run,
            completed_keys=completed_keys,
            completed_records=completed_records,
            use_topdown=not args.no_topdown,
            fallback_to_high_descs=args.fallback_to_high_descs,
        )
        total_records += len(results)

    logger.info("Done. trials=%d records=%d output=%s", len(trials), total_records, args.output)


if __name__ == "__main__":
    main()
