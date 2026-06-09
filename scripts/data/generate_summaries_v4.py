"""Generate teacher summaries for ALFRED trajectories (natural progress, v4).

Differences vs ``generate_summaries_v3.py``:

* The teacher still plans ordered sub-goals once per trial, but the per-step
  call no longer emits ``subgoal_status`` or a checklist-style ``<progress>``.

* At each step, the teacher sees the current observation and the ground-truth
  action that will be executed next. This is retrospective labeling: the expert
  next action helps the teacher estimate the pre-action task progress, but the
  teacher must not describe that action as already completed.

* Teacher output is free-form natural language in ``<progress>`` plus concise
  spatial memory in ``<spatial>``. This makes the distillation target easier for
  a base model to reproduce than v3's strict ``[done]/[current]/[ready]/[todo]``
  schema.

Usage:
    # Dry run (inspect prompts without calling API)
    python generate_summaries_v4.py --input data.jsonl --output out.jsonl --dry-run

    # Actually call teacher model
    python generate_summaries_v4.py --input data.jsonl --output out.jsonl --model gpt-4o

    # Resume from a partially completed output file
    python generate_summaries_v4.py --input data.jsonl --output out.jsonl --model gpt-4o --resume
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

from tqdm import tqdm


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RECENT_ACTIONS_WINDOW = 3
MIN_SUBGOALS = 2
MAX_SUBGOALS = 8
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


@dataclass(frozen=True)
class AnthropicConfig:
    base_url: str
    api_key: str
    version: str = DEFAULT_ANTHROPIC_VERSION
    timeout: float | None = None
    max_retries: int = 1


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

def build_openai_content_blocks(prompt: str, image_paths: list[str], image_dir: str | None) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for img_path in image_paths:
        b64 = encode_image_from_path(img_path, image_dir)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    return content


def build_anthropic_content_blocks(prompt: str, image_paths: list[str], image_dir: str | None) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt}]
    for img_path in image_paths:
        b64 = encode_image_from_path(img_path, image_dir)
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": b64,
            },
        })
    return content


def _anthropic_messages_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/messages"):
        return normalized
    return f"{normalized}/messages"


def _extract_anthropic_text(response_payload: dict[str, Any]) -> str:
    content = response_payload.get("content")
    if not isinstance(content, list):
        raise ValueError("Anthropic response missing content list.")
    text_parts = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text_parts.append(str(item.get("text", "")))
    text = "".join(text_parts).strip()
    if not text:
        raise ValueError("Anthropic response did not contain text content.")
    return text


def call_anthropic_teacher_model(
    config: AnthropicConfig,
    content: list[dict],
    model: str,
    temperature: float,
    max_tokens: int,
    urlopen: Any = None,
) -> str:
    urlopen = urlopen or urllib.request.urlopen
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": content}],
    }
    request = urllib.request.Request(
        _anthropic_messages_url(config.base_url),
        data=json.dumps(body).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": config.api_key,
            "anthropic-version": config.version,
        },
        method="POST",
    )

    last_error: BaseException | None = None
    attempts = max(0, config.max_retries) + 1
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=config.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Anthropic response must be a JSON object.")
            return _extract_anthropic_text(payload)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"Anthropic HTTP {exc.code}: {body}")
        except Exception as exc:
            last_error = exc

        if attempt + 1 < attempts:
            time.sleep(min(2**attempt, 5))

    assert last_error is not None
    raise last_error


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
- Each sub-goal must be a short imperative sentence.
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
    provider: str = "openai",
) -> list[str]:
    """Phase 1: teacher decomposes the task into its own sub-goal list.

    Raises RuntimeError if the call cannot produce a valid plan after retries.
    """
    prompt = build_plan_prompt(task_desc)
    if provider == "anthropic":
        content = build_anthropic_content_blocks(prompt, [first_image_path], image_dir)
    else:
        content = build_openai_content_blocks(prompt, [first_image_path], image_dir)
    messages = [{"role": "user", "content": content}]

    last_error: Optional[str] = None
    for attempt, temp in enumerate([temperature, 0.0]):
        try:
            if provider == "anthropic":
                raw = call_anthropic_teacher_model(
                    client,
                    content,
                    model=model,
                    temperature=temp,
                    max_tokens=512,
                )
            else:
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
You are a retrospective progress and spatial memory labeler for a household robot.

Write a natural-language progress estimate and a concise spatial memory by
merging the previous summary (what was known one step ago) with the current
image. Keep facts from the previous summary that are still true, correct what
the current image contradicts, and add new observations.

The summary must describe the world state BEFORE the expert next action is
executed. The expert next action is provided only to help infer what stage the
robot has reached; do not describe that action as already completed.
Do not include hints, recommendations, or clues about the expert next action in
the summary.

## Context
- Task: {task_desc}
- Held object: {held_object}

## Planned sub-goals
{subgoals_block}

## Recent executed actions
{recent_actions_block}

## Expert next action for retrospective labeling
{current_action_desc}

This action is the ground-truth action that will be executed AFTER the current observation.
Use it only to estimate the current progress before that action happens.
Do not describe this action as already completed.
Do not reveal or hint at this action as the next action in <progress> or <spatial>.

## Previous summary
{prev_summary}
{topdown_guidance}

## Your job
Produce exactly two things, in this order and format:

(A) A natural-language progress estimate, wrapped in tags:
    <progress>
    1-3 concise factual sentences describing the current task state: what has
    already been achieved, which task part is currently underway, and what
    remains unfinished. Keep spatial details such as object locations and robot
    position for <spatial>. Write this as if the robot is briefly thinking to
    itself with a brief inner progress note about its own task progress. Use first person ("I", "my"), avoid
    third-person annotator wording such as "the robot has...", and vary the
    phrasing naturally instead of repeating the same sentence pattern every
    time. If the task has a natural sense of stages, task-appropriate stage
    labels are allowed, but explicit plan bookkeeping is not.
    </progress>

(B) The spatial memory, wrapped in tags:
    <spatial>
    1-3 short sentences that together cover the points below. The ORDER is
    free — lead with whatever is most informative for the next action, NOT
    with a fixed "I am in ..." opener.
    - Keep in memory the objects that still matter for the remaining task even
      when they are not currently visible; once the task part involving an
      object is complete and it no longer matters, you do not need to keep
      mentioning it. Also mention useful landmarks and blocked or failed paths
      when they help with spatial orientation or the remaining task{topdown_instruction}
    </spatial>

Do NOT output any other text, headings, or explanation outside these two blocks.

## Rules for <progress>
- Use the planned sub-goals only as hidden scaffolding for judging task
  progress. Do NOT mention sub-goals, plan items, numbered steps, or counts
  like "two of four" in <progress>. The reader should understand the task
  state even without seeing the plan.
- <progress> is a task-state progress note. Describe what parts of the task are
  already done, what part you are currently in, and what remains. Use first
  person ("I have found X", "I have not yet turned on Y") and avoid
  annotator-style phrasing such as "the robot has...". If a sentence is not
  about task completion state, it does NOT belong in <progress> — move scene
  descriptions, camera-view phrasing, and location details to <spatial>.
- Reference the task semantically; do not mechanically restate the planned
  sub-goals word-for-word each step. Vary phrasing across steps while keeping
  the state factual and easy to infer from the visible history.
- Avoid repeating the same sentence frame across consecutive steps.
- <progress> should vary its sentence frame across steps. If the task has a
  natural stage structure, you may use task-appropriate stage labels, but keep
  them natural and grounded in the task rather than in explicit plan
  bookkeeping. Do NOT imply that every task must be described with the same
  fixed stage vocabulary.
- Here are good frame families to rotate through:

    (1) completed-vs-remaining contrast:
        "I have finished one part of the task, but the final required change is still undone."
    (2) target-found-vs-not-yet-handled:
        "I have found the target object, but I have not interacted with it yet."
    (3) broad phase label:
        "I'm still in the search phase; the main interaction has not happened yet."
    (4) state-change still pending:
        "The relevant object is identified, but its required state has not changed yet."
    (5) handled-but-task-not-finished:
        "That object is already handled; the last task part is still left."
- The expert next action may reveal what the robot is about to do. Phrase it as
  a factual pre-action progress estimate, for example "I have observed the
  alarm clock, but I am not holding it yet", not "I have picked up the alarm
  clock".
- For interaction actions, use the recent executed actions as reliable history.
  If the most recent executed action is the matching interaction and the current
  observation is consistent with its result, you may describe that interaction
  as completed. Visibility or proximity alone is not enough, and the provided
  expert next action has not happened yet.
- Mention unfinished work when it matters for choosing future actions.
- Keep <progress> about task completion rather than spatial layout. It is fine
  to say an object has been observed or identified; put location and navigation
  details in <spatial>.
- Keep <progress> as a task-state update, not a reasoning trace. Do not explain
  why the state was inferred, describe scene evidence, or narrate observation
  changes such as "after moving closer", "the view shows", or "appears to".

## Rules for <spatial>
- Do NOT merely list everything visible in the first-person image.
- In <spatial>, mention task-relevant objects and landmarks needed for navigation.
- Do not mention unrelated objects unless they directly matter for navigation
  (for example, by blocking a path or serving as a major orientation landmark).
- Do NOT enumerate incidental clutter (small items sitting on furniture,
  decorations, unrelated appliances, etc.) unless one of them is itself a
  task-relevant object.
- Use the current image to initialize, verify, and correct spatial memory.
- For the first step, initialize spatial memory from the current observation.
- Do NOT mention the held object or previous action — those are provided separately.
- Use relative directions from the robot's current facing direction when possible.
- "front" refers to the direction the robot is currently looking (the center of the first-person view); "left" and "right" are the horizontal sides of that view; "behind" is opposite to "front".
- Avoid ambiguous slash-combined directions or landmarks such as "behind/right",
  "left/back-left", "below/front", or "wall/dresser"; choose the direction you
  are most confident in, or describe the nearby landmark relationship instead.
- Prefer observed facts over speculation; avoid uncertain wording such as "should", "likely", "maybe", or "probably".
- Maintain spatial memory for task-relevant objects across steps.
- Do not restate every task-relevant object on every step; focus on the objects
  that matter for the remaining task and current decision.
- Mention objects whose location or state is newly observed, updated,
  contradicted, or still necessary for navigation or interaction.
- Keep task-relevant object information in memory and update it promptly from
  the current image.
- When a task-relevant object leaves the field of view, keep it in memory by
  re-expressing its location relative to the robot's current pose or nearby
  landmarks (for example, "X on surface Y, now behind-left") instead of simply
  dropping it, unless the task part involving that object is already complete
  and the object no longer matters for the remaining task.
- When a task-relevant object has not been seen yet, avoid guessing its exact
  location. You may say that it has not been observed yet, or mention a coarse
  expectation only when that expectation is directly grounded in the task.
- Be concise. Every word should support future navigation or object interaction decisions.
- Update incrementally from the previous spatial memory: keep previously confirmed object locations and landmarks, drop only what has been directly contradicted by new observations, and add new observations.
- Vary sentence openings AND narrative perspective across steps. Both first-person ("I'm facing the dresser at close range.") and third-person ("The robot now stands in front of the dresser.") are valid, as are subject-less landmark-led ("Landmark Y now blocks the path forward."), direction-led ("Behind-left, landmark Y remains in view."), and object-state-led ("Target X: on surface Y, directly ahead.") phrasings. Rotate through these five styles across a trajectory — each is equally valid, so mix them rather than defaulting to one. Do NOT copy the opening phrase of the previous spatial memory, and do NOT use the same opener style in every step.
- Avoid canned phrases. Do NOT reuse the exact template "X is unconfirmed and not yet observed" across multiple objects or multiple steps — vary it (e.g., "No sign of X yet.", "X — still unseen.", "X: location unknown.", "X not yet encountered.")."""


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
    recent_actions: list[str],
    current_action_desc: str,
    held_object: str | None,
    prev_summary: str,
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

    return TEACHER_PROMPT_TEMPLATE.format(
        task_desc=task_desc,
        held_object=held_object or "nothing",
        subgoals_block=_format_subgoals_block(subgoals),
        recent_actions_block=_format_recent_actions_block(recent_actions),
        current_action_desc=current_action_desc,
        prev_summary=prev_summary if prev_summary else "(none, first step)",
        topdown_instruction=topdown_instruction,
        topdown_guidance=topdown_guidance,
    )


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(
        rf"<{tag}>\s*(.*?)\s*</{tag}>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def parse_teacher_step_response(text: str) -> tuple[str, str]:
    """Extract natural-language (progress, spatial_text) from a teacher response."""
    progress = _extract_tag(text, "progress")
    spatial_text = _extract_tag(text, "spatial")

    if not progress:
        logger.warning("Teacher response missing <progress> tags; using raw response as progress")
        cleaned = re.sub(r"<spatial>.*?</spatial>", "", text, flags=re.DOTALL | re.IGNORECASE)
        progress = cleaned.strip()

    if not spatial_text:
        logger.warning("Teacher response missing <spatial> tags; using empty spatial memory")

    return progress, spatial_text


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
    provider: str = "openai",
) -> str:
    try:
        if provider == "anthropic":
            content = build_anthropic_content_blocks(prompt, image_paths, image_dir)
            return call_anthropic_teacher_model(
                client,
                content,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        content = build_openai_content_blocks(prompt, image_paths, image_dir)
        messages = [{"role": "user", "content": content}]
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


def _recover_trial_state(
    trial_data: list[dict],
    completed_records: dict[str, dict],
) -> tuple[Optional[list[str]], str, Optional[str], deque]:
    """Replay completed steps to restore (subgoals, prev_summary, held_object, recent_actions).

    Returns subgoals=None if no completed step for this trial (caller must plan).
    """
    teacher_subgoals: Optional[list[str]] = None
    prev_summary = ""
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

        prev_summary = rec.get("summary", "")

        current_action = parse_action(step_data.get("answer", "[]"))
        high_idx = step_data.get("high_idx")
        high_pddl_actions = step_data.get("high_pddl_actions")
        held_object = track_held_object(held_object, current_action, high_pddl_actions, high_idx)
        recent_actions.append(get_action_description(current_action))

    if not any_completed:
        return None, "", None, recent_actions

    return teacher_subgoals, prev_summary, held_object, recent_actions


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
    provider: str = "openai",
) -> list[dict]:
    """Process all steps in a single trial under the v4 pipeline."""
    completed_records = completed_records or {}
    results: list[dict] = []

    # --- Phase 1: plan ---
    teacher_subgoals, prev_summary, held_object, recent_actions = _recover_trial_state(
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
                    provider=provider,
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
            results.append(cached_rec)
            # Advance state for subsequent steps
            prev_summary = current_summary
            recent_actions.append(action_desc)
            prev_action_desc = action_desc
            continue

        prompt_for_step = build_teacher_prompt(
            task_desc=task_desc,
            subgoals=teacher_subgoals,
            recent_actions=list(recent_actions),
            current_action_desc=action_desc,
            held_object=held_object_before_action,
            prev_summary=prev_summary,
            has_topdown=has_topdown,
        )

        if dry_run:
            logger.info("=== DRY RUN: %s step %d ===\n%s\n", trial_id, low_idx, prompt_for_step)
            progress = "[DRY_RUN progress]"
            spatial = "[DRY_RUN spatial]"
        else:
            raw_response = call_teacher_model(
                client,
                prompt_for_step,
                teacher_images,
                image_dir,
                model,
                provider=provider,
            )
            progress, spatial = parse_teacher_step_response(raw_response)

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
            "expert_next_action": action_desc,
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
        prev_summary = current_summary
        recent_actions.append(action_desc)
        prev_action_desc = action_desc

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ALFRED teacher summaries with natural-language retrospective progress labels (v4).",
    )
    parser.add_argument("--input", type=str, required=True, help="Input JSONL file (from convert_alfred_to_dataset.py).")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file with summaries.")
    parser.add_argument("--image-dir", type=str, default=None, help="Base directory for resolving relative image paths.")
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        default="openai",
        help="Teacher API protocol/provider. Default: openai.",
    )
    parser.add_argument("--model", type=str, default="gpt-4o", help="Teacher model name.")
    parser.add_argument("--base-url", type=str, default=None, help="API base URL.")
    parser.add_argument("--api-key", type=str, default=None, help="API key.")
    parser.add_argument(
        "--anthropic-version",
        type=str,
        default=os.environ.get("ANTHROPIC_VERSION", DEFAULT_ANTHROPIC_VERSION),
        help=f"Anthropic API version header. Default: {DEFAULT_ANTHROPIC_VERSION}.",
    )
    parser.add_argument("--request-timeout", type=float, default=None, help="Per-request API timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=1, help="Anthropic retry count for transient API failures.")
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
        if args.provider == "anthropic":
            api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise SystemExit("Missing Anthropic API key. Pass --api-key or set ANTHROPIC_API_KEY.")
            client = AnthropicConfig(
                base_url=args.base_url or os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_ANTHROPIC_BASE_URL,
                api_key=api_key,
                version=args.anthropic_version,
                timeout=args.request_timeout,
                max_retries=args.max_retries,
            )
        else:
            from openai import OpenAI

            client = OpenAI(
                base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"),
                api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
                timeout=args.request_timeout,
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
            provider=args.provider,
        )
        total_records += len(results)

    logger.info("Done. trials=%d records=%d output=%s", len(trials), total_records, args.output)


if __name__ == "__main__":
    main()
