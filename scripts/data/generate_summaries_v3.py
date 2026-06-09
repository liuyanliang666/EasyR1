"""Generate teacher summaries for ALFRED trajectories (four-state subgoal tracking, v3).

Differences vs ``generate_summaries_v2.py``:

* Progress is tracked with a **four-state label per sub-goal** rather than a
  single monotonic ``current_subgoal_idx``. Each sub-goal is tagged as one of
  ``done`` / ``current`` / ``ready`` / ``todo`` (rank ordering in that list
  from low to high), inspired by HTN planning's predecessor-free "ready" task
  notion and DEPS's goal selector for ordering parallel sub-goals.

  - ``done``    — verified complete. For interaction sub-goals, this requires
                  the matching low-level action to have fired. Absorbing state.
  - ``current`` — the sub-goal the robot is actively pursuing right now.
                  At most one at a time (zero only when every sub-goal is done).
                  All sub-goals before ``current`` in plan order must be ``done``.
  - ``ready``   — all objects named in the sub-goal have already been observed
                  (in the current or a past frame), so its observation-level
                  preconditions are satisfied, but an earlier sub-goal is still
                  ``current``. Captures the "saw the lamp early while looking
                  for the alarm clock" case.
  - ``todo``    — observation-level preconditions not yet satisfied (or not
                  yet established).

* Teacher output at each step is ``subgoal_status`` (one line per sub-goal)
  plus ``<spatial>``. Per-sub-goal rank is enforced to be monotonically
  non-decreasing across steps; any regression is clamped back to the previous
  rank.

* ``build_progress`` renders ``[done]/[current]/[ready]/[todo]`` so the
  student sees the ``ready`` hint (target already spotted) even before its
  turn arrives.

Usage:
    # Dry run (inspect prompts without calling API)
    python generate_summaries_v3.py --input data.jsonl --output out.jsonl --dry-run

    # Actually call teacher model
    python generate_summaries_v3.py --input data.jsonl --output out.jsonl --model gpt-4o

    # Resume from a partially completed output file
    python generate_summaries_v3.py --input data.jsonl --output out.jsonl --model gpt-4o --resume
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

# Four-state subgoal tracking. Rank ordering enforces monotonic progression
# across steps (no sub-goal may regress to a lower rank).
STATUS_TODO = "todo"
STATUS_READY = "ready"
STATUS_CURRENT = "current"
STATUS_DONE = "done"
STATUS_RANK = {STATUS_TODO: 0, STATUS_READY: 1, STATUS_CURRENT: 2, STATUS_DONE: 3}
ALL_STATUSES = (STATUS_TODO, STATUS_READY, STATUS_CURRENT, STATUS_DONE)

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


def build_progress(subgoals: list[str], statuses: list[str]) -> str:
    """Render [done]/[current]/[ready]/[todo] checklist from a status array.

    ``[ready]`` lines are annotated so the student understands the target has
    already been spotted even though the sub-goal is not yet current.
    """
    lines = []
    for desc, status in zip(subgoals, statuses):
        if status == STATUS_READY:
            lines.append(f"[ready]   {desc}  (target already observed, awaiting its turn)")
        elif status == STATUS_CURRENT:
            lines.append(f"[current] {desc}")
        elif status == STATUS_DONE:
            lines.append(f"[done]    {desc}")
        else:
            lines.append(f"[todo]    {desc}")
    return "\n".join(lines)


def initial_statuses(num_subgoals: int) -> list[str]:
    """Initial status array: sub-goal 0 is ``current``, the rest are ``todo``."""
    if num_subgoals <= 0:
        return []
    return [STATUS_CURRENT] + [STATUS_TODO] * (num_subgoals - 1)


def enforce_status_invariants(
    statuses: list[str], prev_statuses: list[str] | None
) -> list[str]:
    """Project a raw status array onto the set of legal states.

    Rules enforced:
      * Length and vocabulary must match the plan; unknown labels → ``todo``.
      * Per-index rank must be >= previous step's rank (monotonic progression).
      * All sub-goals before the first non-``done`` one must themselves be ``done``
        (i.e. ``current`` always sits at the earliest unfinished sub-goal).
      * Exactly one ``current`` allowed; extras are demoted to ``ready`` and the
        first non-``done`` index is promoted to ``current``. If every sub-goal is
        ``done`` the task is complete and no ``current`` is needed.
      * ``ready`` cannot appear before ``current`` in plan order (would contradict
        the done-prefix rule); such cases are promoted to ``done`` to preserve the
        monotonic rank guarantee.
    """
    n = len(statuses)
    cleaned = [s if s in STATUS_RANK else STATUS_TODO for s in statuses]

    # 1. Monotonic rank per index against the previous step.
    if prev_statuses is not None and len(prev_statuses) == n:
        for i in range(n):
            if STATUS_RANK[cleaned[i]] < STATUS_RANK[prev_statuses[i]]:
                cleaned[i] = prev_statuses[i]

    # 2. Find the earliest non-done index. Everything before it must be done;
    #    any ``ready``/``current``/``todo`` above ``done`` in rank there gets
    #    promoted to ``done`` (monotonic, so this is safe).
    first_unfinished = next(
        (i for i, s in enumerate(cleaned) if s != STATUS_DONE), n
    )
    for i in range(first_unfinished):
        cleaned[i] = STATUS_DONE

    # 3. All sub-goals are done → no current needed.
    if first_unfinished == n:
        return cleaned

    # 4. Ensure exactly one ``current`` sitting at the earliest unfinished index.
    for i in range(first_unfinished + 1, n):
        if cleaned[i] == STATUS_CURRENT:
            # Extra ``current`` further in the plan: demote. Its observation
            # precondition is presumably met, so ``ready`` is the right floor.
            cleaned[i] = STATUS_READY
    cleaned[first_unfinished] = STATUS_CURRENT

    return cleaned


def current_index(statuses: list[str]) -> Optional[int]:
    """Index of the ``current`` sub-goal, or None if all are done."""
    for i, s in enumerate(statuses):
        if s == STATUS_CURRENT:
            return i
    return None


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

Decide the status of every planned sub-goal, then write a concise spatial
memory by merging the previous spatial memory (what was known one step ago)
with the current image — keep facts from the previous memory that are still
true, correct what the current image contradicts, and add new observations.
The memory must describe the robot's current spatial state BEFORE its next
action is executed, NOT a forecast of what will result from the action.

## Context
- Task: {task_desc}
- Held object: {held_object}

## Planned sub-goals
{subgoals_block}

## Previous sub-goal status
{prev_status_block}

## Recent actions (most recent last; the current image shows the result of the last one)
{recent_actions_block}

## Previous spatial memory
{prev_spatial}
{topdown_guidance}

## Your job
Produce exactly two things, in this order and format:

(A) The status of every planned sub-goal, one per line, using the same index
    order as "Planned sub-goals". Each line is:
        <i>: <status>
    where <status> is one of: done, current, ready, todo.
    Wrap the block in tags:

    <subgoal_status>
    0: <status>
    1: <status>
    ...
    </subgoal_status>

(B) The spatial memory, wrapped in tags:
    <spatial>
    2-4 short sentences that together cover the points below. The ORDER is
    free — lead with whatever is most informative for the next action
    (a new landmark, a blocked path, a newly spotted target, etc.), NOT
    with a fixed "I am in ..." opener.
    - Current position and orientation relative to explored landmarks
    - Explored areas and room layout{topdown_instruction}
    - Locations of every task-relevant object using the three states defined in Rules
    - Blocked or failed paths (if any)
    - Key landmarks for navigation
    </spatial>

Do NOT output any other text, headings, or explanation outside these two blocks.

## Status definitions
- done:    The sub-goal has been verified complete. For interaction sub-goals
           ("Pick up X", "Turn on/off X", "Open X", "Close X", "Put X", "Place X",
           "Slice X"), this REQUIRES that the MOST RECENT action in "Recent
           actions" is the matching interaction action (PickupObject for "Pick
           up X", ToggleObjectOn for "Turn on X", OpenObject for "Open X",
           etc.) — i.e., the current image is the immediate result of that
           interaction. It is NOT enough for the matching action to have
           happened several steps ago, nor is visibility/proximity alone
           enough. If the most recent action is anything else (navigation, a
           different interaction, a failed action), an interaction sub-goal
           must stay at ``current`` (or ``ready``) — do not mark it ``done``.
           For "Find X" / "Navigate to X" sub-goals, done means X has been
           clearly seen in the current or a previous frame.
- current: The sub-goal the robot is actively working on right now. Exactly one
           sub-goal may be ``current`` at a time (and none once every sub-goal
           is done). ``current`` always sits at the EARLIEST sub-goal that is
           not yet ``done``.
- ready:   All objects named in the sub-goal have already been observed (in the
           current frame or a previous frame), so its observation preconditions
           are satisfied, but it is NOT yet current because an earlier sub-goal
           is still being worked on. Use this for sub-goals whose target has
           been spotted incidentally before its turn (e.g., the target of a
           later sub-goal was already visible while the robot was still
           working on the current sub-goal's target).
- todo:    Objects named in the sub-goal have not yet been observed, and its
           preconditions are not yet established.

## Rules for subgoal_status
- Output exactly one line per sub-goal, in plan order, covering all of them.
- Each sub-goal's rank (todo < ready < current < done) must be >= its rank in
  the previous step: status is monotonic and never regresses.
- All sub-goals before ``current`` in plan order must be ``done``. Do not skip
  past a not-yet-done sub-goal just because a later target is visible.
- ``ready`` is triggered purely by observation of the sub-goal's named objects;
  do NOT mark an interaction sub-goal ``done`` just because its target is
  visible — the most recent action must be the matching interaction action
  before it can become ``done``.
- When the current sub-goal becomes done and the next sub-goal was already
  ``ready``, promote it to ``current`` in this step. If that next sub-goal is
  a "Find X" and X is already visible, you may advance it straight to ``done``
  in the same step (observation satisfies completion for Find/Navigate).

## Rules for <spatial>
- Do NOT merely list everything visible in the first-person image.
- Prioritize task-relevant objects. Objects and landmarks that do NOT appear in the task description or any sub-goal should be mentioned ONLY when they directly affect navigation (e.g., blocking a path, serving as a major orientation landmark that defines the room layout, or providing a reference point for navigation). Do NOT enumerate incidental clutter (small items sitting on furniture, decorations, unrelated appliances, etc.) unless one of them is the target of a sub-goal. When in doubt, drop it.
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
  (a) Observed — directly seen in the current or a previous step. Keep in spatial memory until the task ends; when the object leaves the field of view, re-express its direction relative to the robot's current pose (e.g., "X on surface Y, now behind-left") rather than dropping it or downgrading it.
  (b) Expected — not yet directly observed, but its location is explicitly implied by the task description or a sub-goal (e.g., sub-goal "Pick up X from surface Y" implies X is on Y). Mention it with an explicit source tag, e.g., "X expected on surface Y (from task description, not yet visually confirmed)". Once directly observed, upgrade it to state (a).
  (c) Unconfirmed — never observed and not implied by any task text. Mark its location as "unconfirmed" instead of guessing.
- Be concise. Every word should serve future navigation decisions.
- Update incrementally from the previous spatial memory: keep previously confirmed object locations and landmarks, drop only what has been directly contradicted by new observations, and add new observations.
- Vary sentence openings AND narrative perspective across steps. Both first-person ("I'm facing the dresser at close range.") and third-person ("The robot now stands in front of the dresser.") are valid, as are subject-less landmark-led ("Landmark Y now blocks the path forward."), direction-led ("Behind-left, landmark Y remains in view."), and object-state-led ("Target X: on surface Y, directly ahead.") phrasings. Rotate through these five styles across a trajectory — each is equally valid, so mix them rather than defaulting to one. Do NOT copy the opening phrase of the previous spatial memory, and do NOT use the same opener style in every step.
- Avoid canned phrases. Do NOT reuse the exact template "X is unconfirmed and not yet observed" across multiple objects or multiple steps — vary it (e.g., "No sign of X yet.", "X — still unseen.", "X: location unknown.", "X not yet encountered.")."""


def _format_subgoals_block(subgoals: list[str]) -> str:
    return "\n".join(f"{i}: {s}" for i, s in enumerate(subgoals))


def _format_prev_status_block(
    subgoals: list[str], prev_statuses: list[str] | None
) -> str:
    if prev_statuses is None or not prev_statuses:
        return "(none yet — this is the first step; initialize sub-goal 0 as `current` and the rest as `todo`.)"
    return "\n".join(
        f"{i}: {status}" for i, status in enumerate(prev_statuses)
    )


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
    prev_statuses: list[str] | None,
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

    return TEACHER_PROMPT_TEMPLATE.format(
        task_desc=task_desc,
        held_object=held_object or "nothing",
        subgoals_block=_format_subgoals_block(subgoals),
        prev_status_block=_format_prev_status_block(subgoals, prev_statuses),
        recent_actions_block=_format_recent_actions_block(recent_actions),
        prev_spatial=prev_spatial if prev_spatial else "(first step, no previous memory)",
        topdown_instruction=topdown_instruction,
        topdown_guidance=topdown_guidance,
    )


_STATUS_LINE_RE = re.compile(
    r"^\s*(\d+)\s*[:=\-]\s*(done|current|ready|todo)\b",
    flags=re.IGNORECASE,
)


def _parse_subgoal_status_block(text: str, num_subgoals: int) -> Optional[list[str]]:
    """Parse the <subgoal_status> block. Returns None if unusable.

    Accepts the tagged form first, then falls back to scanning any "<i>: <status>"
    lines in the raw text. Missing indices default to ``todo``.
    """
    block_match = re.search(
        r"<subgoal_status>\s*(.*?)\s*</subgoal_status>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    search_region = block_match.group(1) if block_match else text

    parsed: dict[int, str] = {}
    for line in search_region.splitlines():
        m = _STATUS_LINE_RE.match(line)
        if not m:
            continue
        idx = int(m.group(1))
        if 0 <= idx < num_subgoals:
            parsed[idx] = m.group(2).lower()

    if not parsed:
        return None

    return [parsed.get(i, STATUS_TODO) for i in range(num_subgoals)]


def parse_teacher_step_response(
    text: str,
    prev_statuses: list[str] | None,
    num_subgoals: int,
) -> tuple[list[str], str]:
    """Extract (subgoal_status, spatial_text) from a teacher response.

    Invariants (enforced by ``enforce_status_invariants``):
      - length matches ``num_subgoals`` and all labels are valid
      - per-index rank is monotonically >= ``prev_statuses`` rank
      - all sub-goals before ``current`` are ``done``
      - at most one ``current`` (zero once every sub-goal is done)
    """
    raw_statuses = _parse_subgoal_status_block(text, num_subgoals)
    if raw_statuses is None:
        logger.warning(
            "Teacher response missing/unparseable <subgoal_status>; keeping previous statuses."
        )
        raw_statuses = (
            list(prev_statuses)
            if prev_statuses is not None and len(prev_statuses) == num_subgoals
            else initial_statuses(num_subgoals)
        )

    statuses = enforce_status_invariants(raw_statuses, prev_statuses)

    spatial_match = re.search(r"<spatial>\s*(.*?)\s*</spatial>", text, flags=re.DOTALL | re.IGNORECASE)
    if spatial_match:
        spatial_text = spatial_match.group(1).strip()
    else:
        logger.warning("Teacher response missing <spatial> tags; using raw text as spatial content")
        cleaned = re.sub(
            r"<subgoal_status>.*?</subgoal_status>",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        spatial_text = cleaned.strip()

    return statuses, spatial_text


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
) -> tuple[Optional[list[str]], Optional[list[str]], str, Optional[str], deque]:
    """Replay completed steps to restore (subgoals, prev_statuses, prev_spatial, held_object, recent_actions).

    Returns subgoals=None if no completed step for this trial (caller must plan).
    ``prev_statuses`` is None iff no completed step exists.
    """
    teacher_subgoals: Optional[list[str]] = None
    prev_statuses: Optional[list[str]] = None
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

        cached_statuses = rec.get("teacher_subgoal_status")
        if (
            isinstance(cached_statuses, list)
            and teacher_subgoals is not None
            and len(cached_statuses) == len(teacher_subgoals)
        ):
            prev_statuses = [s if s in STATUS_RANK else STATUS_TODO for s in cached_statuses]
        prev_spatial = _extract_spatial_from_summary(rec.get("summary", ""))

        current_action = parse_action(step_data.get("answer", "[]"))
        high_idx = step_data.get("high_idx")
        high_pddl_actions = step_data.get("high_pddl_actions")
        held_object = track_held_object(held_object, current_action, high_pddl_actions, high_idx)
        recent_actions.append(get_action_description(current_action))

    if not any_completed:
        return None, None, "", None, recent_actions

    return teacher_subgoals, prev_statuses, prev_spatial, held_object, recent_actions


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
    """Process all steps in a single trial under the v3 pipeline."""
    completed_records = completed_records or {}
    results: list[dict] = []

    # --- Phase 1: plan ---
    teacher_subgoals, prev_statuses, prev_spatial, held_object, recent_actions = _recover_trial_state(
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
            cached_statuses = cached_rec.get("teacher_subgoal_status")
            if (
                isinstance(cached_statuses, list)
                and len(cached_statuses) == len(teacher_subgoals)
            ):
                step_statuses = enforce_status_invariants(
                    [s if s in STATUS_RANK else STATUS_TODO for s in cached_statuses],
                    prev_statuses,
                )
            else:
                step_statuses = prev_statuses or initial_statuses(len(teacher_subgoals))
            results.append(cached_rec)
            # Advance state for subsequent steps
            prev_statuses = step_statuses
            prev_spatial = spatial
            recent_actions.append(action_desc)
            prev_action_desc = action_desc
            continue

        prompt_for_step = build_teacher_prompt(
            task_desc=task_desc,
            subgoals=teacher_subgoals,
            prev_statuses=prev_statuses,
            recent_actions=list(recent_actions),
            held_object=held_object_before_action,
            prev_spatial=prev_spatial,
            has_topdown=has_topdown,
        )

        if dry_run:
            logger.info("=== DRY RUN: %s step %d ===\n%s\n", trial_id, low_idx, prompt_for_step)
            step_statuses = prev_statuses or initial_statuses(len(teacher_subgoals))
            spatial = "[DRY_RUN]"
        else:
            raw_response = call_teacher_model(client, prompt_for_step, teacher_images, image_dir, model)
            step_statuses, spatial = parse_teacher_step_response(
                raw_response,
                prev_statuses=prev_statuses,
                num_subgoals=len(teacher_subgoals),
            )

        progress = build_progress(teacher_subgoals, step_statuses)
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
            "teacher_subgoal_status": step_statuses,
            "teacher_current_idx": current_index(step_statuses),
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
        prev_statuses = step_statuses
        prev_spatial = spatial
        recent_actions.append(action_desc)
        prev_action_desc = action_desc

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate teacher summaries for ALFRED trajectories with four-state subgoal tracking (v3).",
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
