"""Generate teacher summaries for ALFRED trajectories.

Reads an existing JSONL (output of convert_alfred_to_dataset.py), calls a teacher model
to generate spatial summaries step-by-step, and outputs a new JSONL with summary fields.

Topdown maps are expected to be pre-generated offline and referenced in the input JSONL.

Usage:
    # Dry run (inspect teacher prompts without calling API)
    python generate_summaries.py --input data.jsonl --output out.jsonl --dry-run

    # Actually call teacher model
    python generate_summaries.py --input data.jsonl --output out.jsonl --model gpt-4o

    # Resume from partially completed output
    python generate_summaries.py --input data.jsonl --output out.jsonl --model gpt-4o --resume
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
from typing import Any, Dict, List, Optional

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


def build_progress(high_descs: list[str], current_high_idx: int) -> str:
    """Programmatically generate progress checklist from high-level sub-goals."""
    lines = []
    for i, desc in enumerate(high_descs):
        if i < current_high_idx:
            lines.append(f"[done] {desc}")
        elif i == current_high_idx:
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
    """Track held object based on action type.

    Uses high_pddl_actions (from convert_alfred_to_dataset.py) to reliably
    get the object name for PickupObject/PutObject actions.
    """
    action_type = action.get("action_type", "")
    if action_type == "PickupObject":
        # Get object name from high_pddl_actions
        if high_pddl_actions and high_idx is not None:
            pddl = high_pddl_actions.get(str(high_idx)) or high_pddl_actions.get(high_idx)
            if pddl and pddl.get("args"):
                return pddl["args"][0]
        return "object"
    elif action_type == "PutObject":
        return None
    return held_object


# ---------------------------------------------------------------------------
# Teacher model interface
# ---------------------------------------------------------------------------

TEACHER_PROMPT_TEMPLATE = """\
You are a spatial memory module for a household robot.

Write a concise spatial memory that captures the robot's current spatial state before its next action.

## Context
- Task: {task_desc}
- Previous action: {action_desc}
- Held object: {held_object}

## Current progress
{progress}

## Previous spatial memory
{prev_spatial}
{topdown_guidance}

## Your job
Write ONLY the spatial memory content (2-4 short sentences) covering:
- Robot's current position and orientation relative to explored landmarks
- Explored areas and room layout{topdown_instruction}
- Locations of every task-relevant object (any object named in the task or sub-goals) whose position has been observed — carry it forward in every subsequent step, even when not currently visible
- Blocked or failed paths (if any)
- Key landmarks for navigation

## Rules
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
- If a task-relevant object has never been directly observed, mark its location as "unconfirmed" instead of guessing. Task-relevant objects that HAVE been observed must stay in spatial memory until the task ends: when such an object leaves the field of view, re-express its direction relative to the robot's current pose (e.g., "lamp on the dresser, now behind-left") rather than dropping it or downgrading it to "unconfirmed".
- Be concise. Every word should serve future navigation decisions.
- Update incrementally from the previous spatial memory: keep what's still relevant, drop what's obsolete, add new observations.

Output ONLY the spatial memory text, no XML tags, no extra explanation."""


def build_teacher_prompt(
    task_desc: str,
    action_desc: str,
    held_object: str | None,
    progress: str,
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
        action_desc=action_desc,
        held_object=held_object or "nothing",
        progress=progress,
        prev_spatial=prev_spatial if prev_spatial else "(first step, no previous memory)",
        topdown_instruction=topdown_instruction,
        topdown_guidance=topdown_guidance,
    )


def call_teacher_model(
    client: Any,
    prompt: str,
    image_paths: list[str],
    image_dir: str | None,
    model: str = "gpt-4o",
) -> str:
    """Call the teacher model API to generate spatial summary.

    Args:
        client: OpenAI client instance.
        prompt: text prompt for the teacher.
        image_paths: list of image file paths [first_person, topdown (optional)].
        image_dir: base directory for resolving relative image paths.
        model: model name.

    Returns:
        Generated spatial summary text.
    """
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
            temperature=0.3,
            max_tokens=256,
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
    """Return the first usable text field from a chat completion choice."""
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
    """Parse action from answer JSON string."""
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
    """Extract task description from prompt string."""
    if "Task:" in prompt:
        return prompt.split("Task:", 1)[1].split("\n")[0].strip()
    return prompt.strip().split("\n")[0]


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
) -> list[dict]:
    """Process all steps in a single trial, generating summaries recursively."""
    results = []
    prev_spatial = ""
    prev_summary = ""
    held_object: str | None = None
    prev_action_desc: str | None = None

    for step_data in tqdm(trial_data, desc="  Steps"):
        trial_id = step_data.get("trial_id", "unknown")
        low_idx = step_data.get("low_idx", 0)
        cache_key = f"{trial_id}:{low_idx}"

        # Parse fields
        task_desc = extract_task(step_data.get("prompt", ""))
        current_action = parse_action(step_data.get("answer", "[]"))
        images = step_data.get("images", [])
        high_descs = step_data.get("high_descs", [])
        high_idx = step_data.get("high_idx")
        high_pddl_actions = step_data.get("high_pddl_actions")
        has_topdown = use_topdown and len(images) >= 2
        # Images sent to teacher: only first-person if topdown disabled
        teacher_images = images if has_topdown else images[:1]

        # Track held object: save state BEFORE current action for the training record,
        # then update for subsequent steps.
        held_object_before_action = held_object
        held_object = track_held_object(held_object, current_action, high_pddl_actions, high_idx)

        # Action description
        action_desc = get_action_description(current_action)

        # Build progress
        progress = build_progress(high_descs, high_idx) if high_descs and high_idx is not None else ""

        # Generate spatial summary
        spatial = ""
        if cache_key in completed_keys:
            # Restore real spatial/summary from previously completed output
            cached_rec = (completed_records or {}).get(cache_key, {})
            cached_summary = cached_rec.get("summary", "")
            # Extract spatial content from cached summary
            if "<spatial>" in cached_summary and "</spatial>" in cached_summary:
                spatial = cached_summary.split("<spatial>")[1].split("</spatial>")[0].strip()
            else:
                spatial = cached_summary
        elif dry_run:
            teacher_prompt = build_teacher_prompt(
                task_desc=task_desc,
                action_desc=prev_action_desc or "none (first step)",
                held_object=held_object_before_action,
                progress=progress,
                prev_spatial=prev_spatial,
                has_topdown=has_topdown,
            )
            logger.info("=== DRY RUN: %s step %d ===\n%s\n", trial_id, low_idx, teacher_prompt)
            spatial = "[DRY_RUN]"
        else:
            teacher_prompt = build_teacher_prompt(
                task_desc=task_desc,
                action_desc=prev_action_desc or "none (first step)",
                held_object=held_object_before_action,
                progress=progress,
                prev_spatial=prev_spatial,
                has_topdown=has_topdown,
            )
            spatial = call_teacher_model(client, teacher_prompt, teacher_images, image_dir, model)

        # Assemble full summary
        if cache_key in completed_keys:
            # Use the exact summary from the previous run
            cached_rec = (completed_records or {}).get(cache_key, {})
            current_summary = cached_rec.get("summary", "")
        elif progress:
            current_summary = (
                f"<summary>\n"
                f"<progress>\n{progress}\n</progress>\n"
                f"<spatial>\n{spatial}\n</spatial>\n"
                f"</summary>"
            )
        else:
            current_summary = f"<summary>\n<spatial>\n{spatial}\n</spatial>\n</summary>"

        # Build output record
        output_record = {
            "prompt": step_data.get("prompt", ""),
            "images": images,
            "answer": step_data.get("answer", ""),
            "summary": current_summary,
            "held_object": held_object_before_action or "nothing",
            "last_action": prev_action_desc or "none (first step)",
            "prev_summary": prev_summary or "(none, first step)",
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

        # Save incrementally
        if cache_key not in completed_keys:
            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(output_record, ensure_ascii=False) + "\n")

        # Update state for next step
        prev_summary = current_summary
        prev_spatial = spatial
        prev_action_desc = action_desc

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate teacher summaries for ALFRED trajectories.",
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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Load input JSONL and group by trial_id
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

    # Load already-completed keys for resume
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
        # Clear output file
        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        open(args.output, "w").close()

    # Initialize OpenAI client
    client = None
    if not args.dry_run:
        from openai import OpenAI

        client = OpenAI(
            base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"),
            api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
        )

    # Process each trial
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
        )
        total_records += len(results)

    logger.info("Done. trials=%d records=%d output=%s", len(trials), total_records, args.output)


if __name__ == "__main__":
    main()
