import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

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
    "MoveAhead_25": ("Move", "forward"),
    "MoveBack_25": ("Move", "backward"),
    "RotateRight_90": ("Rotate", "right"),
    "RotateLeft_90": ("Rotate", "left"),
    "LookDown_15": ("Look", "down"),
    "LookUp_15": ("Look", "up"),
}


def _normalize_nav(action: str, parameter: Any) -> str:
    if action in {"Move", "Rotate", "Look"} and isinstance(parameter, str):
        return f"{action}:{parameter.strip().lower()}"
    if action in NAVIGATION_ACTION_MAP:
        mapped_action, mapped_parameter = NAVIGATION_ACTION_MAP[action]
        return f"{mapped_action}:{mapped_parameter}"
    return action


def parse_action(answer: str) -> tuple[str, bool]:
    text = answer.strip()
    if not text:
        return "", False

    # New format: [{"action_type": "...", "parameter": ...}]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None:
        payload = None
        if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
            payload = parsed[0]
        elif isinstance(parsed, dict):
            payload = parsed

        if isinstance(payload, dict):
            action = str(payload.get("action_type", "")).strip()
            parameter = payload.get("parameter")
            if action in INTERACTION_ACTIONS and isinstance(parameter, (list, tuple)) and len(parameter) == 2:
                return action, True
            return _normalize_nav(action, parameter), False
        return "", False

    # Legacy format: "Action [x, y]"
    match = re.match(r"^(\S+)\s*\[([^\]]+)\]\s*$", text)
    if match:
        action = match.group(1).strip()
        return _normalize_nav(action, None), True

    # Legacy format: "MoveAhead_25"
    token = text.split()[0]
    return _normalize_nav(token, None), False


def has_point(answer: str) -> bool:
    _, point_flag = parse_action(answer)
    return point_flag


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count ALFRED samples that involve point-output actions vs non-point actions."
    )
    parser.add_argument("jsonl_path", type=Path, help="Path to input jsonl file.")
    parser.add_argument("--answer-key", type=str, default="answer", help="Field name for action answer.")
    args = parser.parse_args()

    total = 0
    invalid = 0
    point_action_count = 0
    non_point_action_count = 0
    point_text_count = 0
    action_counter: Counter[str] = Counter()

    with args.jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1

            record = json.loads(line)
            answer = str(record.get(args.answer_key, "")).strip()
            action, point_flag = parse_action(answer)
            if not action:
                invalid += 1
                continue

            action_counter[action] += 1
            if action in INTERACTION_ACTIONS:
                point_action_count += 1
            else:
                non_point_action_count += 1

            if point_flag:
                point_text_count += 1

    print(f"file={args.jsonl_path}")
    print(f"total_samples={total}")
    print(f"invalid_or_empty_action={invalid}")
    print(f"point_action_samples={point_action_count}")
    print(f"non_point_action_samples={non_point_action_count}")
    print(f"samples_with_point_text={point_text_count}")
    print("action_breakdown:")
    for action, count in sorted(action_counter.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {action}: {count}")


if __name__ == "__main__":
    main()
