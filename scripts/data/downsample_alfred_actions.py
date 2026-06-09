import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

NAVIGATION_ACTIONS = {
    "Move:forward",
    "Move:backward",
    "Rotate:right",
    "Rotate:left",
    "Look:down",
    "Look:up",
}

LEGACY_NAVIGATION_ACTION_MAP = {
    "MoveAhead_25": "Move:forward",
    "MoveBack_25": "Move:backward",
    "RotateRight_90": "Rotate:right",
    "RotateLeft_90": "Rotate:left",
    "LookDown_15": "Look:down",
    "LookUp_15": "Look:up",
}


def normalize_action_key(action: str, parameter: Any = None) -> str:
    action = action.strip()
    if not action:
        return ""

    if action in {"Move", "Rotate", "Look"} and isinstance(parameter, str):
        return f"{action}:{parameter.strip().lower()}"

    if action in LEGACY_NAVIGATION_ACTION_MAP:
        return LEGACY_NAVIGATION_ACTION_MAP[action]

    return action


def parse_action(answer: str) -> str:
    text = answer.strip()
    if not text:
        return ""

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
            return normalize_action_key(action, payload.get("parameter"))
        return ""

    # Legacy format: "Action [x, y]"
    bracket_match = re.match(r"^(\S+)\s*\[[^\]]+\]\s*$", text)
    if bracket_match:
        return normalize_action_key(bracket_match.group(1))

    # Legacy format: "MoveAhead_25"
    match = re.match(r"^(\S+)", text)
    if not match:
        return ""
    return normalize_action_key(match.group(1))


def parse_action_ratios(raw_items: list[str]) -> dict[str, float]:
    ratio_map: dict[str, float] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Invalid --action-ratio '{item}', expected ACTION=RATIO.")
        action, ratio_text = item.split("=", 1)
        action = action.strip()
        if not action:
            raise ValueError(f"Invalid --action-ratio '{item}', action cannot be empty.")
        ratio = float(ratio_text)
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"Invalid ratio for action '{action}': {ratio}. Must be in [0, 1].")
        ratio_map[normalize_action_key(action)] = ratio
    return ratio_map


def compute_keep_count(total: int, ratio: float) -> int:
    if total == 0 or ratio <= 0:
        return 0
    if ratio >= 1:
        return total
    keep = int(round(total * ratio))
    return max(1, min(total, keep))


def main() -> None:
    parser = argparse.ArgumentParser(description="Downsample ALFRED jsonl records by action type.")
    parser.add_argument("input_jsonl", type=Path, help="Path to input jsonl.")
    parser.add_argument("output_jsonl", type=Path, help="Path to output jsonl.")
    parser.add_argument("--answer-key", type=str, default="answer", help="Answer field key in each record.")
    parser.add_argument(
        "--navigation-ratio",
        type=float,
        default=1.0,
        help="Default keep ratio for navigation actions in [0, 1].",
    )
    parser.add_argument(
        "--action-ratio",
        action="append",
        default=[],
        help="Per-action keep ratio override, format ACTION=RATIO. Can be repeated.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    args = parser.parse_args()

    if not 0.0 <= args.navigation_ratio <= 1.0:
        raise ValueError(f"--navigation-ratio must be in [0, 1], got {args.navigation_ratio}.")

    action_ratio_map = parse_action_ratios(args.action_ratio)

    records: list[dict] = []
    for line_no, line in enumerate(args.input_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid json at line {line_no}: {exc}") from exc
        records.append(record)

    grouped_indices: dict[str, list[int]] = defaultdict(list)
    before_counter: Counter[str] = Counter()
    invalid_count = 0

    for idx, record in enumerate(records):
        action = parse_action(str(record.get(args.answer_key, "")))
        if not action:
            invalid_count += 1
            action = "[INVALID]"
        grouped_indices[action].append(idx)
        before_counter[action] += 1

    rng = random.Random(args.seed)
    selected_indices: set[int] = set()
    after_counter: Counter[str] = Counter()

    for action, indices in grouped_indices.items():
        ratio = action_ratio_map.get(action)
        if ratio is None:
            ratio = args.navigation_ratio if action in NAVIGATION_ACTIONS else 1.0

        keep_count = compute_keep_count(len(indices), ratio)
        chosen = list(indices)
        rng.shuffle(chosen)
        chosen = chosen[:keep_count]

        for idx in chosen:
            selected_indices.add(idx)
        after_counter[action] += keep_count

    selected_records = [records[i] for i in range(len(records)) if i in selected_indices]

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for record in selected_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"input={args.input_jsonl}")
    print(f"output={args.output_jsonl}")
    print(f"seed={args.seed}")
    print(f"total_before={len(records)}")
    print(f"total_after={len(selected_records)}")
    print(f"invalid_or_empty_action={invalid_count}")
    print("before_action_breakdown:")
    for action, count in sorted(before_counter.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {action}: {count}")
    print("after_action_breakdown:")
    for action, count in sorted(after_counter.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {action}: {count}")


if __name__ == "__main__":
    main()
