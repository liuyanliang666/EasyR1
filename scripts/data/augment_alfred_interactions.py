import argparse
import copy
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


INTERACTION_ACTIONS = {
    "PickupObject",
    "PutObject",
    "CloseObject",
    "OpenObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
}

INTERACTION_PRIORITY = {
    "SliceObject": 0,
    "ToggleObjectOff": 1,
    "OpenObject": 2,
    "CloseObject": 3,
    "ToggleObjectOn": 4,
    "PutObject": 5,
    "PickupObject": 6,
}

LEGACY_NAVIGATION_ACTION_MAP = {
    "MoveAhead_25": "Move:forward",
    "MoveBack_25": "Move:backward",
    "RotateRight_90": "Rotate:right",
    "RotateLeft_90": "Rotate:left",
    "LookDown_15": "Look:down",
    "LookUp_15": "Look:up",
}


@dataclass
class AugmentStats:
    total_before: int
    total_after: int
    target_action: str
    target_action_count: int
    target_interaction_total: int
    interaction_before: int
    interaction_after: int
    added_total: int
    invalid_or_empty_action: int
    before_action_breakdown: Counter[str]
    added_action_breakdown: Counter[str]
    after_action_breakdown: Counter[str]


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
            return normalize_action_key(str(payload.get("action_type", "")), payload.get("parameter"))
        return ""

    bracket_match = re.match(r"^(\S+)\s*\[[^\]]+\]\s*$", text)
    if bracket_match:
        return normalize_action_key(bracket_match.group(1))

    match = re.match(r"^(\S+)", text)
    if not match:
        return ""
    return normalize_action_key(match.group(1))


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid json at line {line_no}: {exc}") from exc
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def allocate_interaction_additions(action_counts: Counter[str], target_total: int) -> Counter[str]:
    present_actions = sorted(
        [action for action, count in action_counts.items() if action in INTERACTION_ACTIONS and count > 0],
        key=lambda action: (action_counts[action], INTERACTION_PRIORITY.get(action, 999), action),
    )
    current_total = sum(action_counts[action] for action in present_actions)
    additions_needed = max(0, target_total - current_total)
    added_counts: Counter[str] = Counter()
    simulated_counts = Counter({action: action_counts[action] for action in present_actions})

    for _ in range(additions_needed):
        action = min(
            present_actions,
            key=lambda candidate: (
                simulated_counts[candidate],
                INTERACTION_PRIORITY.get(candidate, 999),
                candidate,
            ),
        )
        added_counts[action] += 1
        simulated_counts[action] += 1

    return added_counts


def augment_records(
    records: list[dict],
    *,
    answer_key: str = "answer",
    target_action: str = "Move:forward",
    target_interaction_total: Optional[int] = None,
    seed: int = 42,
    annotate_duplicates: bool = False,
) -> tuple[list[dict], AugmentStats]:
    normalized_target_action = normalize_action_key(target_action)
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    before_counter: Counter[str] = Counter()
    invalid_count = 0

    for idx, record in enumerate(records):
        action = parse_action(str(record.get(answer_key, "")))
        if not action:
            invalid_count += 1
            action = "[INVALID]"
        grouped_indices[action].append(idx)
        before_counter[action] += 1

    target_action_count = before_counter[normalized_target_action]
    resolved_target_total = target_interaction_total if target_interaction_total is not None else target_action_count
    if resolved_target_total < 0:
        raise ValueError(f"target_interaction_total must be non-negative, got {resolved_target_total}.")

    added_action_counts = allocate_interaction_additions(before_counter, resolved_target_total)
    rng = random.Random(seed)
    augmented_records = list(records)

    for action in sorted(
        added_action_counts,
        key=lambda item: (INTERACTION_PRIORITY.get(item, 999), item),
    ):
        source_indices = grouped_indices[action]
        for duplicate_idx in range(added_action_counts[action]):
            source_index = rng.choice(source_indices)
            duplicate = copy.deepcopy(records[source_index])
            if annotate_duplicates:
                duplicate["augmentation_source"] = "interaction_oversample"
                duplicate["augmentation_target"] = normalized_target_action
                duplicate["augmentation_action"] = action
                duplicate["augmentation_source_index"] = source_index
                duplicate["augmentation_duplicate_index"] = duplicate_idx
            augmented_records.append(duplicate)

    after_counter = before_counter + added_action_counts
    interaction_before = sum(before_counter[action] for action in INTERACTION_ACTIONS)
    interaction_after = sum(after_counter[action] for action in INTERACTION_ACTIONS)

    stats = AugmentStats(
        total_before=len(records),
        total_after=len(augmented_records),
        target_action=normalized_target_action,
        target_action_count=target_action_count,
        target_interaction_total=resolved_target_total,
        interaction_before=interaction_before,
        interaction_after=interaction_after,
        added_total=sum(added_action_counts.values()),
        invalid_or_empty_action=invalid_count,
        before_action_breakdown=before_counter,
        added_action_breakdown=added_action_counts,
        after_action_breakdown=after_counter,
    )
    return augmented_records, stats


def augment_jsonl(
    input_jsonl: Path,
    output_jsonl: Path,
    *,
    answer_key: str = "answer",
    target_action: str = "Move:forward",
    target_interaction_total: Optional[int] = None,
    seed: int = 42,
    annotate_duplicates: bool = False,
) -> AugmentStats:
    records = read_jsonl(input_jsonl)
    augmented_records, stats = augment_records(
        records,
        answer_key=answer_key,
        target_action=target_action,
        target_interaction_total=target_interaction_total,
        seed=seed,
        annotate_duplicates=annotate_duplicates,
    )
    write_jsonl(output_jsonl, augmented_records)
    return stats


def print_counter(title: str, counter: Counter[str]) -> None:
    print(f"{title}:")
    for action, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {action}: {count}")


def print_stats(stats: AugmentStats) -> None:
    print(f"total_before={stats.total_before}")
    print(f"total_after={stats.total_after}")
    print(f"target_action={stats.target_action}")
    print(f"target_action_count={stats.target_action_count}")
    print(f"target_interaction_total={stats.target_interaction_total}")
    print(f"interaction_before={stats.interaction_before}")
    print(f"interaction_after={stats.interaction_after}")
    print(f"added_total={stats.added_total}")
    print(f"invalid_or_empty_action={stats.invalid_or_empty_action}")
    print_counter("before_action_breakdown", stats.before_action_breakdown)
    print_counter("added_action_breakdown", stats.added_action_breakdown)
    print_counter("after_action_breakdown", stats.after_action_breakdown)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oversample existing ALFRED interaction records until their total reaches a target count."
    )
    parser.add_argument("input_jsonl", type=Path, help="Path to input jsonl.")
    parser.add_argument("output_jsonl", type=Path, help="Path to output jsonl.")
    parser.add_argument("--answer-key", type=str, default="answer", help="Answer field key in each record.")
    parser.add_argument(
        "--target-action",
        type=str,
        default="Move:forward",
        help="Action whose count defines the default interaction target.",
    )
    parser.add_argument(
        "--target-interaction-total",
        type=int,
        default=None,
        help="Explicit interaction target total. Defaults to the --target-action count.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for duplicate source selection.")
    parser.add_argument(
        "--annotate-duplicates",
        action="store_true",
        help="Add augmentation metadata fields to oversampled duplicate records for auditing.",
    )
    args = parser.parse_args()

    stats = augment_jsonl(
        args.input_jsonl,
        args.output_jsonl,
        answer_key=args.answer_key,
        target_action=args.target_action,
        target_interaction_total=args.target_interaction_total,
        seed=args.seed,
        annotate_duplicates=args.annotate_duplicates,
    )
    print(f"input={args.input_jsonl}")
    print(f"output={args.output_jsonl}")
    print(f"seed={args.seed}")
    print_stats(stats)


if __name__ == "__main__":
    main()
