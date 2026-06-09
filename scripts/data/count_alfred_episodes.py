import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EpisodeRow:
    episode: str
    path: Path
    distinct_low_idx_count: int
    low_indices: tuple[int, ...]


@dataclass(frozen=True)
class EpisodeSummary:
    rows: list[EpisodeRow]
    warnings: list[str]

    @property
    def episode_count(self) -> int:
        return len(self.rows)

    @property
    def average_distinct_low_idx(self) -> float:
        if not self.rows:
            return 0.0
        return sum(row.distinct_low_idx_count for row in self.rows) / len(self.rows)


@dataclass(frozen=True)
class CountBin:
    label: str
    min_inclusive: int
    max_exclusive: int | None

    def contains(self, value: int) -> bool:
        if value < self.min_inclusive:
            return False
        return self.max_exclusive is None or value < self.max_exclusive


@dataclass(frozen=True)
class BinResult:
    label: str
    episode_count: int


def collect_episode_dirs(alfred_root: Path) -> list[Path]:
    return sorted(path.parent for path in alfred_root.rglob("augmented_traj_data.json"))


def extract_low_indices(traj: dict[str, Any]) -> tuple[int, ...]:
    low_indices = set()
    for image in traj.get("images", []):
        low_idx = image.get("low_idx") if isinstance(image, dict) else None
        if isinstance(low_idx, int):
            low_indices.add(low_idx)
    return tuple(sorted(low_indices))


def summarize_episodes(alfred_root: Path) -> EpisodeSummary:
    rows: list[EpisodeRow] = []
    warnings: list[str] = []

    for episode_dir in collect_episode_dirs(alfred_root):
        traj_path = episode_dir / "augmented_traj_data.json"
        try:
            with traj_path.open("r", encoding="utf-8") as f:
                traj = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"skip {episode_dir}: failed to read {traj_path.name}: {exc}")
            continue

        if not isinstance(traj, dict):
            warnings.append(f"skip {episode_dir}: {traj_path.name} is not a JSON object")
            continue

        low_indices = extract_low_indices(traj)
        rows.append(
            EpisodeRow(
                episode=episode_dir.name,
                path=episode_dir,
                distinct_low_idx_count=len(low_indices),
                low_indices=low_indices,
            )
        )

    return EpisodeSummary(rows=rows, warnings=warnings)


def parse_bin(spec: str) -> CountBin:
    if spec.endswith("+"):
        start = int(spec[:-1])
        return CountBin(label=spec, min_inclusive=start, max_exclusive=None)

    start_text, end_text = spec.split("-", maxsplit=1)
    start = int(start_text)
    end = int(end_text)
    if end <= start:
        raise ValueError(f"invalid bin {spec!r}: end must be greater than start")
    return CountBin(label=spec, min_inclusive=start, max_exclusive=end)


def parse_bins(specs: list[str]) -> list[CountBin]:
    return [parse_bin(spec) for spec in specs]


def count_bins(rows: list[EpisodeRow], bins: list[CountBin]) -> list[BinResult]:
    results = []
    for bin_spec in bins:
        count = sum(1 for row in rows if bin_spec.contains(row.distinct_low_idx_count))
        results.append(BinResult(label=bin_spec.label, episode_count=count))
    return results


def filter_rows(rows: list[EpisodeRow], min_count: int | None, max_count: int | None) -> list[EpisodeRow]:
    selected = []
    for row in rows:
        count = row.distinct_low_idx_count
        if min_count is not None and count < min_count:
            continue
        if max_count is not None and count >= max_count:
            continue
        selected.append(row)
    return selected


def task_key(row: EpisodeRow, alfred_root: Path) -> str:
    try:
        rel_path = row.path.relative_to(alfred_root)
    except ValueError:
        rel_path = row.path

    if row.path.parent == alfred_root:
        return row.path.name
    return str(rel_path.parent)


def keep_one_trial_per_task(rows: list[EpisodeRow], alfred_root: Path) -> list[EpisodeRow]:
    selected_by_task: dict[str, EpisodeRow] = {}
    for row in sorted(rows, key=lambda item: str(item.path)):
        selected_by_task.setdefault(task_key(row, alfred_root), row)
    return sorted(selected_by_task.values(), key=lambda item: str(item.path))


def write_csv(summary: EpisodeSummary, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "path", "distinct_low_idx_count", "low_indices"])
        writer.writeheader()
        for row in summary.rows:
            writer.writerow(
                {
                    "episode": row.episode,
                    "path": str(row.path),
                    "distinct_low_idx_count": row.distinct_low_idx_count,
                    "low_indices": " ".join(str(idx) for idx in row.low_indices),
                }
            )


def write_episode_paths(rows: list[EpisodeRow], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(f"{row.path}\n")


def print_summary(summary: EpisodeSummary, show_episodes: bool, bins: list[CountBin]) -> None:
    print(f"episodes: {summary.episode_count}")
    print(f"avg_distinct_low_idx_per_episode: {summary.average_distinct_low_idx:.4f}")

    if bins:
        print("\nlow_idx_count_range,episode_count")
        for bin_result in count_bins(summary.rows, bins):
            print(f"{bin_result.label},{bin_result.episode_count}")

    if show_episodes:
        print("\nepisode,distinct_low_idx_count")
        for row in summary.rows:
            print(f"{row.episode},{row.distinct_low_idx_count}")

    if summary.warnings:
        print("\nwarnings:")
        for warning in summary.warnings:
            print(f"- {warning}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count ALFRED episodes and distinct low_idx values per episode."
    )
    parser.add_argument(
        "--alfred-root",
        type=Path,
        default=Path("/Users/mac/python/alfred_test/alfred_data"),
        help="Root directory containing ALFRED trial_* episode folders.",
    )
    parser.add_argument("--csv", type=Path, help="Optional CSV output path for per-episode details.")
    parser.add_argument(
        "--show-episodes",
        action="store_true",
        help="Print each episode and its distinct low_idx count.",
    )
    parser.add_argument(
        "--bins",
        nargs="*",
        default=["0-10", "10-20", "20-40", "40+"],
        help="Ranges for distinct low_idx count distribution, e.g. 0-10 10-20 20-40 40+.",
    )
    parser.add_argument(
        "--min-low-idx-count",
        type=int,
        help="Minimum distinct low_idx count for --output-episodes, inclusive.",
    )
    parser.add_argument(
        "--max-low-idx-count",
        type=int,
        help="Maximum distinct low_idx count for --output-episodes, exclusive.",
    )
    parser.add_argument(
        "--output-episodes",
        type=Path,
        help="Write selected episode directory paths, one per line.",
    )
    parser.add_argument(
        "--one-trial-per-task",
        action="store_true",
        help="When writing --output-episodes, keep only the first sorted trial under each task directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_episodes(args.alfred_root)
    print_summary(summary, show_episodes=args.show_episodes, bins=parse_bins(args.bins))
    if args.csv:
        write_csv(summary, args.csv)
        print(f"\nwrote_csv: {args.csv}")
    if args.output_episodes:
        selected = filter_rows(
            summary.rows,
            min_count=args.min_low_idx_count,
            max_count=args.max_low_idx_count,
        )
        before_dedup = len(selected)
        if args.one_trial_per_task:
            selected = keep_one_trial_per_task(selected, args.alfred_root)
        write_episode_paths(selected, args.output_episodes)
        print(f"\nwrote_episodes: {args.output_episodes}")
        print(f"selected_episodes: {len(selected)}")
        if args.one_trial_per_task:
            print(f"selected_before_task_dedup: {before_dedup}")


if __name__ == "__main__":
    main()
