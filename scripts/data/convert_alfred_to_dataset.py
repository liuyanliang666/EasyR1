import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .alfred_topdown import (
        TopdownConfig,
        add_topdown_cli_args,
        collect_low_action_poses,
        collect_low_action_start_poses,
        config_from_args,
        generate_topdown_maps,
    )
except ImportError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parent))
    from alfred_topdown import (
        TopdownConfig,
        add_topdown_cli_args,
        collect_low_action_poses,
        collect_low_action_start_poses,
        config_from_args,
        generate_topdown_maps,
    )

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


def build_prompt(task_desc: str, image_count: int = 1) -> str:
    task_block = f"Task: {task_desc}"
    if image_count > 1:
        return (
            f"{task_block}\n"
            "Current first-person view:\n<image>\n"
            "Reconstructed top-down occupancy map from the trajectory observed so far:\n<image>"
        )
    return f"{task_block}\n<image>"


def normalize_point(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        return [float(value[0]), float(value[1])]
    except (TypeError, ValueError):
        return None


def to_action_answer(action: str, point: list[float] | list[int] | None) -> str | None:
    if action in NAVIGATION_ACTION_MAP:
        action_type, parameter = NAVIGATION_ACTION_MAP[action]
        return json.dumps([{"action_type": action_type, "parameter": parameter}], ensure_ascii=False)

    if action in INTERACTION_ACTIONS:
        norm_point = normalize_point(point)
        if norm_point is None:
            return None
        return json.dumps([{"action_type": action, "parameter": norm_point}], ensure_ascii=False)

    return None


"""
找出所有包含 augmented_traj_data.json 的任务目录，排好序返回
"""
def collect_trials(alfred_root: Path) -> list[Path]:
    return sorted(p.parent for p in alfred_root.rglob("augmented_traj_data.json"))


def collect_trials_from_episode_list(alfred_root: Path, episode_list: Path) -> list[Path]:
    trials = []
    with episode_list.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            trial_dir = Path(text)
            if not trial_dir.is_absolute():
                trial_dir = alfred_root / trial_dir
            traj_path = trial_dir / "augmented_traj_data.json"
            if not traj_path.exists():
                raise FileNotFoundError(
                    f"{episode_list}:{line_no}: missing augmented_traj_data.json under {trial_dir}"
                )
            trials.append(trial_dir)
    return trials

"""
创建单条数据记录
"""
def to_record(
    trial_id: str,
    task_desc: str,
    image_rels: list[str],
    answer: str,
    low_idx: int,
    high_idx: int | None = None,
    high_descs: list[str] | None = None,
    high_pddl_actions: dict | None = None,
    gt_bbox: list[int] | None = None,
    gt_mask: list[list[int]] | None = None,
    gt_point: list[float] | list[int] | None = None,
) -> dict:
    rec = {
        "prompt": build_prompt(task_desc, image_count=len(image_rels)),
        "images": image_rels,
        "answer": answer,
        "trial_id": trial_id,
        "low_idx": low_idx,
    }
    if high_idx is not None:
        rec["high_idx"] = high_idx
    if high_descs is not None:
        rec["high_descs"] = high_descs
    if high_pddl_actions is not None:
        rec["high_pddl_actions"] = high_pddl_actions
    if gt_bbox is not None:
        rec["gt_bbox"] = gt_bbox
    if gt_mask is not None:
        rec["gt_mask"] = gt_mask
    if gt_point is not None:
        rec["gt_point"] = gt_point
    return rec


def path_for_dataset(path: Path, alfred_root: Path) -> str:
    try:
        return str(path.relative_to(alfred_root))
    except ValueError:
        return str(path.resolve())

"""
转换单个试验为多条训练记录
"""
def convert_trial(
    alfred_root: Path,
    trial_dir: Path,
    image_subdir: str,
    frame_pick: str,
    include_depth_images: bool,
    include_instance_masks: bool,
    topdown_config: TopdownConfig | None = None,
    drop_first_low_action: bool = False,
) -> list[dict]:
    traj_path = trial_dir / "augmented_traj_data.json"
    with traj_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    anns = data.get("turk_annotations", {}).get("anns", [])
    if not anns:
        return []
    task_desc = anns[0].get("task_desc", "").strip()
    if not task_desc:
        return []

    # Extract high-level sub-goal descriptions
    high_descs = anns[0].get("high_descs", [])
    high_pddl = data.get("plan", {}).get("high_pddl", [])
    if not high_descs:
        # Fallback: build from high_pddl
        high_descs = [
            f"{h['discrete_action']['action']}({', '.join(h['discrete_action'].get('args', []))})"
            for h in high_pddl
            if h.get("discrete_action", {}).get("action") != "NoOp"
        ]

    # Build a mapping from high_idx to the object involved in PickupObject/PutObject
    # so that generate_summaries.py can reliably track held objects.
    high_pddl_actions = {
        h["high_idx"]: {
            "action": h["discrete_action"]["action"],
            "args": h["discrete_action"].get("args", []),
        }
        for h in high_pddl
        if isinstance(h.get("high_idx"), int)
    }

    low_actions = data.get("plan", {}).get("low_actions", [])
    images = data.get("images", [])
    if not low_actions or not images:
        return []

    # low_idx -> image names (already in trajectory order)
    low_to_images = {}
    for item in images:
        low_idx = item.get("low_idx")
        image_name = item.get("image_name")
        if low_idx is None or image_name is None:
            continue
        low_to_images.setdefault(low_idx, []).append(image_name)

    records = []
    trial_id = trial_dir.name
    trial_rel_dir = trial_dir.relative_to(alfred_root)
    topdown_paths: dict[int, Path] = {}
    if topdown_config is not None:
        topdown_paths = generate_topdown_maps(
            trial_dir=trial_dir,
            traj=data,
            config=topdown_config,
            trial_rel_dir=trial_rel_dir,
        )

    for i, low in enumerate(low_actions):
        if drop_first_low_action and i == 0:
            continue
        img_names = low_to_images.get(i, [])
        if not img_names:
            continue
        image_name = img_names[0] if frame_pick == "first" else img_names[-1]
        image_rel = str(trial_rel_dir / image_subdir / image_name)
        image_rels = [image_rel]

        discrete = low.get("discrete_action", {})
        action = discrete.get("action", "").strip()
        if not action:
            continue
        args = discrete.get("args", {})
        gt_bbox = args.get("bbox")
        gt_mask = args.get("mask")
        gt_point = args.get("point")

        answer = to_action_answer(action, gt_point)
        if answer is None:
            # Unsupported action or invalid interaction point in new schema.
            continue

        topdown_path = topdown_paths.get(i)
        if topdown_path is not None:
            image_rels.append(path_for_dataset(topdown_path, alfred_root))

        record = to_record(
            trial_id=trial_id,
            task_desc=task_desc,
            image_rels=image_rels,
            answer=answer,
            low_idx=i,
            high_idx=low.get("high_idx"),
            high_descs=high_descs if high_descs else None,
            high_pddl_actions=high_pddl_actions if high_pddl_actions else None,
            gt_bbox=gt_bbox,
            gt_mask=gt_mask,
            gt_point=gt_point,
        )
        if include_depth_images:
            record["depth_images"] = [str(trial_rel_dir / "depth_images" / image_name)]
        if include_instance_masks:
            record["instance_masks"] = [str(trial_rel_dir / "instance_masks" / image_name)]
        records.append(record)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ALFRED trials to dataset.py expected JSONL format.")
    parser.add_argument("--alfred-root", type=Path, default=Path("alfred_data"))
    parser.add_argument("--output", type=Path, default=Path("alfred_dataset.jsonl"))
    parser.add_argument(
        "--episode-list",
        type=Path,
        help="Optional txt file with one episode directory per line. Relative paths are resolved under --alfred-root.",
    )
    parser.add_argument("--image-subdir", type=str, default="high_res_images")
    parser.add_argument("--frame-pick", choices=["first", "last"], default="first")
    parser.add_argument(
        "--drop-first-low-action",
        action="store_true",
        help="Skip low_idx 0 for each trial when generating records.",
    )
    # 命令行里只要出现 --include-depth-images，就把对应值设为 True
    parser.add_argument("--include-depth-images", action="store_true")
    # 命令行里只要出现 --include-instance-masks，就把对应值设为 True
    parser.add_argument("--include-instance-masks", action="store_true")
    add_topdown_cli_args(parser)
    args = parser.parse_args()

    trials = (
        collect_trials_from_episode_list(args.alfred_root, args.episode_list)
        if args.episode_list
        else collect_trials(args.alfred_root)
    )
    all_records = []
    topdown_config = config_from_args(args) if args.include_topdown_images else None
    for trial_dir in trials:
        all_records.extend(
            convert_trial(
                alfred_root=args.alfred_root,
                trial_dir=trial_dir,
                image_subdir=args.image_subdir,
                frame_pick=args.frame_pick,
                include_depth_images=args.include_depth_images,
                include_instance_masks=args.include_instance_masks,
                topdown_config=topdown_config,
                drop_first_low_action=args.drop_first_low_action,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"trials={len(trials)} records={len(all_records)} output={args.output}")


if __name__ == "__main__":
    main()
