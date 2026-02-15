import argparse
import json
from pathlib import Path

"""
构建提示词模板
"""
def build_prompt(task_desc: str) -> str:
    return (
        "You are a household robot. Given the current first-person image, predict the next discrete action.\n"
        f"Task: {task_desc}\n"
        "Output only the action name.\n"
        "<image>"
    )

"""
收集所有有效的试验目录,遍历 ALFRED 数据根目录,筛选出包含 augmented_traj_data.json 文件的子目录
"""
def collect_trials(alfred_root: Path) -> list[Path]:
    return sorted(
        p for p in alfred_root.iterdir() if p.is_dir() and (p / "augmented_traj_data.json").exists()
    )

"""
创建单条数据记录
"""
def to_record(
    trial_id: str,
    task_desc: str,
    image_rel: str,
    answer: str,
    low_idx: int,
    gt_bbox: list[int] | None = None,
    gt_mask: list[list[int]] | None = None,
    gt_point: list[float] | list[int] | None = None,
) -> dict:
    rec = {
        "prompt": build_prompt(task_desc),
        "images": [image_rel],
        "answer": answer,
        "trial_id": trial_id,
        "low_idx": low_idx,
    }
    if gt_bbox is not None:
        rec["gt_bbox"] = gt_bbox
    if gt_mask is not None:
        rec["gt_mask"] = gt_mask
    if gt_point is not None:
        rec["gt_point"] = gt_point
    return rec

"""
转换单个试验为多条训练记录
"""
def convert_trial(
    trial_dir: Path,
    image_subdir: str,
    frame_pick: str,
    include_depth_images: bool,
    include_instance_masks: bool,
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
    for i, low in enumerate(low_actions):
        img_names = low_to_images.get(i, [])
        if not img_names:
            continue
        image_name = img_names[0] if frame_pick == "first" else img_names[-1]
        image_rel = str(Path(trial_id) / image_subdir / image_name)

        discrete = low.get("discrete_action", {})
        action = discrete.get("action", "").strip()
        if not action:
            continue
        args = discrete.get("args", {})
        gt_bbox = args.get("bbox")
        gt_mask = args.get("mask")
        gt_point = args.get("point")

        record = to_record(
            trial_id=trial_id,
            task_desc=task_desc,
            image_rel=image_rel,
            answer=action,
            low_idx=i,
            gt_bbox=gt_bbox,
            gt_mask=gt_mask,
            gt_point=gt_point,
        )
        if include_depth_images:
            record["depth_images"] = [str(Path(trial_id) / "depth_images" / image_name)]
        if include_instance_masks:
            record["instance_masks"] = [str(Path(trial_id) / "instance_masks" / image_name)]
        records.append(record)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ALFRED trials to dataset.py expected JSONL format.")
    parser.add_argument("--alfred-root", type=Path, default=Path("alfred_data"))
    parser.add_argument("--output", type=Path, default=Path("alfred_dataset.jsonl"))
    parser.add_argument("--image-subdir", type=str, default="high_res_images")
    parser.add_argument("--frame-pick", choices=["first", "last"], default="last")
    # 命令行里只要出现 --include-depth-images，就把对应值设为 True
    parser.add_argument("--include-depth-images", action="store_true")
    # 命令行里只要出现 --include-instance-masks，就把对应值设为 True
    parser.add_argument("--include-instance-masks", action="store_true")
    args = parser.parse_args()

    trials = collect_trials(args.alfred_root)
    all_records = []
    for trial_dir in trials:
        all_records.extend(
            convert_trial(
                trial_dir=trial_dir,
                image_subdir=args.image_subdir,
                frame_pick=args.frame_pick,
                include_depth_images=args.include_depth_images,
                include_instance_masks=args.include_instance_masks,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"trials={len(trials)} records={len(all_records)} output={args.output}")


if __name__ == "__main__":
    main()
