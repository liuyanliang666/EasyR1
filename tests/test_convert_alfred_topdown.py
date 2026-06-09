import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _load_convert_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "convert_alfred_to_dataset.py"
    spec = importlib.util.spec_from_file_location("convert_alfred_to_dataset", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_rgb(path: Path) -> None:
    Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8), mode="RGB").save(path)


def _write_depth(path: Path) -> None:
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L").save(path)


def test_convert_trial_generates_cumulative_topdown_maps(tmp_path: Path):
    convert_module = _load_convert_module()

    alfred_root = tmp_path / "alfred_data"
    trial_dir = alfred_root / "trial_001"
    image_dir = trial_dir / "high_res_images"
    depth_dir = trial_dir / "depth_images"
    image_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

    traj = {
        "scene": {"init_action": {"x": 0.0, "y": 1.0, "z": 0.0, "rotation": 0.0, "horizon": 0.0}},
        "turk_annotations": {"anns": [{"task_desc": "pick up the apple"}]},
        "plan": {
            "low_actions": [
                {"discrete_action": {"action": "MoveAhead_25", "args": {}}},
                {"discrete_action": {"action": "PickupObject", "args": {"point": [12, 18]}}},
            ]
        },
        "images": [
            {"low_idx": 0, "image_name": "000000.png"},
            {"low_idx": 1, "image_name": "000001.png"},
        ],
    }
    (trial_dir / "augmented_traj_data.json").write_text(json.dumps(traj), encoding="utf-8")

    _write_rgb(image_dir / "000000.png")
    _write_rgb(image_dir / "000001.png")
    _write_depth(depth_dir / "000000.png")
    _write_depth(depth_dir / "000001.png")

    topdown_config = convert_module.TopdownConfig(
        output_subdir="topdown_test",
        frame_policy="last",
        display_scale=1,
        sample_stride=1,
        resolution=0.25,
        padding=0.10,
    )

    records = convert_module.convert_trial(
        alfred_root=alfred_root,
        trial_dir=trial_dir,
        image_subdir="high_res_images",
        frame_pick="last",
        include_depth_images=False,
        include_instance_masks=False,
        topdown_config=topdown_config,
    )

    assert len(records) == 2
    assert records[0]["prompt"].count("<image>") == 2
    assert records[1]["prompt"].count("<image>") == 2
    assert "topdown_images" not in records[0]
    assert "topdown_images" not in records[1]

    first_topdown = alfred_root / records[0]["images"][1]
    second_topdown = alfred_root / records[1]["images"][1]
    assert first_topdown.exists()
    assert second_topdown.exists()
    assert first_topdown.name == "low_0000.png"
    assert second_topdown.name == "low_0001.png"

    topdown_pixels = np.array(Image.open(second_topdown).convert("RGB"))
    has_colored_arrow = np.any(
        (topdown_pixels[..., 2] > topdown_pixels[..., 1]) & (topdown_pixels[..., 1] > topdown_pixels[..., 0])
    )
    assert has_colored_arrow


def test_convert_trial_supports_separate_topdown_output_root(tmp_path: Path):
    convert_module = _load_convert_module()

    alfred_root = tmp_path / "alfred_data"
    topdown_root = tmp_path / "topdown_maps"
    trial_dir = alfred_root / "trial_002"
    image_dir = trial_dir / "high_res_images"
    depth_dir = trial_dir / "depth_images"
    image_dir.mkdir(parents=True)
    depth_dir.mkdir(parents=True)

    traj = {
        "scene": {"init_action": {"x": 0.0, "y": 1.0, "z": 0.0, "rotation": 0.0, "horizon": 0.0}},
        "turk_annotations": {"anns": [{"task_desc": "find the mug"}]},
        "plan": {"low_actions": [{"discrete_action": {"action": "MoveAhead_25", "args": {}}}]},
        "images": [{"low_idx": 0, "image_name": "000000.png"}],
    }
    (trial_dir / "augmented_traj_data.json").write_text(json.dumps(traj), encoding="utf-8")

    _write_rgb(image_dir / "000000.png")
    _write_depth(depth_dir / "000000.png")

    topdown_config = convert_module.TopdownConfig(
        output_root=topdown_root,
        output_subdir="maps",
        frame_policy="last",
        display_scale=1,
        sample_stride=1,
        resolution=0.25,
        padding=0.10,
    )

    records = convert_module.convert_trial(
        alfred_root=alfred_root,
        trial_dir=trial_dir,
        image_subdir="high_res_images",
        frame_pick="last",
        include_depth_images=False,
        include_instance_masks=False,
        topdown_config=topdown_config,
    )

    assert len(records) == 1
    assert records[0]["images"][0] == "trial_002/high_res_images/000000.png"

    topdown_image_path = Path(records[0]["images"][1])
    assert topdown_image_path.is_absolute()
    assert topdown_image_path == topdown_root / "trial_002" / "maps" / "low_0000.png"
    assert topdown_image_path.exists()


def test_collect_trials_from_episode_list_supports_absolute_and_relative_paths(tmp_path: Path):
    convert_module = _load_convert_module()

    alfred_root = tmp_path / "alfred_data"
    trial_abs = alfred_root / "trial_abs"
    trial_rel = alfred_root / "trial_rel"
    trial_abs.mkdir(parents=True)
    trial_rel.mkdir(parents=True)
    (trial_abs / "augmented_traj_data.json").write_text(json.dumps({"images": []}), encoding="utf-8")
    (trial_rel / "augmented_traj_data.json").write_text(json.dumps({"images": []}), encoding="utf-8")

    episode_list = tmp_path / "episodes.txt"
    episode_list.write_text(f"{trial_abs}\ntrial_rel\n\n", encoding="utf-8")

    trials = convert_module.collect_trials_from_episode_list(alfred_root, episode_list)

    assert trials == [trial_abs, trial_rel]


def test_convert_trial_can_drop_first_low_action(tmp_path: Path):
    convert_module = _load_convert_module()

    alfred_root = tmp_path / "alfred_data"
    trial_dir = alfred_root / "trial_drop_first"
    image_dir = trial_dir / "high_res_images"
    image_dir.mkdir(parents=True)

    traj = {
        "turk_annotations": {"anns": [{"task_desc": "walk to the desk"}]},
        "plan": {
            "low_actions": [
                {"discrete_action": {"action": "LookDown_15", "args": {}}},
                {"discrete_action": {"action": "MoveAhead_25", "args": {}}},
                {"discrete_action": {"action": "RotateRight_90", "args": {}}},
            ]
        },
        "images": [
            {"low_idx": 0, "image_name": "000000.png"},
            {"low_idx": 1, "image_name": "000001.png"},
            {"low_idx": 2, "image_name": "000002.png"},
        ],
    }
    (trial_dir / "augmented_traj_data.json").write_text(json.dumps(traj), encoding="utf-8")

    records = convert_module.convert_trial(
        alfred_root=alfred_root,
        trial_dir=trial_dir,
        image_subdir="high_res_images",
        frame_pick="first",
        include_depth_images=False,
        include_instance_masks=False,
    )
    dropped = convert_module.convert_trial(
        alfred_root=alfred_root,
        trial_dir=trial_dir,
        image_subdir="high_res_images",
        frame_pick="first",
        include_depth_images=False,
        include_instance_masks=False,
        drop_first_low_action=True,
    )

    assert [record["low_idx"] for record in records] == [0, 1, 2]
    assert [record["low_idx"] for record in dropped] == [1, 2]


def test_collect_low_action_start_poses_are_before_each_action():
    convert_module = _load_convert_module()

    traj = {
        "scene": {"init_action": {"x": 0.0, "y": 1.0, "z": 0.0, "rotation": 0.0, "horizon": 0.0}},
        "plan": {
            "low_actions": [
                {"discrete_action": {"action": "MoveAhead_25", "args": {}}},
                {"discrete_action": {"action": "RotateRight_90", "args": {}}},
            ]
        },
    }

    start_poses = convert_module.collect_low_action_start_poses(traj)
    end_poses = convert_module.collect_low_action_poses(traj)

    assert len(start_poses) == 2
    assert start_poses[0].x == 0.0
    assert start_poses[0].y == 0.0
    assert start_poses[1].x == end_poses[0].x
    assert start_poses[1].y == end_poses[0].y
    assert start_poses[1].yaw == end_poses[0].yaw
