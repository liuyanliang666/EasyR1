import importlib.util
import json
import sys
from pathlib import Path


def _load_count_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "count_alfred_episodes.py"
    spec = importlib.util.spec_from_file_location("count_alfred_episodes", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_trial(root: Path, name: str, low_indices: list[int]) -> Path:
    trial_dir = root / name
    trial_dir.mkdir(parents=True)
    images = [{"image_name": f"{i:06d}.png", "low_idx": low_idx} for i, low_idx in enumerate(low_indices)]
    (trial_dir / "augmented_traj_data.json").write_text(json.dumps({"images": images}), encoding="utf-8")
    return trial_dir


def test_summarize_alfred_episodes_counts_trials_and_distinct_low_indices(tmp_path: Path):
    count_module = _load_count_module()

    alfred_root = tmp_path / "alfred_data"
    _write_trial(alfred_root, "trial_001", [0, 0, 1, 2])
    _write_trial(alfred_root, "trial_002", [0, 3, 3, 4])

    summary = count_module.summarize_episodes(alfred_root)

    assert summary.episode_count == 2
    assert summary.average_distinct_low_idx == 3.0
    assert [(row.episode, row.distinct_low_idx_count) for row in summary.rows] == [
        ("trial_001", 3),
        ("trial_002", 3),
    ]


def test_summarize_alfred_episodes_skips_bad_trials_with_warnings(tmp_path: Path):
    count_module = _load_count_module()

    alfred_root = tmp_path / "alfred_data"
    _write_trial(alfred_root, "trial_ok", [0, 0, 1])
    bad_trial = alfred_root / "trial_bad"
    bad_trial.mkdir(parents=True)
    (bad_trial / "augmented_traj_data.json").write_text("{bad json", encoding="utf-8")

    summary = count_module.summarize_episodes(alfred_root)

    assert summary.episode_count == 1
    assert summary.average_distinct_low_idx == 2.0
    assert summary.warnings
    assert "trial_bad" in summary.warnings[0]


def test_count_distinct_low_idx_bins_uses_left_closed_right_open_ranges(tmp_path: Path):
    count_module = _load_count_module()

    alfred_root = tmp_path / "alfred_data"
    _write_trial(alfred_root, "trial_09", list(range(9)))
    _write_trial(alfred_root, "trial_10", list(range(10)))
    _write_trial(alfred_root, "trial_19", list(range(19)))
    _write_trial(alfred_root, "trial_20", list(range(20)))
    _write_trial(alfred_root, "trial_40", list(range(40)))

    summary = count_module.summarize_episodes(alfred_root)
    bins = count_module.count_bins(summary.rows, count_module.parse_bins(["0-10", "10-20", "20-40", "40+"]))

    assert [(bin_result.label, bin_result.episode_count) for bin_result in bins] == [
        ("0-10", 1),
        ("10-20", 2),
        ("20-40", 1),
        ("40+", 1),
    ]


def test_filter_and_write_episode_paths_uses_min_inclusive_max_exclusive(tmp_path: Path):
    count_module = _load_count_module()

    alfred_root = tmp_path / "alfred_data"
    _write_trial(alfred_root, "trial_09", list(range(9)))
    trial_10 = _write_trial(alfred_root, "trial_10", list(range(10)))
    trial_39 = _write_trial(alfred_root, "trial_39", list(range(39)))
    _write_trial(alfred_root, "trial_40", list(range(40)))

    summary = count_module.summarize_episodes(alfred_root)
    selected = count_module.filter_rows(summary.rows, min_count=10, max_count=40)

    assert [row.path for row in selected] == [trial_10, trial_39]

    output = tmp_path / "episodes_10_40.txt"
    count_module.write_episode_paths(selected, output)

    assert output.read_text(encoding="utf-8").splitlines() == [str(trial_10), str(trial_39)]


def test_keep_one_trial_per_task_keeps_first_sorted_trial_after_filtering(tmp_path: Path):
    count_module = _load_count_module()

    alfred_root = tmp_path / "alfred_data"
    task_a = alfred_root / "look_at_obj_in_light-AlarmClock-None-DeskLamp-301"
    task_b = alfred_root / "pick_and_place-Mug-None-Table-102"
    trial_a1 = _write_trial(task_a, "trial_T20190907_174127_043461", list(range(12)))
    _write_trial(task_a, "trial_T20190907_174142_375532", list(range(13)))
    trial_b1 = _write_trial(task_b, "trial_T20190908_000000_000000", list(range(20)))

    summary = count_module.summarize_episodes(alfred_root)
    selected = count_module.filter_rows(summary.rows, min_count=10, max_count=40)
    unique = count_module.keep_one_trial_per_task(selected, alfred_root)

    assert [row.path for row in unique] == [trial_a1, trial_b1]


def test_keep_one_trial_per_task_does_not_collapse_flat_trial_layout(tmp_path: Path):
    count_module = _load_count_module()

    alfred_root = tmp_path / "alfred_data"
    trial_1 = _write_trial(alfred_root, "trial_001", list(range(12)))
    trial_2 = _write_trial(alfred_root, "trial_002", list(range(13)))

    summary = count_module.summarize_episodes(alfred_root)
    unique = count_module.keep_one_trial_per_task(summary.rows, alfred_root)

    assert [row.path for row in unique] == [trial_1, trial_2]
