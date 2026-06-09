import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "augment_alfred_interactions.py"
    spec = importlib.util.spec_from_file_location("augment_alfred_interactions", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _record(action_type, parameter, idx):
    return {
        "trial_id": f"trial-{idx}",
        "low_idx": idx,
        "answer": json.dumps([{"action_type": action_type, "parameter": parameter}]),
    }


def test_augment_interactions_targets_move_forward_count_and_prioritizes_rare_actions():
    module = _load_module()
    records = [
        *[_record("Move", "forward", idx) for idx in range(7)],
        _record("PickupObject", [10, 10], 10),
        _record("PickupObject", [11, 11], 11),
        _record("PickupObject", [12, 12], 12),
        _record("OpenObject", [20, 20], 20),
        _record("SliceObject", [30, 30], 30),
    ]

    augmented, stats = module.augment_records(records, seed=7)

    counter = Counter(module.parse_action(record["answer"]) for record in augmented)
    assert stats.target_interaction_total == 7
    assert stats.added_total == 2
    assert len(augmented) == len(records) + 2
    assert counter["PickupObject"] == 3
    assert counter["OpenObject"] == 2
    assert counter["SliceObject"] == 2
    assert all("augmentation_source" not in record for record in augmented)


def test_augment_interactions_is_deterministic_and_preserves_original_order():
    module = _load_module()
    records = [
        *[_record("Move", "forward", idx) for idx in range(6)],
        _record("PickupObject", [10, 10], 10),
        _record("PutObject", [20, 20], 20),
    ]

    first, _ = module.augment_records(records, seed=123)
    second, _ = module.augment_records(records, seed=123)

    assert first == second
    assert [record["low_idx"] for record in first[: len(records)]] == [record["low_idx"] for record in records]
    assert len(first) == 12


def test_augment_interactions_writes_jsonl_output(tmp_path):
    module = _load_module()
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    records = [
        *[_record("Move", "forward", idx) for idx in range(3)],
        _record("PickupObject", [10, 10], 10),
    ]
    input_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    stats = module.augment_jsonl(input_path, output_path, seed=42)

    output_records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert stats.added_total == 2
    assert len(output_records) == 6
    assert output_records[0] == records[0]
    assert all("augmentation_source" not in record for record in output_records)


def test_augment_interactions_can_optionally_annotate_duplicate_records():
    module = _load_module()
    records = [
        *[_record("Move", "forward", idx) for idx in range(3)],
        _record("PickupObject", [10, 10], 10),
    ]

    augmented, _ = module.augment_records(records, seed=42, annotate_duplicates=True)

    assert all(record.get("augmentation_source") != "interaction_oversample" for record in augmented[: len(records)])
    assert all(record["augmentation_source"] == "interaction_oversample" for record in augmented[len(records) :])
    assert {record["augmentation_target"] for record in augmented[len(records) :]} == {"Move:forward"}
