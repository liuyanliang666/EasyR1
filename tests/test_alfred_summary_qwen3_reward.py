import importlib.util
import sys
from pathlib import Path


def _load_reward_module():
    module_path = Path(__file__).resolve().parents[1] / "examples" / "reward_function" / "alfred_summary_qwen3.py"
    spec = importlib.util.spec_from_file_location("alfred_summary_qwen3_reward", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _response(answer: str) -> str:
    return f"""
<summary><progress>The interaction target is visible.</progress><spatial>The target is directly ahead.</spatial></summary>
<think>I should interact with the visible target.</think>
<answer>{answer}</answer>
"""


def test_qwen3_normalized_point_is_converted_to_annotation_bbox_space():
    module = _load_reward_module()

    score = module.compute_score(
        {
            "response": _response('[{"action_type": "PickupObject", "parameter": [500, 500]}]'),
            "ground_truth": '[{"action_type": "PickupObject", "parameter": [150, 150]}]',
            "gt_bbox": [145, 145, 155, 155],
        }
    )

    assert score["action_type_reward"] == 1.0
    assert score["action_param_reward"] == 1.0
    assert score["point_reward"] == 1.0


def test_qwen3_normalized_point_is_converted_before_gt_point_distance_reward():
    module = _load_reward_module()

    score = module.compute_score(
        {
            "response": _response('[{"action_type": "PickupObject", "parameter": [500, 500]}]'),
            "ground_truth": '[{"action_type": "PickupObject", "parameter": [150, 150]}]',
        }
    )

    assert score["action_param_reward"] == 1.0
