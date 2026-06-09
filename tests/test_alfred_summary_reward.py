import importlib.util
import sys
from pathlib import Path


def _load_reward_module():
    module_path = Path(__file__).resolve().parents[1] / "examples" / "reward_function" / "alfred_summary.py"
    spec = importlib.util.spec_from_file_location("alfred_summary_reward", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_move_backward_does_not_receive_action_format_reward():
    module = _load_reward_module()
    response = """
<summary><progress>Navigation is in progress.</progress><spatial>The robot faces the counter.</spatial></summary>
<think>The robot is too close to the target.</think>
<answer>[{"action_type": "Move", "parameter": "backward"}]</answer>
"""

    pred_action, pred_point, pred_valid = module.parse_action(module.extract_answer(response))

    assert pred_action == "Move:backward"
    assert pred_valid is True
    assert module.format_reward(response, pred_action, pred_point, pred_valid) == 0.5
