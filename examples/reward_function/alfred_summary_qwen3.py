import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any, Optional


def _load_base_reward_module():
    module_path = Path(__file__).with_name("alfred_summary.py")
    spec = importlib.util.spec_from_file_location("_alfred_summary_base_reward", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load base reward module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BASE = _load_base_reward_module()

REWARD_LOG_PATH = os.environ.get("REWARD_LOG_PATH", "reward_debug_qwen3.jsonl")
MODEL_COORD_WIDTH = float(os.environ.get("ALFRED_QWEN3_COORD_WIDTH", "1000"))
MODEL_COORD_HEIGHT = float(os.environ.get("ALFRED_QWEN3_COORD_HEIGHT", "1000"))
ANNOTATION_WIDTH = float(os.environ.get("ALFRED_ANNOTATION_WIDTH", "300"))
ANNOTATION_HEIGHT = float(os.environ.get("ALFRED_ANNOTATION_HEIGHT", "300"))

INTERACTION_ACTIONS = _BASE.INTERACTION_ACTIONS
NAVIGATION_ACTION_PARAMETERS = _BASE.NAVIGATION_ACTION_PARAMETERS
FORMAT_ACTIONS = _BASE.FORMAT_ACTIONS
FORMAT_NAVIGATION_ACTION_KEYS = _BASE.FORMAT_NAVIGATION_ACTION_KEYS

parse_action = _BASE.parse_action
format_reward = _BASE.format_reward
extract_answer = _BASE.extract_answer
_split_action_key = _BASE._split_action_key


def _pred_point_to_annotation_coords(pred_point: list[float]) -> list[float]:
    """Convert Qwen3-VL 0-1000 normalized coordinates to ALFRED annotation coordinates."""
    px, py = pred_point
    scale_x = ANNOTATION_WIDTH / MODEL_COORD_WIDTH
    scale_y = ANNOTATION_HEIGHT / MODEL_COORD_HEIGHT
    return [px * scale_x, py * scale_y]


def point_reward(pred_point: list[float], gt_point: list[float], max_dist: float = 150.0) -> float:
    """Compute distance reward in ALFRED annotation coordinate space."""
    pred_x, pred_y = _pred_point_to_annotation_coords(pred_point)
    dist = math.sqrt((pred_x - gt_point[0]) ** 2 + (pred_y - gt_point[1]) ** 2)
    return max(0.0, 1.0 - dist / max_dist)


def bbox_point_reward(pred_point: list[float], gt_bbox: list[float]) -> float:
    """Binary reward: 1 if Qwen3 normalized point lands inside the GT bbox after conversion."""
    if not isinstance(gt_bbox, (list, tuple)) or len(gt_bbox) != 4:
        return 0.0

    try:
        x1, y1, x2, y2 = [float(v) for v in gt_bbox]
    except (TypeError, ValueError):
        return 0.0

    px, py = _pred_point_to_annotation_coords(pred_point)
    x_min, x_max = min(x1, x2), max(x1, x2)
    y_min, y_max = min(y1, y2), max(y1, y2)
    return 1.0 if (x_min <= px <= x_max and y_min <= py <= y_max) else 0.0


def compute_score(reward_input: dict[str, Any]) -> dict[str, float]:
    if not isinstance(reward_input, dict):
        raise ValueError("Please use `reward_type=sequential` for alfred_summary_qwen3 reward function.")

    response = reward_input["response"].strip()
    ground_truth = reward_input["ground_truth"].strip()

    pred_action, pred_point, pred_valid = parse_action(extract_answer(response))
    gt_action, gt_point, gt_valid = parse_action(ground_truth)
    pred_action_type, pred_nav_param = _split_action_key(pred_action)
    gt_action_type, gt_nav_param = _split_action_key(gt_action)
    gt_bbox = reward_input.get("gt_bbox")

    action_type_correct = pred_valid and gt_valid and (pred_action_type == gt_action_type)
    action_type_score = 1.0 if action_type_correct else 0.0

    parameter_score = 0.0
    if action_type_correct and gt_action_type in NAVIGATION_ACTION_PARAMETERS:
        parameter_score = 1.0 if pred_nav_param == gt_nav_param else 0.0
    elif action_type_correct and gt_action_type in INTERACTION_ACTIONS:
        if pred_point is not None:
            if gt_bbox is not None:
                parameter_score = bbox_point_reward(pred_point, gt_bbox)
            elif gt_point is not None:
                parameter_score = point_reward(pred_point, gt_point)
            else:
                parameter_score = 1.0

    f_score = format_reward(response, pred_action, pred_point, pred_valid)

    if gt_action_type in INTERACTION_ACTIONS or gt_action_type in NAVIGATION_ACTION_PARAMETERS:
        task_score = 0.5 * action_type_score + 0.5 * parameter_score
    else:
        task_score = 1.0 if (pred_valid and gt_valid and pred_action == gt_action) else 0.0

    overall = 0.1 * f_score + 0.9 * task_score

    result = {
        "overall": overall,
        "action_type_reward": action_type_score,
        "action_param_reward": parameter_score,
        "format_reward": f_score,
    }
    if gt_action_type in INTERACTION_ACTIONS:
        result["point_reward"] = parameter_score

    log_entry = {
        "response": response,
        "ground_truth": ground_truth,
        "pred_action": pred_action,
        "pred_point": pred_point,
        "pred_point_annotation": _pred_point_to_annotation_coords(pred_point) if pred_point is not None else None,
        "pred_valid": pred_valid,
        "gt_action": gt_action,
        "gt_point": gt_point,
        "gt_valid": gt_valid,
        "gt_bbox": gt_bbox,
        "reward": result,
    }
    try:
        with open(REWARD_LOG_PATH, "a") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except Exception:
        pass

    return result
