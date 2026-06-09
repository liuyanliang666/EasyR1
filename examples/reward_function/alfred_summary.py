import json
import math
import os
import re
from typing import Any, Optional

REWARD_LOG_PATH = os.environ.get("REWARD_LOG_PATH", "reward_debug.jsonl")
MODEL_IMAGE_WIDTH = float(os.environ.get("ALFRED_MODEL_IMAGE_WIDTH", "600"))
MODEL_IMAGE_HEIGHT = float(os.environ.get("ALFRED_MODEL_IMAGE_HEIGHT", "600"))
ANNOTATION_WIDTH = float(os.environ.get("ALFRED_ANNOTATION_WIDTH", "300"))
ANNOTATION_HEIGHT = float(os.environ.get("ALFRED_ANNOTATION_HEIGHT", "300"))

INTERACTION_ACTIONS = {
    "PickupObject",
    "PutObject",
    "CloseObject",
    "OpenObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
}


NAVIGATION_ACTION_PARAMETERS = {
    "Move": {"forward", "backward"},
    "Rotate": {"left", "right"},
    "Look": {"up", "down"},
}

NAVIGATION_ACTION_KEYS = {
    f"{action_type}:{parameter}"
    for action_type, parameters in NAVIGATION_ACTION_PARAMETERS.items()
    for parameter in parameters
}

ALL_ACTIONS = INTERACTION_ACTIONS | NAVIGATION_ACTION_KEYS

FORMAT_NAVIGATION_ACTION_KEYS = NAVIGATION_ACTION_KEYS - {"Move:backward"}
FORMAT_ACTIONS = INTERACTION_ACTIONS | FORMAT_NAVIGATION_ACTION_KEYS


def _strip_code_fence(text: str) -> str:
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _parse_point(point: Any) -> Optional[list[float]]:
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return None
    try:
        return [float(point[0]), float(point[1])]
    except (TypeError, ValueError):
        return None


def _normalize_json_action(action_type: str, parameter: Any) -> tuple[str, Optional[list[float]], bool]:
    action_type = action_type.strip()
    if not action_type:
        return "", None, False

    if action_type in INTERACTION_ACTIONS:
        point = _parse_point(parameter)
        return action_type, point, True

    if action_type in NAVIGATION_ACTION_PARAMETERS:
        if isinstance(parameter, str):
            direction = parameter.strip().lower()
            return f"{action_type}:{direction}", None, True
        return action_type, None, True

    return action_type, None, False


def parse_action(text: str) -> tuple[str, Optional[list[float]], bool]:
    """Parse action from new JSON format only.

    Returns:
        canonical_action: e.g. "Move:forward" or "PickupObject"
        point: [x, y] for interaction actions
        valid: whether action structure matches expected schema
    """
    text = _strip_code_fence(text.strip())
    if not text:
        return "", None, False

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None:
        payload: Any = None
        if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
            payload = parsed[0]
        elif isinstance(parsed, dict):
            payload = parsed

        if isinstance(payload, dict):
            action_type = payload.get("action_type")
            if isinstance(action_type, str):
                return _normalize_json_action(action_type, payload.get("parameter"))
        return "", None, False
    return "", None, False


def point_reward(pred_point: list[float], gt_point: list[float], max_dist: float = 150.0) -> float:
    """Compute reward based on Euclidean distance between predicted and GT point.

    Returns 1.0 when points overlap, linearly decays to 0.0 at max_dist.
    """
    dist = math.sqrt((pred_point[0] - gt_point[0]) ** 2 + (pred_point[1] - gt_point[1]) ** 2)
    return max(0.0, 1.0 - dist / max_dist)


def _pred_point_to_annotation_coords(pred_point: list[float]) -> tuple[float, float]:
    """Convert predicted pixel coordinates (model 600x600 space) to annotation coordinate system (300x300)."""
    px, py = pred_point
    scale_x = ANNOTATION_WIDTH / MODEL_IMAGE_WIDTH
    scale_y = ANNOTATION_HEIGHT / MODEL_IMAGE_HEIGHT
    return px * scale_x, py * scale_y


def bbox_point_reward(pred_point: list[float], gt_bbox: list[float]) -> float:
    """Binary reward: 1 if predicted point lands inside GT bbox, else 0."""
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


def format_reward(response: str, pred_action: str, pred_point: Optional[list[float]], pred_valid: bool) -> float:
    """Format reward for the alfred_summary_v4_concise template.

    Expected layout: <summary>...<progress>...</progress>...<spatial>...</spatial>...</summary>
    followed by <think>...</think> and then <answer>...</answer>.
    """
    score = 0.0
    has_summary = bool(re.search(r"<summary>.*?</summary>", response, re.DOTALL))
    has_think = bool(re.search(r"<think>.*?</think>", response, re.DOTALL))
    has_answer = bool(re.search(r"<answer>.*?</answer>", response, re.DOTALL))

    # All three top-level tags present in correct order: summary < think < answer
    if has_summary and has_think and has_answer:
        summary_end = response.index("</summary>")
        think_start = response.index("<think>")
        think_end = response.index("</think>")
        answer_start = response.index("<answer>")
        if summary_end < think_start and think_end < answer_start:
            score += 0.25

    # Summary contains <progress> then <spatial> sub-blocks
    summary_match = re.search(r"<summary>(.*?)</summary>", response, re.DOTALL)
    if summary_match:
        summary_body = summary_match.group(1)
        progress_match = re.search(r"<progress>.*?</progress>", summary_body, re.DOTALL)
        spatial_match = re.search(r"<spatial>.*?</spatial>", summary_body, re.DOTALL)
        if progress_match and spatial_match and progress_match.start() < spatial_match.start():
            score += 0.25

    # Answer contains a recognized action
    if has_answer and pred_valid and pred_action in FORMAT_ACTIONS:
        score += 0.25

    # Interaction action includes a point, navigation action omits point
    if pred_action in INTERACTION_ACTIONS:
        if pred_point is not None:
            score += 0.25
    elif pred_action in FORMAT_NAVIGATION_ACTION_KEYS:
        if pred_point is None:
            score += 0.25
    return score


def extract_answer(text: str) -> str:
    """Extract content from <answer> tags. Falls back to raw text."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def _split_action_key(action_key: str) -> tuple[str, Optional[str]]:
    if ":" in action_key:
        action_type, parameter = action_key.split(":", 1)
        if action_type in NAVIGATION_ACTION_PARAMETERS:
            return action_type, parameter
    return action_key, None


def compute_score(reward_input: dict[str, Any]) -> dict[str, float]:
    if not isinstance(reward_input, dict):
        raise ValueError("Please use `reward_type=sequential` for alfred_summary reward function.")

    response = reward_input["response"].strip()
    ground_truth = reward_input["ground_truth"].strip()

    pred_action, pred_point, pred_valid = parse_action(extract_answer(response))
    gt_action, gt_point, gt_valid = parse_action(ground_truth)
    pred_action_type, pred_nav_param = _split_action_key(pred_action)
    gt_action_type, gt_nav_param = _split_action_key(gt_action)
    gt_bbox = reward_input.get("gt_bbox")

    # Reward action type and action parameter separately.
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

    # Format reward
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
        # Only report point_reward for point-based actions, so the averaged metric
        # is computed over relevant samples only.
        result["point_reward"] = parameter_score

    # Debug logging
    log_entry = {
        "response": response,
        "ground_truth": ground_truth,
        "pred_action": pred_action,
        "pred_point": pred_point,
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
