import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional


INTERACTION_ACTIONS = {
    "PickupObject",
    "PutObject",
    "OpenObject",
    "CloseObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
}

NAVIGATION_ACTIONS = {
    ("Move", "forward"),
    ("Move", "backward"),
    ("Rotate", "right"),
    ("Rotate", "left"),
    ("Look", "up"),
    ("Look", "down"),
}

LEGACY_NAVIGATION_ACTION_MAP = {
    "MoveAhead_25": ("Move", "forward"),
    "MoveBack_25": ("Move", "backward"),
    "RotateRight_90": ("Rotate", "right"),
    "RotateLeft_90": ("Rotate", "left"),
    "LookDown_15": ("Look", "down"),
    "LookUp_15": ("Look", "up"),
}

DEFAULT_ACTION_KEYS = ("answer", "gt_action", "ground_truth")
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
JUDGE_SYSTEM_PROMPT = "You are a strict data-quality judge. Return only valid JSON."


@dataclass(frozen=True)
class Action:
    action_type: str
    parameter: Any
    raw: Any

    @property
    def canonical_key(self) -> str:
        if isinstance(self.parameter, str):
            return f"{self.action_type}:{self.parameter.strip().lower()}"
        return self.action_type

    @property
    def is_interaction(self) -> bool:
        return self.action_type in INTERACTION_ACTIONS

    @property
    def is_navigation(self) -> bool:
        return (self.action_type, self._normalized_parameter()) in NAVIGATION_ACTIONS

    def _normalized_parameter(self) -> Optional[str]:
        if not isinstance(self.parameter, str):
            return None
        return self.parameter.strip().lower()


@dataclass(frozen=True)
class JudgeDecision:
    keep: bool
    reason: str
    confidence: Optional[str] = None


@dataclass
class FilterStats:
    total: int = 0
    kept_total: int = 0
    kept_interaction: int = 0
    judged_navigation: int = 0
    kept_navigation: int = 0
    dropped_navigation: int = 0
    invalid_action: int = 0
    other_action: int = 0


def _normalize_legacy_action(action_type: str) -> tuple[str, Any]:
    if action_type in LEGACY_NAVIGATION_ACTION_MAP:
        return LEGACY_NAVIGATION_ACTION_MAP[action_type]
    return action_type, None


def parse_action_value(value: Any) -> Optional[Action]:
    if value is None:
        return None

    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return _parse_legacy_text_action(text)

    payload = None
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        payload = parsed[0]
    elif isinstance(parsed, dict):
        payload = parsed

    if not isinstance(payload, dict):
        return None

    action_type = str(payload.get("action_type", "")).strip()
    parameter = payload.get("parameter")
    if not action_type:
        return None

    if action_type in LEGACY_NAVIGATION_ACTION_MAP:
        action_type, parameter = LEGACY_NAVIGATION_ACTION_MAP[action_type]

    return Action(action_type=action_type, parameter=parameter, raw=payload)


def _parse_legacy_text_action(text: str) -> Optional[Action]:
    point_match = re.match(r"^(\S+)\s*\[([^\]]+)\]\s*$", text)
    if point_match:
        action_type = point_match.group(1).strip()
        point_text = point_match.group(2).strip()
        try:
            parameter = [float(item.strip()) for item in point_text.split(",")]
        except ValueError:
            parameter = point_text
        return Action(action_type=action_type, parameter=parameter, raw=text)

    words = text.split()
    if not words:
        return None

    action_type = words[0].strip()
    if action_type in LEGACY_NAVIGATION_ACTION_MAP:
        mapped_action, mapped_parameter = _normalize_legacy_action(action_type)
        return Action(action_type=mapped_action, parameter=mapped_parameter, raw=text)

    if action_type in {"Move", "Rotate", "Look"} and len(words) >= 2:
        return Action(action_type=action_type, parameter=words[1].strip().lower(), raw=text)

    return Action(action_type=action_type, parameter=None, raw=text)


def extract_action(record: dict[str, Any], action_key: Optional[str] = None) -> Optional[Action]:
    keys = (action_key,) if action_key else DEFAULT_ACTION_KEYS
    for key in keys:
        if key is None:
            continue
        if key not in record:
            continue
        action = parse_action_value(record.get(key))
        if action is not None:
            return action
    return None


def _clean_task_prompt(prompt: Any) -> str:
    if prompt is None:
        return ""
    return str(prompt).replace("<image>", "").strip()


def _format_recent_actions(record: dict[str, Any]) -> str:
    recent_actions = record.get("recent_actions", [])
    if isinstance(recent_actions, list):
        return ", ".join(str(action) for action in recent_actions[-6:]) or "(none)"
    return str(recent_actions).strip() or "(none)"


def _format_subgoals(record: dict[str, Any]) -> str:
    subgoals = record.get("teacher_subgoals") or record.get("high_descs")
    if isinstance(subgoals, list):
        return "\n".join(f"- {item}" for item in subgoals) or "(not provided)"
    if subgoals:
        return str(subgoals)
    return "(not provided)"


def format_action_for_prompt(action: Action) -> str:
    if isinstance(action.parameter, str):
        return f"{action.action_type} {action.parameter.strip().lower()}"
    return f"{action.action_type} {action.parameter}"


def build_navigation_judge_prompt(record: dict[str, Any], action: Action) -> str:
    task = _clean_task_prompt(record.get("prompt"))
    summary = str(record.get("summary", "")).strip() or "(missing)"
    held_object = str(record.get("held_object", "unknown")).strip() or "unknown"
    last_action = str(record.get("last_action", "unknown")).strip() or "unknown"
    recent_actions = _format_recent_actions(record)
    subgoals = _format_subgoals(record)
    action_text = format_action_for_prompt(action)

    return f"""You are filtering ALFRED robot navigation samples for single-step training.

Goal: keep a navigation ground-truth action only when the provided summary makes this exact action both reasonable and necessary for the next step. The sample should teach a model a useful single-step decision from textual state, not just add generic exploration noise.

Use only the text evidence below: task text, current history summary, held object, last action, recent actions, and optional subgoals. Do not assume unseen image details. Do not keep a sample only because the action could be plausible in many rooms.

Keep when the text evidence clearly supports the exact navigation action, for example:
- Move forward/backward is needed to approach a remembered visible target, reachable surface, doorway, or interaction location, or to back away from being too close/blocked.
- Rotate left/right is needed because the summary remembers a relevant object, room, doorway, or landmark in that direction, or says the current facing is blocked/dead-ended and the specified turn recovers progress.
- Look up/down is needed because the summary says the target area is above/below the current view, a relevant object is partly outside the current camera view, the target object is below the bottom edge of the view, the target object is above the top edge of the view, or a surface at that height needs inspection.

Drop when the summary only says the robot is searching, the layout is unknown, the action is generic exploration, the specified direction is not grounded in text, the text contradicts the action, or the value depends on visual evidence not present in the summary.

Return JSON only with this schema:
{{"keep": true|false, "reason": "short reason grounded in the summary", "confidence": "high|medium|low"}}

## Task
{task or "(not provided)"}

## Current summary
{summary}

## Held object
{held_object}

## Last action
{last_action}

## Recent actions
{recent_actions}

## Optional planned subgoals / high-level descriptions
{subgoals}

## Ground-truth navigation action to judge
{action_text}
"""


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return stripped


def parse_judge_response(text: str) -> JudgeDecision:
    payload = json.loads(_strip_json_fence(text))
    if not isinstance(payload, dict):
        raise ValueError("Judge response must be a JSON object.")
    keep = payload.get("keep")
    if not isinstance(keep, bool):
        raise ValueError("Judge response field 'keep' must be boolean.")
    reason = str(payload.get("reason", "")).strip()
    confidence = payload.get("confidence")
    if confidence is not None:
        confidence = str(confidence).strip() or None
    return JudgeDecision(keep=keep, reason=reason, confidence=confidence)


def extract_message_content(response: Any) -> str:
    choice = response.choices[0]
    message = choice.message
    if isinstance(message, dict):
        return str(message.get("content", "")).strip()
    return str(getattr(message, "content", "")).strip()


def call_navigation_judge(
    client: Any,
    model: str,
    record: dict[str, Any],
    action: Action,
    *,
    use_response_format: bool = True,
    request_timeout: Optional[float] = None,
) -> JudgeDecision:
    prompt = build_navigation_judge_prompt(record, action)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": JUDGE_SYSTEM_PROMPT,
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
    }
    if request_timeout is not None:
        kwargs["timeout"] = request_timeout
    if use_response_format:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return parse_judge_response(extract_message_content(response))


def _anthropic_messages_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    if normalized.endswith("/messages"):
        return normalized
    return f"{normalized}/messages"


def build_anthropic_messages_request(
    base_url: str,
    api_key: str,
    model: str,
    record: dict[str, Any],
    action: Action,
    *,
    anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
    max_tokens: int = 512,
) -> urllib.request.Request:
    prompt = build_navigation_judge_prompt(record, action)
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "system": JUDGE_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }
    return urllib.request.Request(
        _anthropic_messages_url(base_url),
        data=json.dumps(body).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": anthropic_version,
        },
        method="POST",
    )


def _extract_anthropic_text(response_payload: dict[str, Any]) -> str:
    content = response_payload.get("content")
    if not isinstance(content, list):
        raise ValueError("Anthropic response missing content list.")
    text_parts = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text_parts.append(str(item.get("text", "")))
    text = "".join(text_parts).strip()
    if not text:
        raise ValueError("Anthropic response did not contain text content.")
    return text


def call_anthropic_navigation_judge(
    base_url: str,
    api_key: str,
    model: str,
    record: dict[str, Any],
    action: Action,
    *,
    anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
    max_tokens: int = 512,
    request_timeout: Optional[float] = None,
    max_retries: int = 1,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
) -> JudgeDecision:
    last_exc: Optional[BaseException] = None
    attempts = max(0, max_retries) + 1
    for attempt in range(attempts):
        request = build_anthropic_messages_request(
            base_url,
            api_key,
            model,
            record,
            action,
            anthropic_version=anthropic_version,
            max_tokens=max_tokens,
        )
        try:
            with urlopen(request, timeout=request_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Anthropic response must be a JSON object.")
            return parse_judge_response(_extract_anthropic_text(payload))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_exc = RuntimeError(f"Anthropic HTTP {exc.code}: {body}")
        except Exception as exc:
            last_exc = exc

        if attempt + 1 < attempts:
            time.sleep(min(2**attempt, 5))

    assert last_exc is not None
    raise last_exc


def filter_records(
    records: Iterable[dict[str, Any]],
    judge_navigation: Callable[[dict[str, Any], Action], JudgeDecision],
    *,
    action_key: Optional[str] = None,
    annotate: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[list[dict[str, Any]], FilterStats]:
    kept: list[dict[str, Any]] = []
    stats = FilterStats()
    total = len(records) if hasattr(records, "__len__") else None

    for record in records:
        stats.total += 1
        sample_ref = f"{stats.total}/{total}" if total is not None else str(stats.total)
        action = extract_action(record, action_key=action_key)
        if action is None:
            stats.invalid_action += 1
            continue

        if action.is_interaction:
            output_record = dict(record) if annotate else record
            if annotate:
                output_record["filter_decision"] = {
                    "keep": True,
                    "category": "interaction",
                    "reason": "interaction actions are always kept",
                }
            kept.append(output_record)
            stats.kept_interaction += 1
            stats.kept_total += 1
            continue

        if action.is_navigation:
            stats.judged_navigation += 1
            if progress_callback is not None:
                progress_callback(f"judging navigation sample {sample_ref}: {action.canonical_key}")
            try:
                decision = judge_navigation(record, action)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed judging navigation sample {sample_ref} ({action.canonical_key}): {exc}"
                ) from exc
            if decision.keep:
                output_record = dict(record) if annotate else record
                if annotate:
                    output_record["filter_decision"] = {
                        "keep": True,
                        "category": "navigation",
                        "reason": decision.reason,
                        "confidence": decision.confidence,
                    }
                kept.append(output_record)
                stats.kept_navigation += 1
                stats.kept_total += 1
                if progress_callback is not None:
                    progress_callback(f"kept navigation sample {sample_ref}: {action.canonical_key}")
            else:
                stats.dropped_navigation += 1
                if progress_callback is not None:
                    progress_callback(f"dropped navigation sample {sample_ref}: {action.canonical_key}")
            continue

        stats.other_action += 1

    return kept, stats


def read_jsonl(path: Path, max_records: Optional[int] = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}.")
            records.append(record)
            if max_records is not None and len(records) >= max_records:
                break
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def default_checkpoint_path(output_path: Path) -> Path:
    return Path(f"{output_path}.checkpoint.jsonl")


def build_sample_key(record: dict[str, Any], input_index: int) -> str:
    trial_id = record.get("trial_id")
    low_idx = record.get("low_idx")
    if trial_id is not None and low_idx is not None:
        return f"{trial_id}:{low_idx}"
    return f"idx:{input_index}"


def _update_stats_from_decision(stats: FilterStats, decision: str) -> None:
    stats.total += 1
    if decision == "kept_interaction":
        stats.kept_interaction += 1
        stats.kept_total += 1
    elif decision == "kept_navigation":
        stats.judged_navigation += 1
        stats.kept_navigation += 1
        stats.kept_total += 1
    elif decision == "dropped_navigation":
        stats.judged_navigation += 1
        stats.dropped_navigation += 1
    elif decision == "invalid_action":
        stats.invalid_action += 1
    elif decision == "other_action":
        stats.other_action += 1
    else:
        raise ValueError(f"Unknown checkpoint decision: {decision}")


def load_filter_checkpoint(checkpoint_path: Path) -> tuple[set[str], list[dict[str, Any]], FilterStats]:
    processed_keys: set[str] = set()
    kept: list[dict[str, Any]] = []
    stats = FilterStats()
    if not checkpoint_path.exists():
        return processed_keys, kept, stats

    with checkpoint_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {checkpoint_path}:{line_no}: {exc}") from exc
            if not isinstance(entry, dict):
                raise ValueError(f"Expected JSON object at {checkpoint_path}:{line_no}.")
            sample_key = str(entry.get("sample_key", "")).strip()
            if not sample_key:
                raise ValueError(f"Missing sample_key at {checkpoint_path}:{line_no}.")
            if sample_key in processed_keys:
                continue
            decision = str(entry.get("decision", "")).strip()
            _update_stats_from_decision(stats, decision)
            processed_keys.add(sample_key)
            output_record = entry.get("output_record")
            if output_record is not None:
                if not isinstance(output_record, dict):
                    raise ValueError(f"Expected output_record object at {checkpoint_path}:{line_no}.")
                kept.append(output_record)

    return processed_keys, kept, stats


def _write_jsonl_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _checkpoint_entry(
    *,
    input_index: int,
    sample_key: str,
    decision: str,
    action: Optional[Action],
    output_record: Optional[dict[str, Any]] = None,
    judge_decision: Optional[JudgeDecision] = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "input_index": input_index,
        "sample_key": sample_key,
        "decision": decision,
    }
    if action is not None:
        entry["action"] = {
            "action_type": action.action_type,
            "parameter": action.parameter,
            "canonical_key": action.canonical_key,
        }
    if judge_decision is not None:
        entry["judge_decision"] = {
            "keep": judge_decision.keep,
            "reason": judge_decision.reason,
            "confidence": judge_decision.confidence,
        }
    if output_record is not None:
        entry["output_record"] = output_record
    return entry


def filter_records_to_jsonl(
    records: Iterable[dict[str, Any]],
    judge_navigation: Callable[[dict[str, Any], Action], JudgeDecision],
    *,
    output_path: Path,
    checkpoint_path: Optional[Path] = None,
    resume: bool = False,
    action_key: Optional[str] = None,
    annotate: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> tuple[list[dict[str, Any]], FilterStats]:
    checkpoint_path = checkpoint_path or default_checkpoint_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        processed_keys, kept, stats = load_filter_checkpoint(checkpoint_path)
        write_jsonl(output_path, kept)
    else:
        processed_keys = set()
        kept = []
        stats = FilterStats()
        output_path.open("w", encoding="utf-8").close()
        checkpoint_path.open("w", encoding="utf-8").close()

    total = len(records) if hasattr(records, "__len__") else None
    with output_path.open("a", encoding="utf-8") as output_file:
        with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
            for input_index, record in enumerate(records):
                sample_key = build_sample_key(record, input_index)
                if sample_key in processed_keys:
                    continue

                sample_ref = f"{input_index + 1}/{total}" if total is not None else str(input_index + 1)
                action = extract_action(record, action_key=action_key)
                if action is None:
                    stats.invalid_action += 1
                    stats.total += 1
                    _write_jsonl_line(
                        checkpoint_file,
                        _checkpoint_entry(
                            input_index=input_index,
                            sample_key=sample_key,
                            decision="invalid_action",
                            action=None,
                        ),
                    )
                    processed_keys.add(sample_key)
                    continue

                if action.is_interaction:
                    output_record = dict(record) if annotate else record
                    if annotate:
                        output_record["filter_decision"] = {
                            "keep": True,
                            "category": "interaction",
                            "reason": "interaction actions are always kept",
                        }
                    kept.append(output_record)
                    stats.kept_interaction += 1
                    stats.kept_total += 1
                    stats.total += 1
                    _write_jsonl_line(output_file, output_record)
                    _write_jsonl_line(
                        checkpoint_file,
                        _checkpoint_entry(
                            input_index=input_index,
                            sample_key=sample_key,
                            decision="kept_interaction",
                            action=action,
                            output_record=output_record,
                        ),
                    )
                    processed_keys.add(sample_key)
                    continue

                if action.is_navigation:
                    stats.judged_navigation += 1
                    stats.total += 1
                    if progress_callback is not None:
                        progress_callback(f"judging navigation sample {sample_ref}: {action.canonical_key}")
                    try:
                        decision = judge_navigation(record, action)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Failed judging navigation sample {sample_ref} ({action.canonical_key}): {exc}"
                        ) from exc
                    if decision.keep:
                        output_record = dict(record) if annotate else record
                        if annotate:
                            output_record["filter_decision"] = {
                                "keep": True,
                                "category": "navigation",
                                "reason": decision.reason,
                                "confidence": decision.confidence,
                            }
                        kept.append(output_record)
                        stats.kept_navigation += 1
                        stats.kept_total += 1
                        _write_jsonl_line(output_file, output_record)
                        _write_jsonl_line(
                            checkpoint_file,
                            _checkpoint_entry(
                                input_index=input_index,
                                sample_key=sample_key,
                                decision="kept_navigation",
                                action=action,
                                output_record=output_record,
                                judge_decision=decision,
                            ),
                        )
                        if progress_callback is not None:
                            progress_callback(f"kept navigation sample {sample_ref}: {action.canonical_key}")
                    else:
                        stats.dropped_navigation += 1
                        _write_jsonl_line(
                            checkpoint_file,
                            _checkpoint_entry(
                                input_index=input_index,
                                sample_key=sample_key,
                                decision="dropped_navigation",
                                action=action,
                                judge_decision=decision,
                            ),
                        )
                        if progress_callback is not None:
                            progress_callback(f"dropped navigation sample {sample_ref}: {action.canonical_key}")
                    processed_keys.add(sample_key)
                    continue

                stats.other_action += 1
                stats.total += 1
                _write_jsonl_line(
                    checkpoint_file,
                    _checkpoint_entry(
                        input_index=input_index,
                        sample_key=sample_key,
                        decision="other_action",
                        action=action,
                    ),
                )
                processed_keys.add(sample_key)

    return kept, stats


def print_stats(stats: FilterStats) -> None:
    print(f"total={stats.total}")
    print(f"kept_total={stats.kept_total}")
    print(f"kept_interaction={stats.kept_interaction}")
    print(f"judged_navigation={stats.judged_navigation}")
    print(f"kept_navigation={stats.kept_navigation}")
    print(f"dropped_navigation={stats.dropped_navigation}")
    print(f"invalid_action={stats.invalid_action}")
    print(f"other_action={stats.other_action}")


def _resolve_path(positional: Optional[str], option_value: Optional[str], name: str) -> Path:
    value = option_value or positional
    if not value:
        raise ValueError(f"Missing {name}. Provide positional {name} or --{name}.")
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter ALFRED JSONL samples for single-step training: keep interaction actions, "
            "and ask an OpenAI-compatible LLM to judge whether navigation actions are supported by the summary."
        )
    )
    parser.add_argument("input_jsonl", nargs="?", help="Path to input JSONL.")
    parser.add_argument("output_jsonl", nargs="?", help="Path to output JSONL.")
    parser.add_argument("--input", dest="input_opt", help="Path to input JSONL.")
    parser.add_argument("--output", dest="output_opt", help="Path to output JSONL.")
    parser.add_argument("--action-key", default=None, help="Action field key. Defaults to answer/gt_action/ground_truth.")
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        default="openai",
        help="API protocol/provider to use for navigation judging. Default: openai.",
    )
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), help="Judge model name.")
    parser.add_argument("--base-url", default=None, help="API base URL.")
    parser.add_argument("--api-key", default=None, help="API key.")
    parser.add_argument(
        "--anthropic-version",
        default=os.environ.get("ANTHROPIC_VERSION", DEFAULT_ANTHROPIC_VERSION),
        help=f"Anthropic API version header. Default: {DEFAULT_ANTHROPIC_VERSION}.",
    )
    parser.add_argument(
        "--anthropic-max-tokens",
        type=int,
        default=512,
        help="max_tokens for Anthropic Messages API judge responses. Default: 512.",
    )
    parser.add_argument("--annotate", action="store_true", help="Add filter_decision metadata to kept records.")
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=60.0,
        help="Per-request API timeout in seconds. Default: 60.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="OpenAI client retry count for transient API failures. Default: 1.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-navigation progress logs on stderr.")
    parser.add_argument(
        "--no-response-format",
        action="store_true",
        help="Do not pass response_format={type: json_object}; useful for compatible APIs that reject it.",
    )
    parser.add_argument("--max-records", type=int, default=None, help="Debug limit on input records.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing checkpoint sidecar file.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to resume checkpoint JSONL. Default: <output_jsonl>.checkpoint.jsonl.",
    )
    parser.add_argument(
        "--dry-run-prompts",
        type=int,
        default=0,
        help="Print the first N navigation judge prompts and exit without writing output.",
    )
    args = parser.parse_args()

    input_path = _resolve_path(args.input_jsonl, args.input_opt, "input")
    output_path = _resolve_path(args.output_jsonl, args.output_opt, "output")
    if not args.quiet:
        print(f"reading input: {input_path}", file=sys.stderr, flush=True)
    records = read_jsonl(input_path, max_records=args.max_records)
    if not args.quiet:
        print(f"loaded_records={len(records)}", file=sys.stderr, flush=True)

    if args.dry_run_prompts:
        printed = 0
        for record in records:
            action = extract_action(record, action_key=args.action_key)
            if action is None or not action.is_navigation:
                continue
            print(build_navigation_judge_prompt(record, action))
            printed += 1
            if printed >= args.dry_run_prompts:
                break
        print(f"printed_navigation_prompts={printed}", file=sys.stderr)
        return

    if args.provider == "openai":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise SystemExit(
                "The openai package is required for --provider openai. Install it or use --dry-run-prompts."
            ) from exc

        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
        base_url = args.base_url or os.environ.get("OPENAI_BASE_URL")
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=args.request_timeout,
            max_retries=args.max_retries,
        )

        def judge(record: dict[str, Any], action: Action) -> JudgeDecision:
            return call_navigation_judge(
                client,
                args.model,
                record,
                action,
                use_response_format=not args.no_response_format,
                request_timeout=args.request_timeout,
            )

    else:
        api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise SystemExit("Missing Anthropic API key. Pass --api-key or set ANTHROPIC_API_KEY.")
        base_url = args.base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1"

        def judge(record: dict[str, Any], action: Action) -> JudgeDecision:
            return call_anthropic_navigation_judge(
                base_url,
                api_key,
                args.model,
                record,
                action,
                anthropic_version=args.anthropic_version,
                max_tokens=args.anthropic_max_tokens,
                request_timeout=args.request_timeout,
                max_retries=args.max_retries,
            )

    progress_callback = None if args.quiet else lambda message: print(message, file=sys.stderr, flush=True)
    checkpoint_path = args.checkpoint or default_checkpoint_path(output_path)
    if args.resume and not args.quiet:
        print(f"resuming from checkpoint: {checkpoint_path}", file=sys.stderr, flush=True)
    kept, stats = filter_records_to_jsonl(
        records,
        judge_navigation=judge,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
        action_key=args.action_key,
        annotate=args.annotate,
        progress_callback=progress_callback,
    )
    print(f"input={input_path}")
    print(f"output={output_path}")
    print(f"checkpoint={checkpoint_path}")
    print(f"provider={args.provider}")
    print(f"model={args.model}")
    print_stats(stats)


if __name__ == "__main__":
    main()
