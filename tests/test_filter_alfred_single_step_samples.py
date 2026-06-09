import importlib.util
import json
import sys
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "filter_alfred_single_step_samples.py"
    spec = importlib.util.spec_from_file_location("filter_alfred_single_step_samples", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_interaction_samples_are_kept_without_calling_judge():
    module = _load_module()
    records = [
        {
            "answer": '[{"action_type": "PickupObject", "parameter": [200, 300]}]',
            "summary": "<summary><progress>I found the apple.</progress><spatial>Apple ahead.</spatial></summary>",
        }
    ]

    def fail_if_called(record, action):
        raise AssertionError("navigation judge should not be called for interaction actions")

    kept, stats = module.filter_records(records, judge_navigation=fail_if_called)

    assert kept == records
    assert stats.total == 1
    assert stats.kept_interaction == 1
    assert stats.judged_navigation == 0


def test_navigation_samples_are_kept_only_when_judge_says_keep():
    module = _load_module()
    records = [
        {
            "answer": '[{"action_type": "Move", "parameter": "forward"}]',
            "summary": "<summary><progress>I still need the mug.</progress><spatial>The mug is on the counter ahead with open floor between me and it.</spatial></summary>",
        },
        {
            "answer": '[{"action_type": "Rotate", "parameter": "left"}]',
            "summary": "<summary><progress>I have not found the mug yet.</progress><spatial>The room layout is unknown.</spatial></summary>",
        },
    ]

    def judge(record, action):
        return module.JudgeDecision(keep=action.parameter == "forward", reason="test decision")

    kept, stats = module.filter_records(records, judge_navigation=judge, annotate=True)

    assert len(kept) == 1
    assert kept[0]["answer"] == records[0]["answer"]
    assert kept[0]["filter_decision"]["reason"] == "test decision"
    assert stats.total == 2
    assert stats.judged_navigation == 2
    assert stats.kept_navigation == 1
    assert stats.dropped_navigation == 1


def test_build_navigation_prompt_focuses_on_summary_evidence_and_training_value():
    module = _load_module()
    record = {
        "prompt": "Task: Put a clean mug on the counter.\n<image>",
        "summary": "<summary><progress>I have the mug.</progress><spatial>The counter is directly ahead.</spatial></summary>",
        "held_object": "mug",
        "last_action": "PickupObject at [110, 220]",
        "recent_actions": ["Rotate right", "PickupObject at [110, 220]"],
        "teacher_subgoals": ["Find the mug", "Pick up the mug", "Put it on the counter"],
    }
    action = module.Action(action_type="Move", parameter="forward", raw={"action_type": "Move", "parameter": "forward"})

    prompt = module.build_navigation_judge_prompt(record, action)

    assert "single-step training" in prompt
    assert "Use only the text evidence" in prompt
    assert "Do not assume unseen image details" in prompt
    assert "reasonable and necessary" in prompt
    assert "Return JSON only" in prompt
    assert "Move forward" in prompt
    assert "The counter is directly ahead" in prompt
    assert "partly outside the current camera view" in prompt
    assert "target object is below the bottom edge of the view" in prompt
    assert "target object is above the top edge of the view" in prompt
    assert "handle" not in prompt.lower()


def test_parse_judge_response_accepts_fenced_json_and_requires_boolean_keep():
    module = _load_module()

    decision = module.parse_judge_response('```json\n{"keep": true, "reason": "summary supports it"}\n```')

    assert decision.keep is True
    assert decision.reason == "summary supports it"

    try:
        module.parse_judge_response('{"keep": "yes", "reason": "bad schema"}')
    except ValueError as exc:
        assert "boolean" in str(exc)
    else:
        raise AssertionError("expected invalid schema to fail")


def test_call_navigation_judge_passes_request_timeout_to_api_call():
    module = _load_module()
    captured = {}

    class _Message:
        content = '{"keep": false, "reason": "not grounded", "confidence": "high"}'

    class _Choice:
        message = _Message()

    class _Response:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    record = {
        "prompt": "Task: Find the mug.\n<image>",
        "summary": "<summary><progress>I have not found it.</progress><spatial>Unknown layout.</spatial></summary>",
    }
    action = module.Action(action_type="Rotate", parameter="left", raw={})

    module.call_navigation_judge(_Client(), "judge-model", record, action, request_timeout=17.5)

    assert captured["timeout"] == 17.5


def test_filter_records_reports_navigation_progress_events():
    module = _load_module()
    events = []
    records = [
        {"answer": '[{"action_type": "PickupObject", "parameter": [1, 2]}]'},
        {"answer": '[{"action_type": "Move", "parameter": "forward"}]'},
    ]

    def judge(record, action):
        return module.JudgeDecision(keep=False, reason="test")

    module.filter_records(records, judge_navigation=judge, progress_callback=events.append)

    assert events == [
        "judging navigation sample 2/2: Move:forward",
        "dropped navigation sample 2/2: Move:forward",
    ]


def test_streaming_filter_writes_checkpoint_for_dropped_records_and_rebuilds_output_on_resume(tmp_path):
    module = _load_module()
    output_path = tmp_path / "filtered.jsonl"
    checkpoint_path = tmp_path / "filtered.jsonl.checkpoint.jsonl"
    records = [
        {"trial_id": "trial-a", "low_idx": 0, "answer": '[{"action_type": "Move", "parameter": "forward"}]'},
        {"trial_id": "trial-a", "low_idx": 1, "answer": '[{"action_type": "PickupObject", "parameter": [1, 2]}]'},
        {"trial_id": "trial-a", "low_idx": 2, "answer": '[{"action_type": "Rotate", "parameter": "left"}]'},
    ]

    def judge(record, action):
        return module.JudgeDecision(keep=action.parameter == "left", reason="test")

    kept, stats = module.filter_records_to_jsonl(
        records,
        judge_navigation=judge,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
    )

    assert [record["low_idx"] for record in kept] == [1, 2]
    assert stats.total == 3
    assert stats.dropped_navigation == 1

    output_path.write_text('{"stale": true}\n', encoding="utf-8")
    resumed_kept, resumed_stats = module.filter_records_to_jsonl(
        records,
        judge_navigation=judge,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        resume=True,
    )

    output_records = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    checkpoint_records = [json.loads(line) for line in checkpoint_path.read_text(encoding="utf-8").splitlines()]

    assert [record["low_idx"] for record in resumed_kept] == [1, 2]
    assert [record["low_idx"] for record in output_records] == [1, 2]
    assert [entry["decision"] for entry in checkpoint_records] == [
        "dropped_navigation",
        "kept_interaction",
        "kept_navigation",
    ]
    assert resumed_stats.total == 3
    assert resumed_stats.dropped_navigation == 1


def test_streaming_filter_resumes_from_failed_sample_using_checkpoint(tmp_path):
    module = _load_module()
    output_path = tmp_path / "filtered.jsonl"
    checkpoint_path = tmp_path / "filtered.jsonl.checkpoint.jsonl"
    records = [
        {"answer": '[{"action_type": "PickupObject", "parameter": [1, 2]}]'},
        {"answer": '[{"action_type": "Move", "parameter": "forward"}]'},
        {"answer": '[{"action_type": "Rotate", "parameter": "left"}]'},
    ]
    seen = []

    def failing_judge(record, action):
        seen.append(action.canonical_key)
        raise RuntimeError("api down")

    try:
        module.filter_records_to_jsonl(
            records,
            judge_navigation=failing_judge,
            output_path=output_path,
            checkpoint_path=checkpoint_path,
        )
    except RuntimeError as exc:
        assert "api down" in str(exc)
    else:
        raise AssertionError("expected API failure")

    checkpoint_records = [json.loads(line) for line in checkpoint_path.read_text(encoding="utf-8").splitlines()]
    assert [entry["decision"] for entry in checkpoint_records] == ["kept_interaction"]
    assert seen == ["Move:forward"]

    resumed_seen = []

    def judge(record, action):
        resumed_seen.append(action.canonical_key)
        return module.JudgeDecision(keep=action.parameter == "left", reason="test")

    kept, stats = module.filter_records_to_jsonl(
        records,
        judge_navigation=judge,
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        resume=True,
    )

    assert [record["answer"] for record in kept] == [records[0]["answer"], records[2]["answer"]]
    assert resumed_seen == ["Move:forward", "Rotate:left"]
    assert stats.total == 3
    assert stats.dropped_navigation == 1


def test_build_anthropic_messages_request_uses_messages_api_format():
    module = _load_module()
    record = {
        "prompt": "Task: Find the mug.\n<image>",
        "summary": "<summary><progress>I am searching.</progress><spatial>The counter is left.</spatial></summary>",
    }
    action = module.Action(action_type="Rotate", parameter="left", raw={})

    request = module.build_anthropic_messages_request(
        "https://api.anthropic.com/v1",
        "sk-test",
        "claude-sonnet-4-20250514",
        record,
        action,
        anthropic_version="2023-06-01",
        max_tokens=256,
    )

    assert request.full_url == "https://api.anthropic.com/v1/messages"
    assert request.get_header("X-api-key") == "sk-test"
    assert request.get_header("Anthropic-version") == "2023-06-01"
    assert request.get_header("Content-type") == "application/json"
    body = json.loads(request.data.decode("utf-8"))
    assert body["model"] == "claude-sonnet-4-20250514"
    assert body["max_tokens"] == 256
    assert body["temperature"] == 0
    assert body["system"] == "You are a strict data-quality judge. Return only valid JSON."
    assert body["messages"][0]["role"] == "user"
    assert "Ground-truth navigation action to judge\nRotate left" in body["messages"][0]["content"]


def test_call_anthropic_navigation_judge_parses_text_content_response():
    module = _load_module()
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"content":[{"type":"text","text":"{\\"keep\\": true, \\"reason\\": \\"left landmark\\", \\"confidence\\": \\"high\\"}"}]}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return _Response()

    record = {
        "prompt": "Task: Find the mug.\n<image>",
        "summary": "<summary><progress>I am searching.</progress><spatial>The counter is left.</spatial></summary>",
    }
    action = module.Action(action_type="Rotate", parameter="left", raw={})

    decision = module.call_anthropic_navigation_judge(
        "https://api.anthropic.com/v1",
        "sk-test",
        "claude-sonnet-4-20250514",
        record,
        action,
        request_timeout=12,
        max_retries=0,
        urlopen=fake_urlopen,
    )

    assert captured == {"url": "https://api.anthropic.com/v1/messages", "timeout": 12}
    assert decision.keep is True
    assert decision.reason == "left landmark"
    assert decision.confidence == "high"
