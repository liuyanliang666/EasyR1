import importlib.util
import json
import re
import sys
import unittest
from pathlib import Path


def _load_v4_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "generate_summaries_v4.py"
    spec = importlib.util.spec_from_file_location("generate_summaries_v4", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_v4_prompt_uses_current_gt_action_as_future_retrospective_label():
    module = _load_v4_module()

    prompt = module.build_teacher_prompt(
        task_desc="Pick up the alarm clock and turn on the lamp.",
        subgoals=["Find the alarm clock", "Pick up the alarm clock", "Turn on the lamp"],
        recent_actions=["Rotate right"],
        current_action_desc="PickupObject at [193, 112]",
        held_object=None,
        prev_summary="<summary><progress>Searching for the alarm clock.</progress><spatial>Bedroom ahead.</spatial></summary>",
        has_topdown=True,
    )

    assert "Expert next action for retrospective labeling" in prompt
    assert "PickupObject at [193, 112]" in prompt
    assert "will be executed AFTER the current observation" in prompt
    assert "Do not describe this action as already completed" in prompt
    assert "Do not reveal or hint at this action as the next action" in prompt
    assert "Keep spatial details such as object locations and robot" in prompt
    assert "put location and navigation" in prompt
    assert "not a reasoning trace" in prompt
    assert "brief inner progress note" in prompt
    assert "Avoid repeating the same sentence frame across consecutive steps" in prompt
    assert "<progress>" in prompt
    assert "<spatial>" in prompt
    assert "<subgoal_status>" not in prompt


def test_v4_parser_extracts_natural_language_progress_and_spatial():
    module = _load_v4_module()

    progress, spatial = module.parse_teacher_step_response(
        """
        <progress>
        The alarm clock has been found and is within reach. The main interaction is still unfinished.
        </progress>
        <spatial>
        The dresser is directly ahead. The lamp is on the left side of the dresser.
        </spatial>
        """
    )

    assert progress.startswith("The alarm clock has been found")
    assert "main interaction is still unfinished" in progress
    assert spatial == "The dresser is directly ahead. The lamp is on the left side of the dresser."


def test_anthropic_content_blocks_use_messages_image_format(monkeypatch):
    module = _load_v4_module()
    monkeypatch.setattr(module, "encode_image_from_path", lambda image_path, image_dir=None: "encoded-image")

    content = module.build_anthropic_content_blocks("judge prompt", ["frame.png"], image_dir="/images")

    assert content[0] == {"type": "text", "text": "judge prompt"}
    assert content[1]["type"] == "image"
    assert content[1]["source"]["type"] == "base64"
    assert content[1]["source"]["media_type"] == "image/jpeg"
    assert content[1]["source"]["data"] == "encoded-image"


def test_call_anthropic_teacher_model_uses_messages_api_and_parses_text_response():
    module = _load_v4_module()
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b'{"content":[{"type":"text","text":"<progress>done</progress><spatial>ahead</spatial>"}]}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _Response()

    config = module.AnthropicConfig(
        base_url="https://api.anthropic.com/v1",
        api_key="sk-test",
        version="2023-06-01",
        timeout=11,
        max_retries=0,
    )

    text = module.call_anthropic_teacher_model(
        config,
        [{"type": "text", "text": "prompt"}],
        model="claude-sonnet-4-20250514",
        temperature=0.2,
        max_tokens=333,
        urlopen=fake_urlopen,
    )

    assert text == "<progress>done</progress><spatial>ahead</spatial>"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["timeout"] == 11
    assert captured["headers"]["X-api-key"] == "sk-test"
    assert captured["headers"]["Anthropic-version"] == "2023-06-01"
    assert captured["body"]["model"] == "claude-sonnet-4-20250514"
    assert captured["body"]["max_tokens"] == 333
    assert captured["body"]["temperature"] == 0.2
    assert captured["body"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "prompt"}]}]


def test_call_teacher_model_keeps_openai_path_and_can_route_to_anthropic(monkeypatch):
    module = _load_v4_module()
    calls = []

    class _Message:
        content = "<progress>openai</progress><spatial>openai spatial</spatial>"

    class _Choice:
        message = _Message()

    class _Response:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    assert module.call_teacher_model(_Client(), "prompt", [], None, "gpt-4o") == (
        "<progress>openai</progress><spatial>openai spatial</spatial>"
    )
    assert calls[0]["messages"][0]["content"] == [{"type": "text", "text": "prompt"}]

    def fake_anthropic(config, content, model, temperature, max_tokens, urlopen=None):
        assert content == [{"type": "text", "text": "prompt"}]
        assert model == "claude-sonnet-4-20250514"
        return "<progress>anthropic</progress><spatial>anthropic spatial</spatial>"

    monkeypatch.setattr(module, "call_anthropic_teacher_model", fake_anthropic)
    anthropic_config = module.AnthropicConfig(base_url="https://api.anthropic.com/v1", api_key="sk-test")

    assert module.call_teacher_model(
        anthropic_config,
        "prompt",
        [],
        None,
        "claude-sonnet-4-20250514",
        provider="anthropic",
    ) == "<progress>anthropic</progress><spatial>anthropic spatial</spatial>"


class TestV4PromptProgressStyle(unittest.TestCase):
    def test_v4_prompt_keeps_subgoals_hidden_from_progress_wording(self):
        module = _load_v4_module()

        prompt = module.build_teacher_prompt(
            task_desc="Pick up the alarm clock and turn on the lamp.",
            subgoals=[
                "Find the alarm clock",
                "Pick up the alarm clock",
                "Find the lamp",
                "Turn on the lamp",
            ],
            recent_actions=["Rotate right"],
            current_action_desc="PickupObject at [193, 112]",
            held_object=None,
            prev_summary="<summary><progress>Searching for the alarm clock.</progress><spatial>Bedroom ahead.</spatial></summary>",
            has_topdown=False,
        )

        self.assertIn("planned sub-goals only as hidden scaffolding", prompt)
        self.assertIn("task-appropriate stage labels", prompt)
        self.assertNotIn("sub-goal completion report", prompt)
        self.assertNotIn("Three planned steps still sit ahead", prompt)
        self.assertNotIn("Two of four sub-goals are behind me", prompt)
        self.assertNotIn("pickup stage", prompt)
        self.assertNotIn("placement stage", prompt)

    def test_v4_prompt_uses_generic_progress_frames_not_clock_lamp_examples(self):
        module = _load_v4_module()

        prompt = module.build_teacher_prompt(
            task_desc="Put a heated potato in the fridge.",
            subgoals=[
                "Find the potato",
                "Heat the potato",
                "Find the fridge",
                "Put the potato in the fridge",
            ],
            recent_actions=["OpenObject at [180, 320]"],
            current_action_desc="PutObject at [250, 290]",
            held_object="potato",
            prev_summary="<summary><progress>The potato is heated, and the fridge is open.</progress><spatial>Fridge ahead.</spatial></summary>",
            has_topdown=False,
        )

        self.assertIn("completed-vs-remaining contrast", prompt)
        self.assertIn("target-found-vs-not-yet-handled", prompt)
        self.assertIn("state-change still pending", prompt)
        self.assertNotIn("I have the clock now, but the lamp is still off.", prompt)
        self.assertNotIn("I'm in the pickup phase now", prompt)
        self.assertNotIn("Clock secured in hand", prompt)
        self.assertNotIn("placement stage", prompt)

    def test_v4_prompt_uses_simpler_task_object_memory_rule(self):
        module = _load_v4_module()

        prompt = module.build_teacher_prompt(
            task_desc="Put a heated potato in the fridge.",
            subgoals=[
                "Find the potato",
                "Heat the potato",
                "Find the fridge",
                "Put the potato in the fridge",
            ],
            recent_actions=["OpenObject at [180, 320]"],
            current_action_desc="PutObject at [250, 290]",
            held_object="potato",
            prev_summary="<summary><progress>The potato is heated, and the fridge is open.</progress><spatial>Fridge ahead.</spatial></summary>",
            has_topdown=False,
        )

        self.assertIn("Maintain spatial memory for task-relevant objects across steps.", prompt)
        self.assertIn("Do not restate every task-relevant object on every step", prompt)
        self.assertIn("Mention objects whose location or state is newly observed, updated,", prompt)
        self.assertNotIn("Use one of three states for every task-relevant object", prompt)
        self.assertNotIn("Observed — directly seen", prompt)
        self.assertNotIn("Expected — not yet directly observed", prompt)
        self.assertNotIn("Unconfirmed — never observed", prompt)
        self.assertNotIn("Prefer mentioning objects whose location or state is newly observed", prompt)

    def test_v4_prompt_says_spatial_should_focus_on_task_relevant_objects(self):
        module = _load_v4_module()

        prompt = module.build_teacher_prompt(
            task_desc="Pick up the alarm clock and turn on the lamp.",
            subgoals=[
                "Find the alarm clock",
                "Pick up the alarm clock",
                "Find the lamp",
                "Turn on the lamp",
            ],
            recent_actions=["Rotate right"],
            current_action_desc="PickupObject at [193, 112]",
            held_object=None,
            prev_summary="<summary><progress>Searching for the alarm clock.</progress><spatial>Bedroom ahead.</spatial></summary>",
            has_topdown=False,
        )

        self.assertIn("In <spatial>, mention task-relevant objects and landmarks needed for navigation.", prompt)
        self.assertIn("Do not mention unrelated objects unless they directly matter for navigation", prompt)


class TestConciseTemplateExamples(unittest.TestCase):
    def test_concise_template_spatial_examples_use_varied_openers(self):
        template_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "format_prompt"
            / "alfred_summary_v4_concise.jinja"
        )
        text = template_path.read_text()

        self.assertIn("The side table at front-right is empty.", text)
        self.assertIn("A blank hallway wall blocks forward travel at close range.", text)
        self.assertIn("The open fridge is directly ahead at close range,", text)
        self.assertIn("The watch actually rests on the bed pillow", text)
        self.assertNotIn("The robot now faces a kitchen counter with a sink", text)

    def test_concise_template_progress_examples_use_varied_first_person_openers(self):
        template_path = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "format_prompt"
            / "alfred_summary_v4_concise.jinja"
        )
        text = template_path.read_text()
        progress_blocks = re.findall(r"<progress>\n(.*?)\n</progress>", text, flags=re.S)
        self.assertGreaterEqual(len(progress_blocks), 8)

        openers = []
        for block in progress_blocks:
            first_sentence = block.strip().split(".")[0].strip()
            self.assertRegex(first_sentence, r"\b(I|I'm|I’ve|I've)\b")
            words = first_sentence.split()
            openers.append(" ".join(words[:2]))

        self.assertGreaterEqual(len(set(openers)), 4)
