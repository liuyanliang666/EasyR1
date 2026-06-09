# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from PIL.Image import Image

from verl.utils.dataset import RLHFDataset, _strip_leading_default_system_prompt
from verl.utils.tokenizer import get_processor, get_tokenizer


def test_strip_leading_default_system_prompt():
    prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    qwen_prompt = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    expected = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"

    assert _strip_leading_default_system_prompt(prompt) == expected
    assert _strip_leading_default_system_prompt(qwen_prompt) == expected


@pytest.mark.parametrize("use_fast", [True, False])
def test_image_dataset(use_fast: bool):
    tokenizer = get_tokenizer("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=use_fast)
    processor = get_processor("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=use_fast)
    dataset = RLHFDataset(
        data_path="hiyouga/geometry3k@test",
        tokenizer=tokenizer,
        processor=processor,
        prompt_key="problem",
        answer_key="answer",
        image_key="images",
        max_prompt_length=16,
        truncation="right",
        filter_overlong_prompts=False,
    )

    example = dataset[0]
    messages = dataset._build_messages(dataset.dataset[0])
    prompt = _strip_leading_default_system_prompt(
        processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False), messages
    )
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)[:16]

    assert prompt.startswith("<|im_start|>user\n")
    assert "You are a helpful assistant." not in prompt
    assert set(example.keys()) == {
        "input_ids",
        "attention_mask",
        "position_ids",
        "raw_prompt_ids",
        "ground_truth",
        "multi_modal_data",
    }
    assert torch.all(example["input_ids"] == torch.tensor(token_ids))
    assert torch.all(example["attention_mask"] == torch.ones(16))
    assert torch.all(example["position_ids"] == torch.arange(16).unsqueeze(0).expand(4, -1))
    assert list(example["position_ids"].size()) == [4, 16]
    assert example["raw_prompt_ids"] == token_ids
    assert example["ground_truth"] == "48"
    assert isinstance(example["multi_modal_data"]["images"][0], Image)


if __name__ == "__main__":
    test_strip_leading_default_system_prompt()
    test_image_dataset(True)
