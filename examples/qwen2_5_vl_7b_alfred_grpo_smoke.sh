#!/bin/bash

set -xeuo pipefail

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled

MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct  # replace with your local model path if needed
ALFRED_ROOT=/Users/mac/python/alfred_test/alfred_data
TRAIN_FILE=/Users/mac/python/alfred_test/alfred_dataset_v2.jsonl
VAL_FILE=/Users/mac/python/alfred_test/alfred_dataset_v2.jsonl

# Smoke test config: run only 1 training step to verify end-to-end pipeline.
python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${VAL_FILE} \
    data.prompt_key=prompt \
    data.answer_key=answer \
    data.image_key=images \
    data.image_dir=${ALFRED_ROOT} \
    data.format_prompt=./examples/format_prompt/alfred.jinja \
    data.max_prompt_length=2048 \
    data.max_response_length=128 \
    data.rollout_batch_size=8 \
    data.mini_rollout_batch_size=4 \
    data.val_batch_size=8 \
    worker.actor.global_batch_size=8 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.n=2 \
    worker.rollout.gpu_memory_utilization=0.5 \
    worker.reward.reward_type=sequential \
    worker.reward.reward_function=./examples/reward_function/alfred.py:compute_score \
    algorithm.disable_kl=True \
    algorithm.use_kl_loss=False \
    worker.actor.disable_kl=True \
    worker.actor.use_kl_loss=False \
    trainer.experiment_name=qwen2_5_vl_7b_alfred_grpo_smoke \
    trainer.n_gpus_per_node=1 \
    trainer.total_epochs=1 \
    trainer.max_steps=1 \
    trainer.val_before_train=False \
    trainer.val_freq=-1 \
    trainer.save_freq=-1
