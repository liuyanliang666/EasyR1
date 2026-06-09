#!/bin/bash
# GPU placeholder script — runs the ALFRED GRPO training loop indefinitely
# without saving checkpoints, validating, or writing reward debug logs.
# Use this to hold GPUs (e.g. on a shared cluster) when you don't actually
# care about training results.

set -x

export PYTHONUNBUFFERED=1
export REWARD_LOG_PATH=/dev/null   # silence reward_debug.jsonl growth

MODEL_PATH=/mnt/shared-storage-user/luozhihao/codebase/huoshan/models/Qwen2.5-VL-7B-Instruct
ALFRED_ROOT=/mnt/shared-storage-user/luozhihao/codebase/code/alfred/data/json_2.1.0/train
TRAIN_FILE=/mnt/shared-storage-user/luozhihao/liuyanliang/EasyR1/scripts/data/alfred_topdown_dataset_downsampled.jsonl
VAL_FILE=/mnt/shared-storage-user/luozhihao/liuyanliang/EasyR1/scripts/data/alfred_topdown_dataset_downsampled.jsonl

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${VAL_FILE} \
    data.prompt_key=prompt \
    data.answer_key=answer \
    data.image_key=images \
    data.image_dir=${ALFRED_ROOT} \
    data.format_prompt=./examples/format_prompt/alfred_topdown.jinja \
    data.max_prompt_length=3072 \
    data.max_response_length=1024 \
    data.max_pixels=1048576 \
    data.rollout_batch_size=512 \
    data.val_batch_size=128 \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.global_batch_size=128 \
    worker.actor.micro_batch_size_per_device_for_update=4 \
    worker.actor.micro_batch_size_per_device_for_experience=16 \
    worker.rollout.tensor_parallel_size=2 \
    worker.rollout.n=8 \
    worker.rollout.temperature=1.0 \
    worker.reward.reward_type=sequential \
    worker.reward.reward_function=./examples/reward_function/alfred.py:compute_score \
    algorithm.adv_estimator=grpo \
    algorithm.disable_kl=False \
    algorithm.use_kl_loss=True \
    worker.actor.disable_kl=False \
    worker.actor.use_kl_loss=True \
    trainer.experiment_name=qwen2_5_vl_7b_alfred_holdgpu \
    trainer.n_gpus_per_node=8 \
    trainer.total_epochs=10000 \
    trainer.logger=[console] \
    trainer.save_freq=-1 \
    trainer.val_freq=-1 \
    trainer.val_before_train=False \
    trainer.find_last_checkpoint=False
