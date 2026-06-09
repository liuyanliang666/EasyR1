#!/bin/bash

set -x

export PYTHONUNBUFFERED=1

MODEL_PATH=/mnt/shared-storage-user/steai_share/hf-hub/Qwen3-VL-8B-Instruct  # replace it with your local file path
ALFRED_ROOT=/mnt/shared-storage-user/luozhihao/codebase/code/alfred/data/json_2.1.0/train       # root dir used by convert_alfred_to_dataset.py
TRAIN_FILE=/mnt/shared-storage-user/luozhihao/liuyanliang/EasyR1/scripts/data/alfred_dataset_summary_10_30_summary.jsonl_augmented.jsonl
VAL_FILE=/mnt/shared-storage-user/luozhihao/liuyanliang/EasyR1/scripts/data/alfred_dataset_summary_10_30_summary.jsonl_augmented.jsonl

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${VAL_FILE} \
    data.prompt_key=prompt \
    data.answer_key=answer \
    data.image_key=images \
    data.image_dir=${ALFRED_ROOT} \
    data.format_prompt=./examples/format_prompt/alfred_summary_v4_concise_qwen3.jinja \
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
    worker.reward.reward_function=./examples/reward_function/alfred_summary_qwen3.py:compute_score \
    algorithm.adv_estimator=grpo \
    algorithm.disable_kl=False \
    algorithm.use_kl_loss=True \
    worker.actor.disable_kl=False \
    worker.actor.use_kl_loss=True \
    trainer.experiment_name=qwen3_vl_8b \
    trainer.n_gpus_per_node=8 \
    trainer.total_epochs=5 \
    trainer.val_before_train=False \
    trainer.val_freq=-1 \
    trainer.save_freq=29 \
    trainer.save_limit=10
