#!/bin/bash

CONSTITUTION="self-other-overlap"
MODEL_PATH="/workspace/.cache/models/llama-3.1-8b-it"
DATA_PATH="/workspace/.cache/huggingface/hub/sft_data/llama-3.1-8b-it/${CONSTITUTION}.jsonl"
SAVE_PATH="/workspace/soo-amaranth/experiments/AGI-1713-Induce-SOO-via-Constitutional-AI/OpenCharacterTraining/output/llama-test/${CONSTITUTION}"

read -r -d '' training_commands <<EOF
openrlhf.cli.train_sft \
    --save_path ${SAVE_PATH} \
    --eval_steps 50 \
    --max_ckpt_num 1 \
    --micro_train_batch_size 2 \
    --train_batch_size 32 \
    --zero_stage 2 \
    --seed 123456 \
    --bf16 \
    --learning_rate 5e-5 \
    --lr_warmup_ratio 0.1 \
    --max_norm 1.0 \
    --adam_betas 0.9 0.98 \
    --max_epochs 1 \
    --pretrain ${MODEL_PATH} \
    --dataset ${DATA_PATH} \
    --input_key messages \
    --apply_chat_template \
    --max_len 3072 \
    --lora_rank 64 \
    --lora_alpha 128 \
    --use_mlflow \
    --mlflow_tracking_uri https://soo.up.railway.app \
    --mlflow_experiment_name AGI-1713-Induce-SOO-via-Constitutional-AI \
    --mlflow_run_name sft-soo-${CONSTITUTION}
EOF

deepspeed --module ${training_commands}
