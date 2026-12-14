#!/bin/bash

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

IPCS="10 20" # Images per class (Table 2: 10 and 20); IPC n trains on the first n synthesized images of each class
RUNS="1 2 3" # Student training runs per IPC
EXP_NAME="E2D_ImageNet-21K_IPC20" # Experiment name (folder of the synthesized images)
ARCH_PATH="$(pwd)/model/imagenet-21k_resnet18.pth" # Path to the ImageNet-21K teacher (run this script from Branch_ImageNet_21K)
VAL_DIR=".../imagenet21k_resized/imagenet21k_val" # Path to ImageNet-21K validation data
SYN_PATH=".../syn_data" # Path of the synthesized data
SAVE_PATH=".../save" # Path to save outputs and training logs
GPU=0 # GPU used for training

mkdir -p "$SAVE_PATH"

# ------------------------------------------------------------------
# 2. Validation (soft labels from the teacher on the fly, one log per run in SAVE_PATH)
# ------------------------------------------------------------------

cd validate

for IPC in $IPCS; do
    for RUN in $RUNS; do
        { time CUDA_VISIBLE_DEVICES=$GPU python train_KD.py \
            --batch-size 100 \
            --gradient-accumulation-steps 1 \
            --model resnet18 \
            --teacher-model resnet18 \
            -j 2 \
            -T 20 \
            --st 2 \
            --ls-type cos2 \
            --IPC $IPC \
            --adamw-lr 0.002 \
            --epochs 300 \
            --mix-type cutmix \
            --output-dir "$SAVE_PATH/rn18_kd_E2D_ImageNet-21K_IPC${IPC}_run${RUN}" \
            --train-dir "$SYN_PATH/$EXP_NAME" \
            --arch-path "$ARCH_PATH" \
            --val-dir "$VAL_DIR" ; } > "$SAVE_PATH/rn18_kd_E2D_ImageNet-21K_IPC${IPC}_run${RUN}.log" 2>&1
    done
done

# ------------------------------------------------------------------
# Top-1 accuracy at the last epoch (mean and std over the runs in SAVE_PATH)
# ------------------------------------------------------------------

for IPC in $IPCS; do
    grep -H -oP 'TEST Iter 299: loss = [\d.]+,\s*Top-1 err = \K[\d.]+' "$SAVE_PATH"/rn18_kd_E2D_ImageNet-21K_IPC${IPC}_run*.log \
        | awk -F: -v ipc=$IPC '{run = $1; sub(/.*_run/, "", run); sub(/\.log$/, "", run); a = 100 - $NF; s += a; q += a * a; printf "IPC %s run %s: %.2f\n", ipc, run, a}
            END {if (NR > 1) printf "IPC %s: %.2f +- %.2f over %d runs\n", ipc, s / NR, sqrt((q - s * s / NR) / (NR - 1)), NR}'
done
