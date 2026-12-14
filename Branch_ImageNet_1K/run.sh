#!/bin/bash

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

IPCS="10 50" # Images per class (Table 1: 10 and 50)
RUNS=3 # Student training runs per IPC
TRAIN_DIR=".../ImageNet-1K/train" # Path to ImageNet-1K training data
VAL_PATH=".../ImageNet-1K/val" # Path to ImageNet-1K validation data
SYN_PATH=".../syn_data" # Path to save synthesized data
RELABEL_PATH=".../relabel" # Path to save soft labels
SAVE_PATH=".../save" # Path to save trained models and training logs
STATISTIC_PATH="./statistic" # Path to dataset statistics (relative to recover/)
GPUS="0,1,2,3" # GPUs: recovery uses all of them, student runs are spread over them

set -e
BRANCH_DIR="$(pwd)"
IFS=',' read -ra GPU_LIST <<< "$GPUS"
mkdir -p "$SAVE_PATH"

for IPC in $IPCS; do

    # ---------------------------------------------------------
    # Paper settings per IPC (relabel and student batch size 100)
    # ---------------------------------------------------------

    EXP_NAME="E2D_ImageNet-1K_IPC${IPC}" # Experiment name
    INIT_PATH="$SYN_PATH/${EXP_NAME}_init" # Path to save the spectral initialization
    FKD_PATH="$RELABEL_PATH/FKD_${EXP_NAME}" # Path to save the soft labels of this IPC
    if [ "$IPC" -eq 10 ]; then
        BETA=2 # Confidence exponent of spectral initialization
        TEACHER="--new-multi-teacher" # ResNet-18 + MobileNet-V2 + ShuffleNet-V2 (0.5x) + DenseNet-121
    else
        BETA=1
        TEACHER="--candidate-number 1" # ResNet-18
    fi

    # ---------------------------------------------------------
    # 0. Spectral initialization
    # ---------------------------------------------------------

    cd "$BRANCH_DIR/init"

    time python spectral_init.py \
        --train-data-path "$TRAIN_DIR" \
        --syn-data-path "$INIT_PATH" \
        --ipc-number $IPC \
        --conf-beta $BETA \
        --teacher-temp 20 \
        --arch-name resnet18 \
        --batch-size 256 \
        --workers 8 \
        --gpu-id ${GPU_LIST[0]}

    # ---------------------------------------------------------
    # 1. Recovery
    # ---------------------------------------------------------

    cd "$BRANCH_DIR/recover"

    time python recover.py \
        --exp-name "$EXP_NAME" \
        --batch-size 80 \
        --lr 0.05 \
        --category-aware "global" \
        --ipc-number $IPC \
        --training-momentum 0.8 \
        --iteration 100 \
        --drop-rate 0.0 \
        --train-data-path "$TRAIN_DIR" \
        --r-loss 0.1 \
        --AMP 1 \
        --store-best-images \
        --gpu-id "$GPUS" \
        --K 70 \
        --loss-threshold 0.5 \
        --syn-data-path "$SYN_PATH" \
        --initial-img-dir "$INIT_PATH" \
        --statistic-path "$STATISTIC_PATH"

    # ---------------------------------------------------------
    # 2. Relabel
    # ---------------------------------------------------------

    cd "$BRANCH_DIR/relabel"

    time CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} python generate_soft_label_with_db.py \
        -b 100 -j 8 --epochs 300 \
        --fkd-seed 42 \
        --input-size 224 \
        --min-scale-crops 0.5 --max-scale-crops 1 \
        --use-fp16 \
        $TEACHER \
        --fkd-path "$FKD_PATH" \
        --mode fkd_save \
        --mix-type cutmix \
        --data "$SYN_PATH/$EXP_NAME"

    # ---------------------------------------------------------
    # 3. Training (one log per run in SAVE_PATH)
    # ---------------------------------------------------------

    cd "$BRANCH_DIR/train"
    wandb offline

    for RUN in $(seq 1 $RUNS); do
        GPU=${GPU_LIST[$(( (RUN - 1) % ${#GPU_LIST[@]} ))]}
        { time python train_FKD_parallel.py \
            --wandb-project "final_rn18_fkd_${EXP_NAME}" \
            --batch-size 100 \
            --model resnet18 \
            --ls-type cos2 \
            --loss-type mse_gt \
            --ce-weight 0.025 \
            -j 4 \
            --gradient-accumulation-steps 1 \
            --st 2 \
            --ema-dr 0.99 \
            -T 20 \
            --gpu-id $GPU \
            --mix-type cutmix \
            --output-dir "$SAVE_PATH/rn18_fkd_${EXP_NAME}_run${RUN}/" \
            --train-dir "$SYN_PATH/$EXP_NAME" \
            --val-dir "$VAL_PATH" \
            --fkd-path "$FKD_PATH" ; } > "$SAVE_PATH/rn18_fkd_${EXP_NAME}_run${RUN}.log" 2>&1 &
        if [ $(( RUN % ${#GPU_LIST[@]} )) -eq 0 ]; then wait; fi
    done
    wait
done

# ---------------------------------------------------------
# Top-1 accuracy at the last epoch (mean and std over runs)
# ---------------------------------------------------------

for IPC in $IPCS; do
    grep -H -oP 'TEST Iter 299: loss = [\d.]+,\s*Top-1 err = \K[\d.]+' "$SAVE_PATH"/rn18_fkd_E2D_ImageNet-1K_IPC${IPC}_run*.log \
        | awk -F: -v ipc=$IPC '{run = $1; sub(/.*_run/, "", run); sub(/\.log$/, "", run); a = 100 - $NF; s += a; q += a * a; printf "IPC %s run %s: %.2f\n", ipc, run, a}
            END {if (NR > 1) printf "IPC %s: %.2f +- %.2f over %d runs\n", ipc, s / NR, sqrt((q - s * s / NR) / (NR - 1)), NR}'
done
