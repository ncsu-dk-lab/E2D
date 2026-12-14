#!/bin/bash

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

IPC_START=0 # First IPC slot to synthesize
IPC_END=20 # Synthesize slots IPC_START to IPC_END - 1 (Table 2: IPC 10 trains on slots 0-9, IPC 20 on slots 0-19)
EXP_NAME="E2D_ImageNet-21K_IPC20" # Experiment name (folder of the synthesized images)
ARCH_PATH="$(pwd)/model/imagenet-21k_resnet18.pth" # Path to the ImageNet-21K teacher (run this script from Branch_ImageNet_21K)
TRAIN_DIR=".../imagenet21k_resized/imagenet21k_train" # Path to ImageNet-21K training data for initialization
SYN_PATH=".../syn_data" # Path to save synthesized data
GPU=0 # GPU used for synthesis

# ------------------------------------------------------------------
# 1. Recovery
# ------------------------------------------------------------------

time python recover.py \
    --arch-name "resnet18" \
    --arch-path "$ARCH_PATH" \
    --exp-name "$EXP_NAME" \
    --syn-data-path "$SYN_PATH" \
    --batch-size 80 \
    --lr 0.005 \
    --r-bn 0.01 \
    --iteration 400 \
    --K 280 \
    --loss-threshold 0.3 \
    --store-best-images \
    --initial-img-dir "$TRAIN_DIR" \
    --ipc-start $IPC_START \
    --ipc-end $IPC_END \
    --G $GPU
