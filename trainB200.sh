#!/bin/bash
set -x -e

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ConfigBasePath="/workspace1/lou/DataConfigV2"

export NCCL_P2P_DISABLE=0
# unset NCCL_SHM_DISABLE
export NCCL_SHM_DISABLE=0
export NCCL_IB_DISABLE=1

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,ENV

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GR00T_BACKBONE_MODEL_NAME=/models/gr00t_n17/nvidia/Cosmos-Reason2-2B

uv run --no-sync torchrun \
  --master_port=29500 \
  --nproc_per_node=8 \
  /Isaac-GR00T/examples/MixData/launch_finetune.py \
  --gradient-accumulation-steps 4 \
  --base-model-path /models/gr00t_n17/nvidia/GR00T-N1.7-3B \
  --dataset-path /workspace1/data/ur_mixed_sorting_20260130_v21 \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path /Isaac-GR00T/examples/UR/UR_config.py \
  --num-gpus 8 \
  --output-dir /workspace1/Isaac-GR00T17/outputs/BAIHUV2 \
  --save-total-limit 5 \
  --save-steps 5000 \
  --max-steps 120000 \
  --global-batch-size 384 \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  --dataloader-num-workers 8 \
  --dataset-config "/workspace1/lou/DataConfigV2/datasets.yaml"