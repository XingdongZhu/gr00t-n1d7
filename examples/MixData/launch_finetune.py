# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Launch finetuning for N1.7 on "single node".
# Minimal invasive version:
# 1. keep original FinetuneConfig + tyro logic
# 2. add multi-robot modality registration
# 3. add optional --dataset-config yaml loading

import argparse
import json
import os
import sys
from pathlib import Path

import tyro
import yaml

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.experiment.experiment import run


# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


# ==================== 新增 1：多机器人类型注册 ====================
def register_multi_robot_modality_configs():
    """
    Register multi-robot modality configs in memory.

    This is equivalent to your old multi_robot_config.py registration,
    but written compactly to reduce repeated code.
    """
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

    def make_non_eef_config(video_keys, state_action_keys):
        return {
            "video": ModalityConfig(
                delta_indices=[0],
                modality_keys=list(video_keys),
            ),
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=list(state_action_keys),
            ),
            "action": ModalityConfig(
                delta_indices=list(range(30)),
                modality_keys=list(state_action_keys),
                action_configs=[
                    ActionConfig(
                        rep=ActionRepresentation.RELATIVE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.RELATIVE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                    ActionConfig(
                        rep=ActionRepresentation.ABSOLUTE,
                        type=ActionType.NON_EEF,
                        format=ActionFormat.DEFAULT,
                    ),
                ],
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.human.task_description"],
            ),
        }

    cam_high_wrist = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    arm_gripper = ["left_arm_qpos", "right_arm_qpos", "left_gripper", "right_gripper"]
    arm_hand = ["left_arm_qpos", "right_arm_qpos", "left_hand_qpos", "right_hand_qpos"]

    registry = {
        EmbodimentTag.QINLONGROS2: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.QINLONGROS1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.GENIE1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.GR2: make_non_eef_config(["cam_head_left", "cam_head_right"], arm_hand),
        EmbodimentTag.LEJUKUAFU: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.XINGHAITU_R1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.ZHIYUANA2: make_non_eef_config(
            ["cam_head", "cam_chest_left", "cam_chest_right"],
            arm_hand,
        ),
        EmbodimentTag.ARX_LOONG: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.ASTRIBOTS1: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.COBOTMAGIC: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.FR3: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.TIANJI: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.DUALUR5E: make_non_eef_config(cam_high_wrist, arm_gripper),
        EmbodimentTag.DWHEEL: make_non_eef_config(cam_high_wrist, arm_gripper),
    }

    for tag, modality_config in registry.items():
        MODALITY_CONFIGS[tag.value] = modality_config

    print(f"✓ Registered {len(registry)} multi-robot modality configs in memory")


# ==================== 新增 2：只提前解析 --dataset-config ====================
def extract_dataset_config_arg():
    """
    Extract --dataset-config before tyro parses FinetuneConfig.

    This avoids modifying FinetuneConfig and avoids tyro unknown-argument errors.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset-config", type=str, default=None)

    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    return args.dataset_config


def load_dataset_config(dataset_config_path: str):
    path = Path(dataset_config_path)

    if not path.exists():
        candidate = Path(__file__).parent / dataset_config_path
        if candidate.exists():
            path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Cannot find dataset config file: {dataset_config_path}")

    print(f"Loading dataset config from: {path}")

    with open(path, "r", encoding="utf-8") as f:
        dataset_cfg = yaml.safe_load(f)

    if not isinstance(dataset_cfg, dict) or "datasets" not in dataset_cfg:
        raise ValueError(
            f"Invalid dataset config: {path}. Expected YAML format with top-level key: datasets"
        )

    if not isinstance(dataset_cfg["datasets"], list) or len(dataset_cfg["datasets"]) == 0:
        raise ValueError(f"Invalid dataset config: {path}. `datasets` must be a non-empty list.")

    return dataset_cfg["datasets"]


if __name__ == "__main__":
    # 新增：提前取出 --dataset-config，避免 tyro 报 unknown argument
    dataset_config_path = extract_dataset_config_arg()

    # Set LOGURU_LEVEL environment variable if not already set, default: INFO
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"

    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)

    from gr00t.data.embodiment_tags import EmbodimentTag

    # 新增：如果使用多机器人 YAML，则注册多机器人类型
    if dataset_config_path is not None:
        register_multi_robot_modality_configs()

    # ==================== 修改点：dataset 来源二选一 ====================
    if dataset_config_path is not None:
        # 多机器人 / 多数据集模式：从 YAML 读取 datasets
        datasets = load_dataset_config(dataset_config_path)
    else:
        # 原始单数据集模式：完全保留原逻辑
        if not ft_config.dataset_path or not ft_config.embodiment_tag:
            raise ValueError(
                "Single-dataset mode requires --dataset-path and --embodiment-tag "
                "when --dataset-config is not provided."
            )
        # all rank workers should register for the modality config
        if ft_config.modality_config_path is not None:
            load_modality_config(ft_config.modality_config_path)
        ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
        embodiment_tag = ft_config.embodiment_tag.value

        datasets = [
            {
                "dataset_paths": [ft_config.dataset_path],
                "mix_ratio": 1.0,
                "embodiment_tag": embodiment_tag,
            }
        ]

    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": datasets,
            }
        }
    )
    config.load_config_path = None

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params

    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.model_name = os.getenv("GR00T_BACKBONE_MODEL_NAME", "nvidia/Cosmos-Reason2-2B")
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    # 新增：多机器人时建议设置，避免 embodiment 数量不够
    if dataset_config_path is not None and hasattr(config.model, "max_num_embodiments"):
        config.model.max_num_embodiments = max(
            getattr(config.model, "max_num_embodiments", 0) or 0,
            64,
        )

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    config.training.output_dir = ft_config.output_dir
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project

    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch

    config.training.save_only_model = ft_config.save_only_model
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    run(config)