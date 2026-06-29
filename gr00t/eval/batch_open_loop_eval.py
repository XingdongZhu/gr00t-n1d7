#!/usr/bin/env python
"""Batch runner for open-loop eval across checkpoints, embodiments, and datasets."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

# ==================== User configuration ====================

GPU_ID = "2"
CONFIG_BASE_PATH = Path("/workspace2/datasets/lerobotv21")
DATASET_ROOT = Path("/workspace2/datasets/lerobotv21")
CHECKPOINT_ROOT = Path("/models/lj/20260521_V20_GR00T17_05Ep")

# Set to False to execute commands. Set to True to only print planned commands.
DRY_RUN = False

# Trajectory and eval options.
TRAJ_IDS = list(range(10, 15))
STEPS = 5500
ACTION_HORIZON = 30
AUTO_HAND_GRIPPER_DIMS = True
NORMALIZED_MSE = True

# Dataset eval configurations.
# embodiment_tag must be an official EmbodimentTag name/value.
# Use NEW_EMBODIMENT for custom embodiments that are not official tags.
# dataset_ids=None means: evaluate every direct subdirectory under DATASET_ROOT / folder.
# Replace None with a list if you want to evaluate specific datasets only.
EVAL_DATASETS = [
    {
        "embodiment_tag": "lejukuafu",
        "folder": "lejukuafu",
        "dataset_ids": [
            "153b189875f44ab3b1b29e92434ecff1",
            "708929f4d2434b7b8929c96c22734646",
            "f42f3052e28b4e1b85a2a15bdb963e4f",
        ],
    },
    {
        "embodiment_tag": "xinghaitu_r1",
        "folder": "xinghaitu_r1",
        "dataset_ids": [
            "0fbba492d8134b3aa60545776e1119e6",
            "3e99730ca68d4ce39c94dceab1b8d20a",
            "b21078a05c874e83b5a1549f4443d0dd",
        ],
    },
]

# ==================== Batch runner ====================

CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)$")
LE_ROBOT_REQUIRED_DATASET_META_PATHS = [
    Path("meta/info.json"),
    Path("meta/episodes.jsonl"),
    Path("meta/tasks.jsonl"),
]
LE_ROBOT_MODALITY_PATH = Path("modality.json")
LE_ROBOT_STATS_PATH = Path("meta/stats.json")
LE_ROBOT_RELATIVE_STATS_PATH = Path("meta/relative_stats.json")

def get_config_base() -> Path:
    """Return the config base used by open_loop_eval.py and stats.py."""
    return Path(os.environ.get("ConfigBasePath", str(CONFIG_BASE_PATH)))

def get_config_dataset_meta_dir(dataset_path: Path) -> Path:
    """Return the metadata directory where generated stats files are stored."""
    return get_config_base() / dataset_path.parent.name / dataset_path.name / "meta"

def ensure_relative_stats_file(dataset_path: Path) -> Path:
    """Create an empty relative_stats.json so generate_rel_stats can populate it."""
    relative_stats_path = get_config_dataset_meta_dir(dataset_path) / LE_ROBOT_RELATIVE_STATS_PATH.name
    if not relative_stats_path.exists():
        relative_stats_path.parent.mkdir(parents=True, exist_ok=True)
        relative_stats_path.write_text("{}\n")
    return relative_stats_path

def register_batch_modality_configs() -> None:
    """Register custom robot modality configs needed for relative stats generation."""
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import (
        ActionConfig,
        ActionFormat,
        ActionRepresentation,
        ActionType,
        ModalityConfig,
    )

    def make_non_eef_config(video_keys: list[str], state_action_keys: list[str]) -> dict:
        return {
            "video": ModalityConfig(delta_indices=[0], modality_keys=list(video_keys)),
            "state": ModalityConfig(delta_indices=[0], modality_keys=list(state_action_keys)),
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

def validate_eval_required_files(dataset_path: Path) -> None:
    """Validate JSON files that open_loop_eval.py loads before running eval."""
    missing_paths = [
        dataset_path / relative_path
        for relative_path in LE_ROBOT_REQUIRED_DATASET_META_PATHS
        if not (dataset_path / relative_path).is_file()
    ]

    config_base = get_config_base()
    config_folder = config_base / dataset_path.parent.name
    generated_meta_dir = get_config_dataset_meta_dir(dataset_path)
    for path in [
        config_folder / LE_ROBOT_MODALITY_PATH,
        generated_meta_dir / LE_ROBOT_STATS_PATH.name,
        generated_meta_dir / LE_ROBOT_RELATIVE_STATS_PATH.name,
    ]:
        if not path.is_file():
            missing_paths.append(path)

    if missing_paths:
        missing_text = "\n".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            f"Dataset is missing files required by open_loop_eval.py:\n{missing_text}"
        )

def checkpoint_sort_key(path: Path) -> tuple[int, int | str]:
    """Sort checkpoint dirs by numeric checkpoint suffix when possible."""
    match = CHECKPOINT_PATTERN.fullmatch(path.name)
    if match:
        return (0, int(match.group(1)))
    return (1, path.name)

def discover_checkpoints(checkpoint_root: Path) -> list[Path]:
    """Discover all checkpoint-* directories under checkpoint_root."""
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(f"Checkpoint root does not exist: {checkpoint_root}")

    checkpoints = [
        path for path in checkpoint_root.iterdir() if path.is_dir() and CHECKPOINT_PATTERN.fullmatch(path.name)
    ]
    checkpoints.sort(key=checkpoint_sort_key)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint-* directories found under: {checkpoint_root}")
    return checkpoints

def resolve_dataset_paths(dataset_root: Path, folder: str, dataset_ids: list[str] | None) -> list[Path]:
    """Resolve dataset paths for one embodiment mapping."""
    folder_path = dataset_root / folder
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {folder_path}")

    if dataset_ids is None:
        dataset_paths = [
            path
            for path in folder_path.iterdir()
            if path.is_dir()
            and not path.name.startswith(".")
            and (path / LE_ROBOT_REQUIRED_DATASET_META_PATHS[0]).is_file()
        ]
    else:
        dataset_paths = [folder_path / dataset_id for dataset_id in dataset_ids]

    dataset_paths.sort(key=lambda path: path.name)
    missing_paths = [path for path in dataset_paths if not path.is_dir()]
    if missing_paths:
        missing_text = "\n".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Dataset paths do not exist:\n{missing_text}")
    invalid_paths = [
        path
        for path in dataset_paths
        if not (path / LE_ROBOT_REQUIRED_DATASET_META_PATHS[0]).is_file()
    ]
    if invalid_paths:
        invalid_text = "\n".join(str(path) for path in invalid_paths)
        raise FileNotFoundError(
            f"Dataset paths are missing {LE_ROBOT_REQUIRED_DATASET_META_PATHS[0]}:\n"
            f"{invalid_text}"
        )
    if not dataset_paths:
        raise FileNotFoundError(f"No dataset directories found under: {folder_path}")
    return dataset_paths

def build_eval_command(dataset_path: Path, embodiment_tag: str, checkpoint_path: Path) -> list[str]:
    """Build the open_loop_eval.py command."""
    command = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "gr00t/eval/open_loop_eval.py",
        "--dataset-path",
        str(dataset_path),
        "--embodiment-tag",
        embodiment_tag,
        "--model-path",
        str(checkpoint_path),
        "--traj-ids",
        *[str(traj_id) for traj_id in TRAJ_IDS],
        "--steps",
        str(STEPS),
        "--action-horizon",
        str(ACTION_HORIZON),
    ]
    if AUTO_HAND_GRIPPER_DIMS:
        command.append("--auto-hand-gripper-dims")
    if NORMALIZED_MSE:
        command.append("--normalized-mse")
    return command

def build_stats_command(dataset_path: Path, embodiment_tag: str) -> list[str]:
    """Build the dataset statistics and relative statistics generation command."""
    script = "\n".join(
        [
            "from pathlib import Path",
            "from gr00t.eval.batch_open_loop_eval import (",
            "    ensure_relative_stats_file,",
            "    register_batch_modality_configs,",
            ")",
            "from gr00t.data.embodiment_tags import EmbodimentTag",
            "from gr00t.data.stats import generate_rel_stats, generate_stats",
            f"dataset_path = Path({str(dataset_path)!r})",
            f"embodiment_tag = EmbodimentTag.resolve({embodiment_tag!r})",
            "register_batch_modality_configs()",
            "generate_stats(dataset_path)",
            "ensure_relative_stats_file(dataset_path)",
            "generate_rel_stats(dataset_path, embodiment_tag)",
        ]
    )
    return [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-c",
        script,
    ]

def shell_preview(command: list[str], env: dict[str, str]) -> str:
    """Render a readable shell command preview."""
    env_prefix = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} ConfigBasePath={env['ConfigBasePath']}"
    return f"{env_prefix} {' '.join(command)}"

def main() -> None:
    checkpoints = discover_checkpoints(CHECKPOINT_ROOT)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU_ID
    env["ConfigBasePath"] = str(CONFIG_BASE_PATH)

    jobs: list[tuple[Path, str, Path]] = []
    all_stats_jobs: list[tuple[Path, str]] = []
    for config in EVAL_DATASETS:
        embodiment_tag = config["embodiment_tag"]
        dataset_paths = resolve_dataset_paths(
            DATASET_ROOT,
            folder=config["folder"],
            dataset_ids=config["dataset_ids"],
        )
        all_stats_jobs.extend((dataset_path, embodiment_tag) for dataset_path in dataset_paths)
        for checkpoint_path in checkpoints:
            for dataset_path in dataset_paths:
                jobs.append((dataset_path, embodiment_tag, checkpoint_path))

    unique_stats_jobs = list(dict.fromkeys(all_stats_jobs))
    print(f"Found {len(checkpoints)} checkpoints:")
    for checkpoint_path in checkpoints:
        print(f"  - {checkpoint_path}")
    print(f"Generating stats for {len(unique_stats_jobs)} dataset/tag pairs before eval.")
    print(f"Planned {len(jobs)} eval jobs.")

    for dataset_index, (dataset_path, embodiment_tag) in enumerate(unique_stats_jobs, start=1):
        command = build_stats_command(dataset_path, embodiment_tag)
        print(
            f"\n[stats {dataset_index}/{len(unique_stats_jobs)}] "
            f"{embodiment_tag} | {dataset_path}"
        )
        print(shell_preview(command, env))
        if DRY_RUN:
            continue
        subprocess.run(command, cwd=Path(__file__).resolve().parents[2], env=env, check=True)
        validate_eval_required_files(dataset_path)

    for job_index, (dataset_path, embodiment_tag, checkpoint_path) in enumerate(jobs, start=1):
        command = build_eval_command(dataset_path, embodiment_tag, checkpoint_path)
        print(f"\n[{job_index}/{len(jobs)}] {embodiment_tag} | {dataset_path.name} | {checkpoint_path.name}")
        print(shell_preview(command, env))
        if DRY_RUN:
            continue
        subprocess.run(command, cwd=Path(__file__).resolve().parents[2], env=env, check=True)

if __name__ == "__main__":
    main()
