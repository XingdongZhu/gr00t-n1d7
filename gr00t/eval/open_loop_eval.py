
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
from typing import Any
import warnings
import zipfile
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy import BasePolicy
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import PolicyClient
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import tyro

warnings.simplefilter("ignore", category=FutureWarning)

HAND_LIKE_KEY_SUBSTRINGS = ("gripper", "hand")
RESULT_XLSX_PATH = Path("/Isaac-GR00T//gr00t/eval_results/result.xlsx")
RESULT_MODEL_COLUMN = "模型"
RESULT_EMBODIMENT_COLUMN = "Embodiment Tag"
RESULT_DATASET_COLUMN = "数据集编号"
RESULT_COLUMN_BY_METRIC_KEY = {
    "standard_without_excluded": "关节 MSE（gripper正常）",
    "standard_full": "ALL MSE（gripper正常）",
    "dataset_mean_state_without_excluded": "关节 MSE（gripper平均值）",
    "dataset_mean_state_full": "ALL MSE（gripper平均值）",
}
RESULT_COLUMNS = [
    RESULT_MODEL_COLUMN,
    RESULT_EMBODIMENT_COLUMN,
    RESULT_DATASET_COLUMN,
    *RESULT_COLUMN_BY_METRIC_KEY.values(),
]

"""
Example commands:

NOTE: provide --model_path to load up the model checkpoint in this script,
        else it will use the default host and port via RobotInferenceClient

"""

def plot_trajectory_results(
    state_joints_across_time: np.ndarray,
    gt_action_across_time: np.ndarray,
    pred_action_series: dict[str, np.ndarray],
    traj_id: int,
    state_keys: list[str],
    action_keys: list[str],
    action_horizon: int,
    save_plot_path: str,
) -> None:
    """
    Plot and save trajectory results comparing ground truth and predicted actions.

    Args:
        state_joints_across_time: Array of state joints over time
        gt_action_across_time: Ground truth actions over time
        pred_action_series: Named predicted action series over time
        traj_id: Trajectory ID
        state_keys: List of state modality keys
        action_keys: List of action modality keys
        action_horizon: Action horizon used for inference
        save_plot_path: Path to save the plot
    """
    actual_steps = len(gt_action_across_time)
    action_dim = gt_action_across_time.shape[1]
    if not pred_action_series:
        logging.warning("No predicted action series to plot")
        return

    for label, pred_action_across_time in pred_action_series.items():
        if pred_action_across_time.shape != gt_action_across_time.shape:
            raise ValueError(
                f"Prediction series '{label}' shape {pred_action_across_time.shape} does not match "
                f"ground truth shape {gt_action_across_time.shape}."
            )

    indices_to_plot = list(range(action_dim))

    num_plots = len(indices_to_plot)
    if num_plots == 0:
        logging.warning("No valid indices to plot")
        return

    # Always plot and save
    fig, axes = plt.subplots(nrows=num_plots, ncols=1, figsize=(8, 4 * num_plots))

    # Handle case where there's only one subplot
    if num_plots == 1:
        axes = [axes]

    # Add a global title showing the modality keys
    fig.suptitle(
        f"Trajectory {traj_id} - State: {', '.join(state_keys)} | Action: {', '.join(action_keys)}",
        fontsize=16,
        color="blue",
    )
    pred_line_styles = ["-", "--", "-.", ":"]
    pred_line_overrides = {
        "pred action (mean-state input)": {"color": "#C0C0C0", "linestyle": "-"},
    }

    for plot_idx, action_idx in enumerate(indices_to_plot):
        ax = axes[plot_idx]

        # The dimensions of state_joints and action are the same
        # only when the robot uses actions directly as joint commands.
        # Therefore, do not plot them if this is not the case.
        if state_joints_across_time.shape == gt_action_across_time.shape:
            ax.plot(state_joints_across_time[:, action_idx], label="state joints")
        ax.plot(gt_action_across_time[:, action_idx], label="gt action")
        for pred_idx, (label, pred_action_across_time) in enumerate(pred_action_series.items()):
            plot_kwargs = {
                "label": label,
                "linestyle": pred_line_styles[pred_idx % len(pred_line_styles)],
            }
            plot_kwargs.update(pred_line_overrides.get(label, {}))
            ax.plot(
                pred_action_across_time[:, action_idx],
                **plot_kwargs,
            )

        # put a dot every ACTION_HORIZON
        for j in range(0, actual_steps, action_horizon):
            if j == 0:
                ax.plot(
                    j,
                    gt_action_across_time[j, action_idx],
                    "ro",
                    label="inference point",
                )
            else:
                ax.plot(j, gt_action_across_time[j, action_idx], "ro")

        ax.set_title(f"Action {action_idx}")
        ax.legend()

    plt.tight_layout()

    # Create filename with trajectory ID
    Path(save_plot_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_plot_path)

    plt.close()  # Close the figure to free memory

def parse_observation_gr00t(
    obs: dict[str, Any], modality_configs: dict[str, Any]
) -> dict[str, Any]:
    new_obs = {}
    for modality in ["video", "state", "language"]:
        new_obs[modality] = {}
        for key in modality_configs[modality].modality_keys:
            if modality == "language":
                parsed_key = key
            else:
                parsed_key = f"{modality}.{key}"
            arr = obs[parsed_key]
            # Add batch dimension
            if isinstance(arr, str):
                new_obs[modality][key] = [[arr]]
            else:
                new_obs[modality][key] = arr[None, :]
    return new_obs

def parse_action_gr00t(action: dict[str, Any]) -> dict[str, Any]:
    # Unbatch and add prefix
    return {f"action.{key}": action[key][0] for key in action}

def build_parsed_observation(
    states: dict[str, np.ndarray],
    images: dict[str, Any],
    text: str,
    modality_configs: dict[str, Any],
) -> dict[str, Any]:
    """Build a parsed observation dict from raw state/image/text components."""
    obs = {}
    for key, value in states.items():
        obs[f"state.{key}"] = value
    for key, value in images.items():
        obs[f"video.{key}"] = np.array(value)
    for language_key in modality_configs["language"].modality_keys:
        obs[language_key] = text
    return parse_observation_gr00t(obs, modality_configs)

def predict_flat_action_sequence(
    policy: BasePolicy,
    parsed_obs: dict[str, Any],
    action_keys: list[str],
    action_horizon: int,
) -> list[np.ndarray]:
    """Run policy inference and flatten action chunks into a list of vectors."""
    _action_chunk, _ = policy.get_action(parsed_obs)
    action_chunk = parse_action_gr00t(_action_chunk)
    pred_action_sequence = []
    for step_idx in range(action_horizon):
        concat_pred_action = np.concatenate(
            [
                np.atleast_1d(np.atleast_1d(action_chunk[f"action.{key}"])[step_idx])
                for key in action_keys
            ],
            axis=0,
        )
        pred_action_sequence.append(concat_pred_action)
    return pred_action_sequence

def resolve_metric_dims(metric_dims: str | None, action_dim: int) -> list[int]:
    """Resolve metric dimension spec into concrete action indices."""
    if metric_dims is None:
        return list(range(action_dim))

    indices: list[int] = []
    for raw_token in metric_dims.split(","):
        token = raw_token.strip()
        if not token:
            continue

        try:
            if ":" in token:
                parts = token.split(":")
                if len(parts) > 3:
                    raise ValueError("too many ':' separators in slice")
                start = int(parts[0]) if parts[0] else None
                stop = int(parts[1]) if len(parts) > 1 and parts[1] else None
                step = int(parts[2]) if len(parts) > 2 and parts[2] else None
                if step == 0:
                    raise ValueError("slice step cannot be 0")
                indices.extend(range(*slice(start, stop, step).indices(action_dim)))
                continue

            index = int(token)
            if index < 0:
                index += action_dim
            if not 0 <= index < action_dim:
                raise ValueError(f"index {index} is out of range for action_dim={action_dim}")
            indices.append(index)
        except ValueError as exc:
            raise ValueError(
                "Invalid metric_dims token "
                f"'{token}'. Use comma-separated indices or Python-style slices, "
                "for example '0:7,10,12:16'."
            ) from exc

    deduped_indices = list(dict.fromkeys(indices))
    if not deduped_indices:
        raise ValueError("metric_dims did not select any action dimensions.")

    return deduped_indices

def invert_selected_dims(selected_dims: list[int], total_dim: int, dims_name: str) -> list[int]:
    """Return the complement of selected dims."""
    selected_set = set(selected_dims)
    remaining_dims = [idx for idx in range(total_dim) if idx not in selected_set]
    if not remaining_dims:
        raise ValueError(
            f"{dims_name} selected all {total_dim} dims, so the complementary MSE is undefined."
        )
    return remaining_dims

def build_group_slices_from_stats(
    modality_stats: dict[str, dict[str, list[float]]], keys: list[str]
) -> dict[str, slice]:
    """Build flat-dimension slices for grouped state/action keys."""
    group_slices = {}
    start_idx = 0
    for key in keys:
        if key not in modality_stats:
            raise KeyError(f"Statistics for key '{key}' not found.")
        mean_values = np.atleast_1d(np.asarray(modality_stats[key]["mean"], dtype=np.float32))
        stop_idx = start_idx + mean_values.shape[0]
        group_slices[key] = slice(start_idx, stop_idx)
        start_idx = stop_idx
    return group_slices

def build_flat_mean_vector_from_stats(
    modality_stats: dict[str, dict[str, list[float]]], keys: list[str]
) -> np.ndarray:
    """Concatenate per-key dataset means into a flat vector."""
    mean_chunks = []
    for key in keys:
        if key not in modality_stats:
            raise KeyError(f"Statistics for key '{key}' not found.")
        mean_chunks.append(np.atleast_1d(np.asarray(modality_stats[key]["mean"], dtype=np.float32)))
    return np.concatenate(mean_chunks, axis=0)

def apply_flat_mean_to_grouped_values(
    grouped_values: dict[str, np.ndarray],
    group_slices: dict[str, slice],
    flat_mean_vector: np.ndarray,
    mean_dims: list[int],
) -> dict[str, np.ndarray]:
    """Replace selected flat dims in grouped values with the provided mean vector."""
    if not mean_dims:
        return grouped_values

    mean_dims_set = set(mean_dims)
    overridden_values = {}
    for key, values in grouped_values.items():
        arr = np.array(values, copy=True)
        key_slice = group_slices[key]
        global_dims = [idx for idx in range(key_slice.start, key_slice.stop) if idx in mean_dims_set]
        if global_dims:
            local_dims = [idx - key_slice.start for idx in global_dims]
            arr[..., local_dims] = flat_mean_vector[global_dims]
        overridden_values[key] = arr
    return overridden_values

def resolve_group_dims_from_key_substrings(
    keys: list[str],
    group_slices: dict[str, slice],
    substrings: tuple[str, ...],
) -> list[int]:
    """Resolve flat dims for keys containing any target substring."""
    dims = []
    for key in keys:
        if any(token in key.lower() for token in substrings):
            key_slice = group_slices[key]
            dims.extend(range(key_slice.start, key_slice.stop))
    return dims

def resolve_policy_action_norm_params(
    policy: BasePolicy, embodiment_tag: EmbodimentTag
) -> dict[str, dict[str, np.ndarray]] | None:
    """Resolve action normalization params from a local Gr00t policy processor."""
    processor = getattr(policy, "processor", None)
    state_action_processor = getattr(processor, "state_action_processor", None)
    norm_params = getattr(state_action_processor, "norm_params", None)
    if norm_params is None:
        logging.warning(
            "Normalized MSE requested, but policy has no local processor norm_params. "
            "Skipping normalized metrics."
        )
        return None

    embodiment_norm_params = norm_params.get(embodiment_tag.value)
    if embodiment_norm_params is None or "action" not in embodiment_norm_params:
        logging.warning(
            "Normalized MSE requested, but action norm_params are missing for embodiment '%s'. "
            "Skipping normalized metrics.",
            embodiment_tag.value,
        )
        return None

    return embodiment_norm_params["action"]

def build_action_scale_across_time(
    action_norm_params: dict[str, dict[str, np.ndarray]],
    action_keys: list[str],
    actual_steps: int,
    action_horizon: int,
    eps: float = 1e-8,
) -> np.ndarray:
    """Build per-step action scales from processor action normalization ranges."""
    scale_chunks = []
    for key in action_keys:
        if key not in action_norm_params:
            raise KeyError(f"Action norm params for key '{key}' not found.")

        min_values = np.asarray(action_norm_params[key]["min"], dtype=np.float32)
        max_values = np.asarray(action_norm_params[key]["max"], dtype=np.float32)
        key_scale = np.maximum(max_values - min_values, eps)

        if key_scale.ndim == 0:
            key_scale = key_scale.reshape(1)

        if key_scale.ndim == 1:
            key_scale_across_time = np.broadcast_to(
                key_scale[None, :], (actual_steps, key_scale.shape[0])
            )
        elif key_scale.ndim == 2:
            scale_horizon = key_scale.shape[0]
            if action_horizon > scale_horizon:
                logging.warning(
                    "Action horizon %d exceeds normalization horizon %d for key '%s'; "
                    "reusing scale rows modulo the normalization horizon.",
                    action_horizon,
                    scale_horizon,
                    key,
                )
            effective_horizon = min(action_horizon, scale_horizon)
            row_indices = np.arange(actual_steps) % effective_horizon
            key_scale_across_time = key_scale[row_indices]
        else:
            raise ValueError(
                f"Action norm scale for key '{key}' must be 1D or 2D, got shape {key_scale.shape}."
            )

        scale_chunks.append(key_scale_across_time)

    return np.concatenate(scale_chunks, axis=-1)

def compute_normalized_error_metrics(
    gt_action_across_time: np.ndarray,
    pred_action_across_time: np.ndarray,
    action_scale_across_time: np.ndarray,
) -> tuple[float, float]:
    """Compute MSE and MAE after scaling each action dimension by its own range."""
    if gt_action_across_time.shape != pred_action_across_time.shape:
        raise ValueError(
            f"gt_action shape {gt_action_across_time.shape} does not match "
            f"pred_action shape {pred_action_across_time.shape}."
        )
    if gt_action_across_time.shape != action_scale_across_time.shape:
        raise ValueError(
            f"action scale shape {action_scale_across_time.shape} does not match "
            f"action shape {gt_action_across_time.shape}."
        )

    normalized_error = (gt_action_across_time - pred_action_across_time) / action_scale_across_time
    mse = float(np.mean(normalized_error**2))
    mae = float(np.mean(np.abs(normalized_error)))
    return mse, mae

def compute_normalized_group_mse(
    gt_action_across_time: np.ndarray,
    pred_action_across_time: np.ndarray,
    action_scale_across_time: np.ndarray,
    action_group_slices: dict[str, slice],
) -> dict[str, float]:
    """Compute normalized MSE for each action group."""
    group_mse = {}
    for key, key_slice in action_group_slices.items():
        group_mse[key], _ = compute_normalized_error_metrics(
            gt_action_across_time[:, key_slice],
            pred_action_across_time[:, key_slice],
            action_scale_across_time[:, key_slice],
        )
    return group_mse

def resolve_eval_dimension_sets(
    dataset_mean_state_dims: str | None,
    exclude_action_dims: str | None,
    auto_hand_gripper_dims: bool,
    state_keys: list[str],
    action_keys: list[str],
    state_group_slices: dict[str, slice],
    action_group_slices: dict[str, slice],
    state_dim: int,
    action_dim: int,
) -> tuple[list[int], list[int]]:
    """Resolve state dims for mean replacement and action dims excluded from MSE."""
    if dataset_mean_state_dims is not None:
        mean_state_dim_indices = resolve_metric_dims(dataset_mean_state_dims, state_dim)
    elif auto_hand_gripper_dims:
        mean_state_dim_indices = resolve_group_dims_from_key_substrings(
            state_keys,
            state_group_slices,
            HAND_LIKE_KEY_SUBSTRINGS,
        )
        if not mean_state_dim_indices:
            logging.warning(
                "--auto-hand-gripper-dims is enabled, but no state keys contain %s.",
                HAND_LIKE_KEY_SUBSTRINGS,
            )
    else:
        mean_state_dim_indices = []

    if exclude_action_dims is not None:
        excluded_action_dim_indices = resolve_metric_dims(exclude_action_dims, action_dim)
    elif auto_hand_gripper_dims:
        excluded_action_dim_indices = resolve_group_dims_from_key_substrings(
            action_keys,
            action_group_slices,
            HAND_LIKE_KEY_SUBSTRINGS,
        )
        if not excluded_action_dim_indices:
            logging.warning(
                "--auto-hand-gripper-dims is enabled, but no action keys contain %s.",
                HAND_LIKE_KEY_SUBSTRINGS,
            )
    elif dataset_mean_state_dims is not None and state_dim == action_dim:
        excluded_action_dim_indices = resolve_metric_dims(dataset_mean_state_dims, action_dim)
    elif dataset_mean_state_dims is not None:
        logging.warning(
            "dataset_mean_state_dims is set but state_dim=%d differs from action_dim=%d; "
            "please pass --exclude-action-dims explicitly for the no-hand MSE.",
            state_dim,
            action_dim,
        )
        excluded_action_dim_indices = []
    else:
        excluded_action_dim_indices = []

    return mean_state_dim_indices, excluded_action_dim_indices

def compute_error_metrics(
    gt_action_across_time: np.ndarray, pred_action_across_time: np.ndarray
) -> tuple[float, float]:
    """Compute MSE and MAE between aligned action tensors."""
    mse = float(np.mean((gt_action_across_time - pred_action_across_time) ** 2))
    mae = float(np.mean(np.abs(gt_action_across_time - pred_action_across_time)))
    return mse, mae

def resolve_checkpoint_name(model_path: str | None) -> str:
    """Resolve a stable checkpoint name for eval result output paths."""
    if model_path is None:
        return "policy_client"

    normalized_model_path = model_path.rstrip("/\\")
    model_path_obj = Path(normalized_model_path)
    checkpoint_name = model_path_obj.name or "policy_client"
    if re.fullmatch(r"checkpoint-\d+", checkpoint_name):
        parent_name = model_path_obj.parent.name
        if parent_name:
            return str(Path(parent_name) / checkpoint_name)
        return checkpoint_name

    match = re.search(r"(checkpoint-\d+)", normalized_model_path)
    if match:
        return match.group(1)

    return checkpoint_name

def resolve_result_dataset_id(dataset_path: str) -> str:
    """Resolve the dataset identifier shown in result.xlsx."""
    return Path(dataset_path.rstrip("/\\")).name

def column_letter(column_index: int) -> str:
    """Convert a 1-based Excel column index into a column letter."""
    letters = ""
    while column_index:
        column_index, remainder = divmod(column_index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters

def parse_xlsx_cell_value(
    cell: ET.Element,
    shared_strings: list[str],
    namespace: dict[str, str],
) -> Any:
    """Parse a cell value from a basic xlsx worksheet."""
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        inline_string = cell.find("main:is", namespace)
        return "".join(inline_string.itertext()) if inline_string is not None else ""

    value = cell.find("main:v", namespace)
    if value is None or value.text is None:
        return ""

    if cell_type == "s":
        return shared_strings[int(value.text)]
    if cell_type == "str":
        return value.text

    try:
        return float(value.text)
    except ValueError:
        return value.text

def load_xlsx_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows from the first worksheet of an xlsx file generated by this script or Excel."""
    if not path.exists() or path.stat().st_size == 0:
        return []

    namespace = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    try:
        with zipfile.ZipFile(path) as workbook:
            shared_strings: list[str] = []
            if "xl/sharedStrings.xml" in workbook.namelist():
                shared_tree = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
                for string_item in shared_tree.findall("main:si", namespace):
                    shared_strings.append("".join(string_item.itertext()))

            if "xl/worksheets/sheet1.xml" not in workbook.namelist():
                logging.warning(
                    "Could not find sheet1.xml in %s; starting a new result workbook.", path
                )
                return []

            sheet_tree = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    except (zipfile.BadZipFile, ET.ParseError) as exc:
        logging.warning("Could not read existing result workbook %s: %s", path, exc)
        return []

    parsed_rows: list[list[Any]] = []
    for row in sheet_tree.findall(".//main:sheetData/main:row", namespace):
        values: list[Any] = []
        for cell in row.findall("main:c", namespace):
            cell_ref = cell.attrib.get("r", "")
            column_ref = re.sub(r"\d", "", cell_ref)
            if column_ref:
                column_index = 0
                for char in column_ref:
                    column_index = column_index * 26 + ord(char.upper()) - 64
                while len(values) < column_index - 1:
                    values.append("")
            values.append(parse_xlsx_cell_value(cell, shared_strings, namespace))
        parsed_rows.append(values)

    if not parsed_rows:
        return []

    headers = [str(header) for header in parsed_rows[0]]
    return [
        {headers[index]: value for index, value in enumerate(row) if index < len(headers)}
        for row in parsed_rows[1:]
    ]

def build_xlsx_sheet_xml(headers: list[str], rows: list[dict[str, Any]]) -> str:
    """Build a minimal xlsx worksheet using inline strings."""
    row_xml = []
    all_rows = [dict(zip(headers, headers)), *rows]
    for row_index, row in enumerate(all_rows, start=1):
        cell_xml = []
        for column_index, header in enumerate(headers, start=1):
            cell_ref = f"{column_letter(column_index)}{row_index}"
            value = row.get(header, "")
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
                cell_xml.append(f'<c r="{cell_ref}"><v>{float(value)}</v></c>')
            else:
                text = escape("" if value is None else str(value))
                cell_xml.append(f'<c r="{cell_ref}" t="inlineStr"><is><t>{text}</t></is></c>')
        row_xml.append(f'<row r="{row_index}">{"".join(cell_xml)}</row>')

    dimension = f"A1:{column_letter(len(headers))}{len(all_rows)}"
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<dimension ref="{dimension}"/>'
        '<sheetViews><sheetView workbookViewId="0"/></sheetViews>'
        '<sheetFormatPr defaultRowHeight="15"/>'
        f'<sheetData>{"".join(row_xml)}</sheetData>'
        "</worksheet>"
    )

def write_xlsx_rows(path: Path, headers: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a minimal xlsx workbook without external Excel dependencies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    sheet_xml = build_xlsx_sheet_xml(headers, rows)
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as workbook:
        workbook.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            "</Types>",
        )
        workbook.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
            'Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" '
            'Target="docProps/app.xml"/>'
            "</Relationships>",
        )
        workbook.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="results" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>",
        )
        workbook.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        workbook.writestr("xl/worksheets/sheet1.xml", sheet_xml)
        workbook.writestr(
            "docProps/core.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            "<dc:creator>open_loop_eval.py</dc:creator>"
            "</cp:coreProperties>",
        )
        workbook.writestr(
            "docProps/app.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            "<Application>open_loop_eval.py</Application>"
            "</Properties>",
        )
    tmp_path.replace(path)

def upsert_average_mse_result(
    model_name: str,
    embodiment_tag: str,
    dataset_id: str,
    metric_values: dict[str, float],
    result_path: Path = RESULT_XLSX_PATH,
) -> None:
    """Append or replace the average MSE result for the same dataset/embodiment/model."""
    new_row: dict[str, Any] = {
        RESULT_MODEL_COLUMN: model_name,
        RESULT_EMBODIMENT_COLUMN: embodiment_tag,
        RESULT_DATASET_COLUMN: dataset_id,
    }
    for metric_key, column_name in RESULT_COLUMN_BY_METRIC_KEY.items():
        new_row[column_name] = metric_values[metric_key]

    existing_rows = load_xlsx_rows(result_path)
    rows = [
        {column: row.get(column, "") for column in RESULT_COLUMNS}
        for row in existing_rows
        if not (
            row.get(RESULT_MODEL_COLUMN) == model_name
            and row.get(RESULT_EMBODIMENT_COLUMN) == embodiment_tag
            and row.get(RESULT_DATASET_COLUMN) == dataset_id
        )
    ]
    rows.append(new_row)
    write_xlsx_rows(result_path, RESULT_COLUMNS, rows)
    logging.info("Saved average MSE result to: %s", result_path)

def build_default_plot_dir(
    dataset_path: str, model_path: str | None, embodiment_tag: EmbodimentTag
) -> str:
    """Build the default plot directory under /gr00t/eval_results."""
    dataset_name = Path(dataset_path.rstrip("/\\")).name
    checkpoint_name = resolve_checkpoint_name(model_path)
    return str(Path("/Isaac-GR00T/gr00t/eval_results") / embodiment_tag.name / dataset_name / checkpoint_name)

def resolve_plot_save_path(
    save_plot_path: str | None,
    traj_id: int,
    multi_trajectory_plot: bool = False,
) -> str:
    """Resolve plot output path, supporting directories and {traj_id} templates."""
    if save_plot_path is None:
        return f"/tmp/open_loop_eval/traj_{traj_id}.jpeg"

    if "{traj_id}" in save_plot_path:
        return save_plot_path.format(traj_id=traj_id)

    raw_path = save_plot_path.strip()
    path = Path(raw_path)
    treat_as_directory = raw_path.endswith(("/", "\\")) or path.suffix == "" or path.is_dir()
    if treat_as_directory:
        return str(path / f"traj_{traj_id}.jpeg")

    if multi_trajectory_plot:
        return str(path.with_name(f"{path.stem}_traj_{traj_id}{path.suffix}"))

    return str(path)

def evaluate_single_trajectory(
    policy: BasePolicy,
    loader: LeRobotEpisodeLoader,
    traj_id: int,
    embodiment_tag: EmbodimentTag,
    modality_keys: list[str] | None = None,
    dataset_mean_state_dims: str | None = None,
    exclude_action_dims: str | None = None,
    auto_hand_gripper_dims: bool = False,
    enable_normalized_mse: bool = False,
    steps=300,
    action_horizon=16,
    save_plot_path=None,
    multi_trajectory_plot: bool = False,
):
    # Ensure steps doesn't exceed trajectory length
    traj = loader[traj_id]
    traj_length = len(traj)
    actual_steps = min(steps, traj_length)
    logging.info(
        f"Using {actual_steps} steps (requested: {steps}, trajectory length: {traj_length})"
    )

    pred_action_across_time = []
    mean_state_pred_action_across_time = []

    # Extract state and action keys separately and sort for consistent order
    state_keys = loader.modality_configs["state"].modality_keys
    action_keys = (
        loader.modality_configs["action"].modality_keys if modality_keys is None else modality_keys
    )

    dataset_statistics = loader.get_dataset_statistics()
    state_stats = dataset_statistics["state"]
    action_stats = dataset_statistics["action"]
    state_group_slices = build_group_slices_from_stats(state_stats, state_keys)
    action_group_slices = build_group_slices_from_stats(action_stats, action_keys)
    state_mean_vector = build_flat_mean_vector_from_stats(state_stats, state_keys)
    dataset_action_mean_vector = build_flat_mean_vector_from_stats(action_stats, action_keys)
    mean_state_dim_indices, excluded_action_dim_indices = resolve_eval_dimension_sets(
        dataset_mean_state_dims=dataset_mean_state_dims,
        exclude_action_dims=exclude_action_dims,
        auto_hand_gripper_dims=auto_hand_gripper_dims,
        state_keys=state_keys,
        action_keys=action_keys,
        state_group_slices=state_group_slices,
        action_group_slices=action_group_slices,
        state_dim=state_mean_vector.shape[0],
        action_dim=dataset_action_mean_vector.shape[0],
    )

    action_dims_without_excluded = invert_selected_dims(
        excluded_action_dim_indices,
        dataset_action_mean_vector.shape[0],
        "exclude_action_dims",
    )

    modality_configs = deepcopy(loader.modality_configs)
    modality_configs.pop("action")
    for step_count in range(0, actual_steps, action_horizon):
        data_point = extract_step_data(traj, step_count, modality_configs, embodiment_tag)
        logging.info(f"inferencing at step: {step_count}")
        parsed_obs = build_parsed_observation(
            states=data_point.states,
            images=data_point.images,
            text=data_point.text,
            modality_configs=loader.modality_configs,
        )
        pred_action_across_time.extend(
            predict_flat_action_sequence(policy, parsed_obs, action_keys, action_horizon)
        )

        if mean_state_dim_indices:
            mean_state_values = apply_flat_mean_to_grouped_values(
                grouped_values=data_point.states,
                group_slices=state_group_slices,
                flat_mean_vector=state_mean_vector,
                mean_dims=mean_state_dim_indices,
            )
            mean_parsed_obs = build_parsed_observation(
                states=mean_state_values,
                images=data_point.images,
                text=data_point.text,
                modality_configs=loader.modality_configs,
            )
            mean_state_pred_action_across_time.extend(
                predict_flat_action_sequence(policy, mean_parsed_obs, action_keys, action_horizon)
            )

    def extract_state_joints(traj: pd.DataFrame, columns: list[str]):
        np_dict = {}
        for column in columns:
            np_dict[column] = np.vstack([arr for arr in traj[column]])
        return np.concatenate([np_dict[column] for column in columns], axis=-1)

    # plot the joints
    state_joints_across_time = extract_state_joints(traj, [f"state.{key}" for key in state_keys])
    gt_action_across_time = extract_state_joints(traj, [f"action.{key}" for key in action_keys])[
        :actual_steps
    ]
    pred_action_across_time = np.array(pred_action_across_time)[:actual_steps]
    assert gt_action_across_time.shape == pred_action_across_time.shape, (
        f"gt_action: {gt_action_across_time.shape}, pred_action: {pred_action_across_time.shape}"
    )

    mean_state_pred_action_across_time = (
        np.array(mean_state_pred_action_across_time)[:actual_steps]
        if mean_state_pred_action_across_time
        else np.array(pred_action_across_time, copy=True)
    )
    assert gt_action_across_time.shape == mean_state_pred_action_across_time.shape, (
        "Mean-state prediction shape mismatch: "
        f"gt_action: {gt_action_across_time.shape}, "
        f"mean_state_pred_action: {mean_state_pred_action_across_time.shape}"
    )

    standard_full_mse, _ = compute_error_metrics(gt_action_across_time, pred_action_across_time)
    standard_without_excluded_mse, _ = compute_error_metrics(
        gt_action_across_time[:, action_dims_without_excluded],
        pred_action_across_time[:, action_dims_without_excluded],
    )
    dataset_mean_full_mse, _ = compute_error_metrics(
        gt_action_across_time, mean_state_pred_action_across_time
    )
    dataset_mean_without_excluded_mse, _ = compute_error_metrics(
        gt_action_across_time[:, action_dims_without_excluded],
        mean_state_pred_action_across_time[:, action_dims_without_excluded],
    )

    normalized_metrics: dict[str, Any] = {
        "normalized_mse_enabled": False,
        "normalized_standard_full_mse": None,
        "normalized_standard_without_excluded_mse": None,
        "normalized_dataset_mean_state_full_mse": None,
        "normalized_dataset_mean_state_without_excluded_mse": None,
        "normalized_per_group_mse": {},
    }
    if enable_normalized_mse:
        action_norm_params = resolve_policy_action_norm_params(policy, embodiment_tag)
        if action_norm_params is not None:
            action_scale_across_time = build_action_scale_across_time(
                action_norm_params=action_norm_params,
                action_keys=action_keys,
                actual_steps=actual_steps,
                action_horizon=action_horizon,
            )
            if action_scale_across_time.shape != gt_action_across_time.shape:
                raise ValueError(
                    f"Normalized action scale shape {action_scale_across_time.shape} does not match "
                    f"gt_action shape {gt_action_across_time.shape}."
                )

            normalized_standard_full_mse, _ = compute_normalized_error_metrics(
                gt_action_across_time,
                pred_action_across_time,
                action_scale_across_time,
            )
            normalized_standard_without_excluded_mse, _ = compute_normalized_error_metrics(
                gt_action_across_time[:, action_dims_without_excluded],
                pred_action_across_time[:, action_dims_without_excluded],
                action_scale_across_time[:, action_dims_without_excluded],
            )
            normalized_dataset_mean_full_mse, _ = compute_normalized_error_metrics(
                gt_action_across_time,
                mean_state_pred_action_across_time,
                action_scale_across_time,
            )
            normalized_dataset_mean_without_excluded_mse, _ = compute_normalized_error_metrics(
                gt_action_across_time[:, action_dims_without_excluded],
                mean_state_pred_action_across_time[:, action_dims_without_excluded],
                action_scale_across_time[:, action_dims_without_excluded],
            )

            normalized_metrics = {
                "normalized_mse_enabled": True,
                "normalized_standard_full_mse": normalized_standard_full_mse,
                "normalized_standard_without_excluded_mse": normalized_standard_without_excluded_mse,
                "normalized_dataset_mean_state_full_mse": normalized_dataset_mean_full_mse,
                "normalized_dataset_mean_state_without_excluded_mse": (
                    normalized_dataset_mean_without_excluded_mse
                ),
                "normalized_per_group_mse": compute_normalized_group_mse(
                    gt_action_across_time,
                    pred_action_across_time,
                    action_scale_across_time,
                    action_group_slices,
                ),
            }

    logging.info(
        "Four-MSE report with mean-state dims %s and excluded action dims %s",
        mean_state_dim_indices,
        excluded_action_dim_indices,
    )
    logging.info(f"Standard full-dim MSE: {standard_full_mse}")
    logging.info(f"Standard MSE without excluded dims: {standard_without_excluded_mse}")
    logging.info(f"Dataset-mean-state full-dim MSE: {dataset_mean_full_mse}")
    logging.info(f"Dataset-mean-state MSE without excluded dims: {dataset_mean_without_excluded_mse}")
    if normalized_metrics["normalized_mse_enabled"]:
        logging.info(
            "Normalized four-MSE report: standard_full=%s, standard_without_excluded=%s, "
            "dataset_mean_state_full=%s, dataset_mean_state_without_excluded=%s",
            normalized_metrics["normalized_standard_full_mse"],
            normalized_metrics["normalized_standard_without_excluded_mse"],
            normalized_metrics["normalized_dataset_mean_state_full_mse"],
            normalized_metrics["normalized_dataset_mean_state_without_excluded_mse"],
        )
        logging.info("Normalized per-group MSE: %s", normalized_metrics["normalized_per_group_mse"])

    logging.info(f"state_joints vs time {state_joints_across_time.shape}")
    logging.info(f"gt_action_joints vs time {gt_action_across_time.shape}")
    logging.info(f"pred_action_joints vs time {pred_action_across_time.shape}")

    resolved_save_plot_path = resolve_plot_save_path(
        save_plot_path,
        traj_id,
        multi_trajectory_plot=multi_trajectory_plot,
    )
    pred_action_series = {"pred action (raw)": pred_action_across_time}
    if mean_state_dim_indices and not np.allclose(
        mean_state_pred_action_across_time, pred_action_across_time
    ):
        pred_action_series["pred action (mean-state input)"] = mean_state_pred_action_across_time

    # Plot trajectory results
    plot_trajectory_results(
        state_joints_across_time=state_joints_across_time,
        gt_action_across_time=gt_action_across_time,
        pred_action_series=pred_action_series,
        traj_id=traj_id,
        state_keys=state_keys,
        action_keys=action_keys,
        action_horizon=action_horizon,
        save_plot_path=resolved_save_plot_path,
    )
    logging.info(f"Saved trajectory plot to: {resolved_save_plot_path}")

    return {
        "mean_state_dims": mean_state_dim_indices,
        "excluded_action_dims": excluded_action_dim_indices,
        "standard_full_mse": standard_full_mse,
        "standard_without_excluded_mse": standard_without_excluded_mse,
        "dataset_mean_state_full_mse": dataset_mean_full_mse,
        "dataset_mean_state_without_excluded_mse": dataset_mean_without_excluded_mse,
        "plot_path": resolved_save_plot_path,
        **normalized_metrics,
    }

@dataclass
class ArgsConfig:
    """Configuration for evaluating a policy."""

    host: str = "127.0.0.1"
    """Host to connect to."""

    port: int = 5555
    """Port to connect to."""

    steps: int = 200
    """Maximum number of steps to evaluate (will be capped by trajectory length)."""

    traj_ids: list[int] = field(default_factory=lambda: [0])
    """List of trajectory IDs to evaluate."""

    action_horizon: int = 16
    """Action horizon to evaluate."""

    dataset_path: str = "demo_data/cube_to_bowl_5/"
    """Path to the dataset."""

    embodiment_tag: str = "new_embodiment"
    """Embodiment tag (name or value, case-insensitive). Run with --help to see known tags."""

    model_path: str | None = None
    """Path to the model checkpoint."""

    denoising_steps: int = 4
    """Number of denoising steps to use."""

    save_plot_path: str | None = None
    """Optional manual plot path override. If None, auto-save under /gr00t/eval_results/."""

    modality_keys: list[str] | None = None
    """List of modality keys to plot. If None, plot all keys."""

    dataset_mean_state_dims: str | None = None
    """State dims to replace with evaluation-dataset mean before the alternate inference pass."""

    exclude_action_dims: str | None = None
    """Action dims excluded in the no-hand/no-gripper MSE. If None, reuse dataset_mean_state_dims when state/action dims match."""

    auto_hand_gripper_dims: bool = False
    """Auto-use keys containing 'hand' or 'gripper' for mean-state replacement and excluded-action MSE."""

    normalized_mse: bool = False
    """Compute normalized MSE for the current embodiment tag using processor action ranges."""

def main(args: ArgsConfig):
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    args.embodiment_tag = EmbodimentTag.resolve(args.embodiment_tag)

    auto_plot_dir = build_default_plot_dir(args.dataset_path, args.model_path, args.embodiment_tag)
    effective_save_plot_path = args.save_plot_path or auto_plot_dir

    # Download model checkpoint if it's an S3 path
    local_model_path = args.model_path

    # Extract global_step and checkpoint directory name from checkpoint path
    global_step = None
    if local_model_path:
        # Search for pattern "checkpoint-{number}" anywhere in the path
        match = re.search(r"checkpoint-(\d+)", local_model_path)
        if match:
            try:
                global_step = int(match.group(1))
                logging.info(f"Extracted global_step {global_step} from checkpoint path")
            except ValueError:
                logging.warning(
                    f"Could not parse step number from checkpoint path: {local_model_path}"
                )
        else:
            logging.warning(f"Could not find checkpoint-<step> pattern in path: {local_model_path}")

    if local_model_path is not None:
        import torch

        policy = Gr00tPolicy(
            embodiment_tag=args.embodiment_tag,
            model_path=local_model_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
    else:
        policy = PolicyClient(host=args.host, port=args.port)

    # Get the supported modalities for the policy
    modality = policy.get_modality_config()
    logging.info(f"Current modality config: \n{modality}")

    # Create the dataset
    dataset = LeRobotEpisodeLoader(
        dataset_path=args.dataset_path,
        modality_configs=modality,
        video_backend="torchcodec",
        video_backend_kwargs=None,
    )

    logging.info(f"Dataset length: {len(dataset)}")
    logging.info(f"Running evaluation on trajectories: {args.traj_ids}")
    logging.info(f"Plot outputs will be saved under: {effective_save_plot_path}")
    enable_normalized_mse = args.normalized_mse
    if enable_normalized_mse:
        logging.info(
            "Normalized MSE enabled for current embodiment tag: %s",
            args.embodiment_tag.value,
        )

    standard_full_mse_list = []
    standard_without_excluded_mse_list = []
    dataset_mean_state_full_mse_list = []
    dataset_mean_state_without_excluded_mse_list = []
    normalized_standard_full_mse_list = []
    normalized_standard_without_excluded_mse_list = []
    normalized_dataset_mean_state_full_mse_list = []
    normalized_dataset_mean_state_without_excluded_mse_list = []
    multi_trajectory_plot = len(args.traj_ids) > 1

    for traj_id in args.traj_ids:
        if traj_id >= len(dataset):
            logging.warning(f"Trajectory ID {traj_id} is out of range. Skipping.")
            continue

        logging.info(f"Running trajectory: {traj_id}")
        metrics = evaluate_single_trajectory(
            policy,
            dataset,
            traj_id,
            args.embodiment_tag,
            args.modality_keys,
            dataset_mean_state_dims=args.dataset_mean_state_dims,
            exclude_action_dims=args.exclude_action_dims,
            auto_hand_gripper_dims=args.auto_hand_gripper_dims,
            enable_normalized_mse=enable_normalized_mse,
            steps=args.steps,
            action_horizon=args.action_horizon,
            save_plot_path=effective_save_plot_path,
            multi_trajectory_plot=multi_trajectory_plot,
        )
        logging.info(
            "Four-MSE trajectory %s: standard_full=%s, standard_without_excluded=%s, "
            "dataset_mean_state_full=%s, dataset_mean_state_without_excluded=%s",
            traj_id,
            metrics["standard_full_mse"],
            metrics["standard_without_excluded_mse"],
            metrics["dataset_mean_state_full_mse"],
            metrics["dataset_mean_state_without_excluded_mse"],
        )
        standard_full_mse_list.append(metrics["standard_full_mse"])
        standard_without_excluded_mse_list.append(metrics["standard_without_excluded_mse"])
        dataset_mean_state_full_mse_list.append(metrics["dataset_mean_state_full_mse"])
        dataset_mean_state_without_excluded_mse_list.append(
            metrics["dataset_mean_state_without_excluded_mse"]
        )
        if metrics["normalized_mse_enabled"]:
            logging.info(
                "Normalized four-MSE trajectory %s: standard_full=%s, "
                "standard_without_excluded=%s, dataset_mean_state_full=%s, "
                "dataset_mean_state_without_excluded=%s",
                traj_id,
                metrics["normalized_standard_full_mse"],
                metrics["normalized_standard_without_excluded_mse"],
                metrics["normalized_dataset_mean_state_full_mse"],
                metrics["normalized_dataset_mean_state_without_excluded_mse"],
            )
            normalized_standard_full_mse_list.append(metrics["normalized_standard_full_mse"])
            normalized_standard_without_excluded_mse_list.append(
                metrics["normalized_standard_without_excluded_mse"]
            )
            normalized_dataset_mean_state_full_mse_list.append(
                metrics["normalized_dataset_mean_state_full_mse"]
            )
            normalized_dataset_mean_state_without_excluded_mse_list.append(
                metrics["normalized_dataset_mean_state_without_excluded_mse"]
            )

    if standard_full_mse_list:
        avg_standard_full_mse = np.mean(np.array(standard_full_mse_list))
        avg_standard_without_excluded_mse = np.mean(np.array(standard_without_excluded_mse_list))
        avg_dataset_mean_state_full_mse = np.mean(np.array(dataset_mean_state_full_mse_list))
        avg_dataset_mean_state_without_excluded_mse = np.mean(
            np.array(dataset_mean_state_without_excluded_mse_list)
        )
        logging.info(
            "Average four-MSE report: standard_full=%s, standard_without_excluded=%s, "
            "dataset_mean_state_full=%s, dataset_mean_state_without_excluded=%s",
            avg_standard_full_mse,
            avg_standard_without_excluded_mse,
            avg_dataset_mean_state_full_mse,
            avg_dataset_mean_state_without_excluded_mse,
        )
        average_metric_values = {
            "standard_full": avg_standard_full_mse,
            "standard_without_excluded": avg_standard_without_excluded_mse,
            "dataset_mean_state_full": avg_dataset_mean_state_full_mse,
            "dataset_mean_state_without_excluded": avg_dataset_mean_state_without_excluded_mse,
        }
        if normalized_standard_full_mse_list:
            avg_normalized_standard_full_mse = np.mean(np.array(normalized_standard_full_mse_list))
            avg_normalized_standard_without_excluded_mse = np.mean(
                np.array(normalized_standard_without_excluded_mse_list)
            )
            avg_normalized_dataset_mean_state_full_mse = np.mean(
                np.array(normalized_dataset_mean_state_full_mse_list)
            )
            avg_normalized_dataset_mean_state_without_excluded_mse = np.mean(
                np.array(normalized_dataset_mean_state_without_excluded_mse_list)
            )
            logging.info(
                "Average normalized four-MSE report: standard_full=%s, "
                "standard_without_excluded=%s, dataset_mean_state_full=%s, "
                "dataset_mean_state_without_excluded=%s",
                avg_normalized_standard_full_mse,
                avg_normalized_standard_without_excluded_mse,
                avg_normalized_dataset_mean_state_full_mse,
                avg_normalized_dataset_mean_state_without_excluded_mse,
            )
            average_metric_values = {
                "standard_full": avg_normalized_standard_full_mse,
                "standard_without_excluded": avg_normalized_standard_without_excluded_mse,
                "dataset_mean_state_full": avg_normalized_dataset_mean_state_full_mse,
                "dataset_mean_state_without_excluded": (
                    avg_normalized_dataset_mean_state_without_excluded_mse
                ),
            }
        elif enable_normalized_mse:
            logging.warning(
                "Normalized MSE was requested, but no normalized averages were available; "
                "saving Average four-MSE report instead."
            )

        upsert_average_mse_result(
            model_name=resolve_checkpoint_name(args.model_path),
            embodiment_tag=args.embodiment_tag.name,
            dataset_id=resolve_result_dataset_id(args.dataset_path),
            metric_values=average_metric_values,
        )
    else:
        logging.info("No valid trajectories were evaluated.")
    logging.info("Done")

if __name__ == "__main__":
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)
    main(config)