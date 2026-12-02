"""
Argument and configuration building for the Streamlit app.

This module handles all UI widget setup and argument namespace construction,
keeping app.py focused on core logic.
"""

import os
import argparse
import re
import time
from typing import Optional

import streamlit as st
import pandas as pd

from otitenet.app.utils import (
    extract_params_from_log_path,
    _make_model_selection_key,
    _unique_preserve_order,
    assign_stable_model_ids,
    attach_support_columns,
    attach_task_column,
    canonical_dataset_path,
    dedupe_model_rows,
    filter_models_df_by_task,
    get_split_mcc_metrics,
    get_model_order_metric,
    get_model_split_config,
    is_done_manifest_model_row,
    format_classifier_config,
    parse_classifier_config,
    resolve_best_classifier_config,
    enumerate_classification_heads,
    _optimization_cache_file_paths,
    sort_dataframe_by_model_metric,
    ensure_int,
    ensure_calibration_alias_columns,
    normalize_train_datasets,
    split_config_key,
    split_combo_key_from_row,
    split_combo_key_to_values,
    split_config_segment,
)

from otitenet.app.artifact_registry import (
    available_dataset_paths_from_registry,
    load_best_models_registry,
    preferred_model_artifact_dir,
)
from otitenet.app.background import clear_completed
from otitenet.app.services.production_model_service import set_production_model
from otitenet.app.utils_dataset_names import get_short_dataset_name, get_short_dataset_names
from otitenet.data.labels import label_scheme_for_task
from otitenet.data.dataset_paths import infer_output_subdir_from_split_datasets


def _preserve_active_page_for_sidebar_rerun() -> None:
    active_page = st.session_state.get("active_page_id")
    if active_page:
        st.session_state["_restore_active_page_id"] = active_page


@st.cache_data(ttl=3600)
def _available_dataset_paths(data_dir: str) -> list[str]:
    """Return dataset folders under data_dir, including nested folders with infos.csv."""
    registry_paths = available_dataset_paths_from_registry(data_dir)
    out = list(registry_paths or [])
    if not os.path.isdir(data_dir):
        return sorted(dict.fromkeys(out))
    for root, _dirs, files in os.walk(data_dir):
        if "infos.csv" not in files:
            continue
        rel = os.path.relpath(root, data_dir).replace("\\", "/")
        if rel != ".":
            out.append(rel)
    return sorted(dict.fromkeys(out))


@st.cache_data(show_spinner=False)
def _cached_listdir(path: str) -> list[str]:
    """Cache artifact-directory listings across Streamlit reruns."""
    try:
        return sorted(os.listdir(path)) if os.path.isdir(path) else []
    except OSError:
        return []


@st.cache_data(show_spinner=False)
def _cached_subdirs(path: str, prefix: str = "") -> list[str]:
    names = _cached_listdir(path)
    return [
        name for name in names
        if (not prefix or name.startswith(prefix))
        and os.path.isdir(os.path.join(path, name))
    ]


def _infer_new_size_from_dataset_path(dataset_path: str, default: int = 224) -> int:
    try:
        dataset_text = "" if dataset_path is None or pd.isna(dataset_path) else str(dataset_path)
    except Exception:
        dataset_text = str(dataset_path or "")
    match = re.search(r"(?:^|/)otite_ds_(\d+)(?:/|$)", dataset_text)
    if match:
        return int(match.group(1))
    try:
        return int(dataset_text.split("_")[-1])
    except Exception:
        return default


def _canonical_dataset_path(dataset_path: str) -> str:
    return canonical_dataset_path(dataset_path)


def _filter_models_df_by_dataset(df: pd.DataFrame, dataset_path: str) -> pd.DataFrame:
    """Keep only rows proven to belong to the selected dataset."""
    if df is None or df.empty or not dataset_path:
        return df
    if "Dataset" not in df.columns:
        return df.iloc[0:0].copy()
    selected_key = _canonical_dataset_path(dataset_path)
    row_keys = df["Dataset"].map(_canonical_dataset_path)
    return df[row_keys == selected_key].copy()


def _dataset_with_split_fallback(explicit_dataset, inferred_dataset: str) -> str:
    """Preserve artifact provenance; use the split-derived dataset only if absent."""
    if _has_value(explicit_dataset):
        return _canonical_dataset_path(explicit_dataset)
    return _canonical_dataset_path(inferred_dataset)


def _progress_manifest_dataset_paths(task: str = "", model_name: str = "") -> list[str]:
    """Return dataset paths recorded by launcher progress manifests."""
    task_text = str(task or "").strip()
    if not task_text:
        return []

    root = os.path.join("logs", "progresses", task_text)
    if not os.path.isdir(root):
        return []

    values = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if f"PROD_{task_text}_job_manifest.csv" not in filenames:
            continue
        manifest_path = os.path.join(dirpath, f"PROD_{task_text}_job_manifest.csv")
        try:
            df = pd.read_csv(manifest_path, dtype=str).fillna("")
        except Exception:
            continue
        if model_name and "model" in df.columns:
            df = df[df["model"].astype(str) == str(model_name)]
        for col in ["dataset_name", "dataset_key"]:
            if col not in df.columns:
                continue
            for value in df[col].astype(str).tolist():
                value = value.strip().replace("\\", "/")
                if not value:
                    continue
                if "/" not in value and value.startswith("otite_ds_"):
                    parts = value.split("_", 3)
                    if len(parts) == 4:
                        value = f"{parts[0]}_{parts[1]}_{parts[2]}/{parts[3]}"
                values.append(_canonical_dataset_path(value))
    return _unique_preserve_order([v for v in values if v])


def _best_model_registry_paths(task: str = "", model_name: str = "") -> list[str]:
    """Return dataset paths used by best-model artifacts from the CSV registry."""
    try:
        df = load_best_models_registry()
    except Exception:
        return _progress_manifest_dataset_paths(task, model_name)
    if df.empty or "dataset_path" not in df.columns:
        return _progress_manifest_dataset_paths(task, model_name)
    if task and "task" in df.columns:
        df = df[df["task"].astype(str) == str(task)]
    if model_name and "model_name" in df.columns:
        df = df[df["model_name"].astype(str) == str(model_name)]
    values = [_canonical_dataset_path(str(v).strip().replace("\\", "/")) for v in df["dataset_path"].tolist()]
    values.extend(_progress_manifest_dataset_paths(task, model_name))
    return sorted(dict.fromkeys([v for v in values if v]))


def _best_model_registry_tasks() -> list[str]:
    """Return tasks present in the best-model CSV registry."""
    try:
        df = load_best_models_registry()
    except Exception:
        return []
    if df.empty or "task" not in df.columns:
        return []
    values = [str(v).strip() for v in df["task"].tolist()]
    return sorted(dict.fromkeys([v for v in values if v]))


def _available_tasks() -> list[str]:
    """Return registered and active tasks visible to the application.

    Active experiments create their progress directory before they have a
    completed model in the best-model registry, so task discovery must merge
    both sources rather than treating the registry as an exclusive source.
    """
    values = list(_best_model_registry_tasks())
    for root in ("logs/best_models", "logs/progresses"):
        if not os.path.isdir(root):
            continue
        values.extend(
            name
            for name in os.listdir(root)
            if name and not name.startswith(".") and os.path.isdir(os.path.join(root, name))
        )
    return sorted(dict.fromkeys(values))


def _dataset_path_for_split_combo(combo_key: str, available_paths: list[str]) -> str:
    train_datasets, valid_dataset, test_dataset = split_combo_key_to_values(str(combo_key or "").replace(";", ","))
    subdir = infer_output_subdir_from_split_datasets(train_datasets, valid_dataset, test_dataset)
    if not subdir:
        return ""

    available = [_canonical_dataset_path(p) for p in available_paths]
    exact_matches = [p for p in available if os.path.basename(p) == subdir]
    if exact_matches:
        non_inference = [p for p in exact_matches if not p.endswith("_inference")]
        return sorted(non_inference or exact_matches)[0]

    inference_matches = [
        p for p in available
        if os.path.basename(p).removesuffix("_inference") == subdir
    ]
    if inference_matches:
        non_inference = [p for p in inference_matches if not p.endswith("_inference")]
        return sorted(non_inference or inference_matches)[0]

    return ""


def _split_combos_for_task_model(cursor, task: str, model_name: str) -> list[str]:
    combos: list[str] = []
    try:
        cursor.execute(
            """
            SELECT DISTINCT train_datasets, valid_dataset, test_dataset, split_config_key
            FROM best_models_registry
            WHERE model_name = %s
              AND (%s = '' OR task = %s)
            """,
            (model_name, str(task or ""), str(task or "")),
        )
        for train_datasets, valid_dataset, test_dataset, combo_key in cursor.fetchall() or []:
            key = str(combo_key or "").strip().replace(";", ",")
            if not key:
                key = split_config_key(train_datasets, valid_dataset, test_dataset)
            if key.replace("|", "").strip():
                combos.append(key)
    except Exception:
        pass

    try:
        models_path = os.path.join("logs", "best_models", str(task or ""), "models.csv")
        if os.path.exists(models_path):
            df = pd.read_csv(models_path, dtype=str).fillna("")
            model_col = "model" if "model" in df.columns else "model_name" if "model_name" in df.columns else None
            if model_col:
                df = df[df[model_col].astype(str) == str(model_name)]
            for _, row in df.iterrows():
                key = str(row.get("split_config_key", "") or "").strip().replace(";", ",")
                if not key:
                    key = split_config_key(row.get("train_datasets"), row.get("valid_dataset"), row.get("test_dataset"))
                if key.replace("|", "").strip():
                    combos.append(key)
    except Exception:
        pass

    try:
        root = os.path.join("logs", "progresses", str(task or ""))
        if os.path.isdir(root):
            for dirpath, _dirnames, filenames in os.walk(root):
                manifest_name = f"PROD_{task}_job_manifest.csv"
                if manifest_name not in filenames:
                    continue
                df = pd.read_csv(os.path.join(dirpath, manifest_name), dtype=str).fillna("")
                if model_name and "model" in df.columns:
                    df = df[df["model"].astype(str) == str(model_name)]
                for _, row in df.iterrows():
                    key = split_config_key(row.get("train_datasets"), row.get("valid_dataset"), row.get("test_dataset"))
                    if key.replace("|", "").strip():
                        combos.append(key)
    except Exception:
        pass

    return _unique_preserve_order(combos)


def _progress_manifest_model_rows(task: str = "", model_name: str = "") -> pd.DataFrame:
    """Return completed progress rows in the Quick Model Selection row shape.

    The shared leaderboard loader recursively reads both done launcher
    manifests and ``*_completed_runs_metrics.csv`` files.  Reuse it here so the
    default "Database + Manifest" inventory includes completed fresh runs too.
    """
    task_text = str(task or "").strip()
    if not task_text:
        return pd.DataFrame()

    root = os.path.join("logs", "progresses", task_text)
    if not os.path.isdir(root):
        return pd.DataFrame()

    try:
        from otitenet.app.pages.leaderboard import _progress_manifest_models_dataframe

        progress_df = _progress_manifest_models_dataframe(task=task_text)
        if model_name and not progress_df.empty and "Model Name" in progress_df.columns:
            progress_df = progress_df[
                progress_df["Model Name"].astype(str) == str(model_name)
            ]
        return progress_df.reset_index(drop=True)
    except Exception:
        # Retain the legacy manifest-only scanner as a safe fallback.
        pass

    rows = []
    manifest_name = f"PROD_{task_text}_job_manifest.csv"
    for dirpath, _dirnames, filenames in os.walk(root):
        if manifest_name not in filenames:
            continue
        manifest_path = os.path.join(dirpath, manifest_name)
        try:
            df = pd.read_csv(manifest_path, dtype=str).fillna("")
        except Exception:
            continue
        if model_name and "model" in df.columns:
            df = df[df["model"].astype(str) == str(model_name)]
        if "job_state" in df.columns:
            df = df[df["job_state"].astype(str).str.lower() == "done"]
        for _, row in df.iterrows():
            dataset = str(_first_value(row.get("dataset_name"), row.get("dataset_key"), default="")).strip().replace("\\", "/")
            if dataset and "/" not in dataset and dataset.startswith("otite_ds_"):
                parts = dataset.split("_", 3)
                if len(parts) == 4:
                    dataset = f"{parts[0]}_{parts[1]}_{parts[2]}/{parts[3]}"
            dataset = _canonical_dataset_path(dataset)

            task_value = str(_first_value(row.get("task"), task_text, default=task_text)).strip() or task_text
            uuid = str(_first_value(row.get("uuid"), default="")).strip()
            source_run_path = os.path.join("logs", task_value, uuid) if uuid else ""
            if source_run_path and not os.path.isdir(source_run_path):
                source_run_path = ""
            log_path = source_run_path or str(_first_value(row.get("stdout_file"), row.get("log_file"), default="")).strip()
            classif_loss = str(_first_value(row.get("classif_loss"), row.get("loss"), default="")).strip()
            split_key = split_config_key(row.get("train_datasets"), row.get("valid_dataset"), row.get("test_dataset"))
            rows.append(
                {
                    "exp ID": str(_first_value(row.get("exp_id"), row.get("job_id"), uuid, default="")).strip(),
                    "Model Name": str(_first_value(row.get("model"), model_name, default="")).strip(),
                    "NSize": str(_first_value(row.get("new_size"), default="")).strip(),
                    "FGSM": str(_first_value(row.get("fgsm"), default="")).strip(),
                    "Prototypes": str(_first_value(row.get("prototype"), row.get("prototypes"), default="")).strip(),
                    "NPos": str(_first_value(row.get("n_positives"), default="")).strip(),
                    "NNeg": str(_first_value(row.get("n_negatives"), default="")).strip(),
                    "DLoss": str(_first_value(row.get("dloss"), default="")).strip(),
                    "Dist_Fct": str(_first_value(row.get("dist_fct"), default="")).strip(),
                    "Classif_Loss": classif_loss,
                    "N_Calibration": str(_first_value(row.get("n_calibration"), default="")).strip(),
                    "n_cal": str(_first_value(row.get("n_cal"), row.get("n_calibration"), default="")).strip(),
                    "Accuracy": pd.NA,
                    "MCC": pd.NA,
                    "Normalize": str(_first_value(row.get("normalize"), default="")).strip(),
                    "N_Neighbors": str(_first_value(row.get("knn"), row.get("n_neighbors"), default="")).strip(),
                    "Log Path": log_path,
                    "Proto_Strat": str(_first_value(row.get("prototype_strategy"), default="")).strip(),
                    "Proto_Comp": str(_first_value(row.get("prototype_components"), default="")).strip(),
                    "train_datasets": str(_first_value(row.get("train_datasets"), default="")).strip(),
                    "valid_dataset": str(_first_value(row.get("valid_dataset"), default="")).strip(),
                    "test_dataset": str(_first_value(row.get("test_dataset"), default="")).strip(),
                    "split_config_key": split_key,
                    "Artifact ID": uuid,
                    "Best Model Dir": source_run_path or log_path,
                    "Source Run Path": source_run_path,
                    "Artifact Dataset": dataset,
                    "Combo Dataset": dataset,
                    "Dataset": dataset,
                    "Task": task_value,
                }
            )
    return pd.DataFrame(rows)


def _append_manifest_model_rows(base_df: pd.DataFrame, manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Append manifest rows after aligning columns, tolerating an empty manifest."""
    if manifest_df is None or manifest_df.empty:
        return ensure_calibration_alias_columns(base_df.copy())
    if base_df is None or base_df.empty:
        return ensure_calibration_alias_columns(manifest_df.copy())

    out = base_df.copy()
    manifest_aligned = manifest_df.copy()
    for col in out.columns:
        if col not in manifest_aligned.columns:
            manifest_aligned[col] = pd.NA
    for col in manifest_aligned.columns:
        if col not in out.columns:
            out[col] = pd.NA
    return ensure_calibration_alias_columns(pd.concat([out, manifest_aligned[out.columns]], ignore_index=True))


def _has_value(value) -> bool:
    if value is None:
        return False
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, bool) and missing:
        return False
    return str(value).strip() not in {"", "None", "nan", "NaN", "<NA>", "—"}


def _first_value(*values, default=None):
    for value in values:
        if _has_value(value):
            return value
    return default


def _prefer_source_artifact_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Use source run artifacts for app loading when available; keep mirror path as fallback metadata."""
    if df.empty:
        return df
    df = df.copy()
    if "Best Model Dir" not in df.columns:
        df["Best Model Dir"] = df.get("Log Path", "")
    if "Source Run Path" not in df.columns:
        df["Source Run Path"] = ""
    if "Artifact ID" not in df.columns:
        df["Artifact ID"] = ""
    for idx, row in df.iterrows():
        preferred = preferred_model_artifact_dir(row.to_dict())
        if preferred:
            df.at[idx, "Artifact Log Path"] = preferred
            df.at[idx, "Log Path"] = preferred
    return df


def _validate_and_resolve_dataset(params_dict: dict, data_dir: str = './data') -> dict:
    """Validate the Dataset key inside the params_dict, replacing with a valid folder if needed."""
    task = _first_value(params_dict.get("Task"), params_dict.get("task"), default="otite")
    model_name = _first_value(params_dict.get("Model Name"), params_dict.get("model_name"), default="default")
    dataset = _canonical_dataset_path(params_dict.get("Dataset"))
    
    # Strip any data/ prefix
    if isinstance(dataset, str) and (dataset.startswith("data/") or dataset.startswith("./data/")):
        dataset = dataset.replace("./data/", "").replace("data/", "")
        
    if dataset == "otite_ds_-1":
        dataset = None

    if dataset and os.path.isfile(os.path.join(data_dir, dataset, "infos.csv")):
        params_dict["Dataset"] = _canonical_dataset_path(dataset)
        return params_dict
        
    model_log_dir = os.path.join('logs/best_models', task, model_name)
    if os.path.isdir(model_log_dir):
        log_subdirs = sorted([d for d in os.listdir(model_log_dir) if os.path.isdir(os.path.join(model_log_dir, d)) and d != 'otite_ds_-1'])
        if log_subdirs:
            if not dataset or dataset not in log_subdirs:
                # Prefer otite_ds_224 if available as a robust fallback, else first available
                if 'otite_ds_224' in log_subdirs:
                    dataset = 'otite_ds_224'
                else:
                    dataset = log_subdirs[0]
                    
    available_datasets = _available_dataset_paths(data_dir)
    if not dataset or dataset not in available_datasets:
        valid_datasets = [d for d in available_datasets if d != 'otite_ds_-1']
        if valid_datasets:
            if 'otite_ds_224' in valid_datasets:
                dataset = 'otite_ds_224'
            else:
                dataset = valid_datasets[0]
        else:
            dataset = 'otite_ds_64'
            
    params_dict["Dataset"] = _canonical_dataset_path(dataset)
    return params_dict


def _args_namespace_from_model_row(model_row: dict) -> argparse.Namespace:
    """Build an args-like namespace from a Quick Model Selection / registry row."""
    row = dict(model_row)
    parse_path = _first_value(
        row.get("Best Model Dir"),
        row.get("best_model_dir"),
        row.get("Log Path"),
        row.get("log_path"),
    )
    row.update(extract_params_from_log_path(parse_path))
    row = _validate_and_resolve_dataset(row)
    dataset = _first_value(row.get("Dataset"), row.get("path"), default="otite_ds_64")
    if isinstance(dataset, str) and not os.path.isabs(dataset) and not dataset.startswith("data/"):
        dataset = f"data/{dataset}"
    proto_comp = _first_value(row.get("Proto_Comp"), row.get("prototype_components"), default=1)
    try:
        proto_comp = int(proto_comp)
    except (TypeError, ValueError):
        proto_comp = 1
    return argparse.Namespace(
        task=_first_value(row.get("Task"), row.get("task"), default="otite"),
        model_name=_first_value(row.get("Model Name"), row.get("model_name")),
        path=dataset,
        new_size=ensure_int(_first_value(row.get("NSize"), row.get("new_size"), default=64)),
        fgsm=str(_first_value(row.get("FGSM"), row.get("fgsm"), default="0")),
        n_calibration=str(_first_value(row.get("n_cal"), row.get("N_Calibration"), row.get("n_calibration"), default="0")),
        classif_loss=str(_first_value(row.get("Classif_Loss"), row.get("classif_loss"), default="triplet")),
        dloss=str(_first_value(row.get("DLoss"), row.get("dloss"), default="triplet")),
        prototypes_to_use=str(_first_value(row.get("Prototypes"), row.get("prototypes_to_use"), default="class")),
        n_positives=str(_first_value(row.get("NPos"), row.get("n_positives"), default="1")),
        n_negatives=str(_first_value(row.get("NNeg"), row.get("n_negatives"), default="1")),
        normalize=str(_first_value(row.get("Normalize"), row.get("normalize"), default="no")),
        dist_fct=str(_first_value(row.get("Dist_Fct"), row.get("dist_fct"), default="euclidean")),
        n_neighbors=int(_first_value(row.get("N_Neighbors"), row.get("n_neighbors"), default=1)),
        prototype_strategy=str(_first_value(row.get("Proto_Strat"), row.get("prototype_strategy"), default="mean")),
        prototype_components=proto_comp,
        train_datasets=str(_first_value(row.get("train_datasets"), row.get("Train Datasets"), default="")),
        valid_dataset=str(_first_value(row.get("valid_dataset"), row.get("Valid Dataset"), default="")),
        test_dataset=str(_first_value(row.get("test_dataset"), row.get("Test Dataset"), default="")),
        split_config_in_path=_has_value(_first_value(row.get("_split_config_in_path"), row.get("Split Segment"), row.get("split_config_key"))),
        _split_config_in_path=_has_value(_first_value(row.get("_split_config_in_path"), row.get("Split Segment"), row.get("split_config_key"))),
        log_path=str(_first_value(
            row.get("Artifact Log Path"),
            row.get("Best Model Dir"),
            row.get("Source Run Path"),
            row.get("Log Path"),
            row.get("log_path"),
            default="",
        )),
    )


def _render_classification_head_selector(model_row: dict, model_selection_key: str) -> Optional[str]:
    """Show classification-head selectbox for the current Quick Model Selection row."""
    tmp_args = _args_namespace_from_model_row(model_row)
    heads = _enumerate_classification_heads_cached(tmp_args, model_selection_key)
    if not heads:
        st.caption("No learned-embedding heads cached. Run optimization in Tab 1.")
        return None

    # Always select the head with the highest Valid MCC as default
    best_head = max(heads, key=lambda h: h.get("valid_mcc", h.get("mcc", float('-inf'))))
    head_configs = [h["config"] for h in heads]
    head_labels = {
        h["config"]: f"{h['label']} (Valid MCC {h.get('valid_mcc', h.get('mcc', float('nan'))):.4f})" + (f" — {h['details']}" if h.get("details") else "")
        for h in heads
    }

    widget_key = f"sidebar_classification_head_{model_selection_key}"
    prev_model_key = st.session_state.get("sidebar_classification_head_model_key")
    if prev_model_key != model_selection_key:
        st.session_state["sidebar_classification_head_model_key"] = model_selection_key
        st.session_state[widget_key] = best_head["config"]

    current = st.session_state.get(widget_key)
    if current not in head_configs:
        st.session_state[widget_key] = best_head["config"]

    st.selectbox(
        "Classification head",
        options=head_configs,
        format_func=lambda c: head_labels.get(c, format_classifier_config(c)),
        key=widget_key,
        help="Learned-embedding classifier used for inference across tabs (when optimized inference is enabled).",
    )
    selected_cfg = st.session_state.get(widget_key, best_head["config"])
    selected_head = next((h for h in heads if h.get("config") == selected_cfg), best_head)
    st.session_state["sidebar_classification_head_config"] = selected_cfg
    st.session_state["sidebar_classification_head_n_aug"] = selected_head.get("n_aug")
    st.session_state["optimized_k_value"] = selected_cfg
    st.session_state["learned_classifier_label"] = format_classifier_config(selected_cfg)
    # Always show the best Valid MCC for the selected model in the sidebar
    st.markdown(f"**Recommended validation MCC (all repeats when available):** {best_head.get('valid_mcc', best_head.get('mcc', float('nan'))):.4f}")
    return selected_cfg


from otitenet.app.ui_helpers import choose_dataset
from otitenet.utils.update_model_ranks import update_model_ranks


DEFAULT_APP_TRAIN_DATASETS = "Banque_Calaman_USA_2020_trie_CM,Banque_Comert_Turquie_2020_jpg"
MODEL_RANK_REFRESH_SECONDS = 300


def _refresh_model_ranks_maybe(force: bool = False) -> bool:
    """Refresh persisted model ranks at most once per short interval."""
    now = time.monotonic()
    last_refresh = float(st.session_state.get("model_rank_last_refresh_ts", 0.0) or 0.0)
    if not force and last_refresh and now - last_refresh < MODEL_RANK_REFRESH_SECONDS:
        return False
    update_model_ranks()
    st.session_state["model_rank_last_refresh_ts"] = now
    return True



@st.cache_data(show_spinner=False)
def _query_sidebar_registry_rows_cached(_cursor):
    """Read the model registry once; ordinary widget reruns reuse the result."""
    try:
        try:
            _cursor.execute(
                """
                SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct, classif_loss,
                       n_calibration, accuracy, mcc, normalize, n_neighbors, log_path, model_rank,
                       prototype_strategy, prototype_components,
                       train_datasets, valid_dataset, test_dataset, split_config_key,
                       artifact_id, best_model_dir, source_run_log_path
                FROM best_models_registry
                ORDER BY (model_rank IS NULL) ASC, model_rank ASC, mcc DESC
                """
            )
            rows = _cursor.fetchall() or []
        except Exception:
            _cursor.execute(
                """
                SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct, classif_loss,
                       n_calibration, accuracy, mcc, normalize, n_neighbors, log_path, model_rank,
                       prototype_strategy, prototype_components,
                       train_datasets, valid_dataset, test_dataset, split_config_key
                FROM best_models_registry
                ORDER BY (model_rank IS NULL) ASC, model_rank ASC, mcc DESC
                """
            )
            rows = [tuple(list(row) + [None, None, None]) for row in (_cursor.fetchall() or [])]
        return rows, True
    except Exception:
        try:
            try:
                _cursor.execute(
                    """
                    SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct, classif_loss,
                           n_calibration, accuracy, mcc, normalize, n_neighbors, log_path,
                           prototype_strategy, prototype_components,
                           train_datasets, valid_dataset, test_dataset, split_config_key,
                           artifact_id, best_model_dir, source_run_log_path
                    FROM best_models_registry
                    ORDER BY mcc DESC
                    """
                )
                rows = _cursor.fetchall() or []
            except Exception:
                _cursor.execute(
                    """
                    SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct, classif_loss,
                           n_calibration, accuracy, mcc, normalize, n_neighbors, log_path,
                           prototype_strategy, prototype_components,
                           train_datasets, valid_dataset, test_dataset, split_config_key
                    FROM best_models_registry
                    ORDER BY mcc DESC
                    """
                )
                rows = [tuple(list(row) + [None, None, None]) for row in (_cursor.fetchall() or [])]
            return rows, False
        except Exception:
            _cursor.execute(
                """
                SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct, classif_loss,
                       n_calibration, accuracy, mcc, normalize, n_neighbors, log_path,
                       prototype_strategy, prototype_components
                FROM best_models_registry
                ORDER BY mcc DESC
                """
            )
            rows = [tuple(list(row) + [None, None, None, None, None, None, None]) for row in (_cursor.fetchall() or [])]
            return rows, False


def clear_sidebar_data_caches() -> None:
    _query_sidebar_registry_rows_cached.clear()
    _available_dataset_paths.clear()
    _cached_listdir.clear()
    _cached_subdirs.clear()
    st.session_state.pop('sidebar_task_inventory_cache', None)
    st.session_state.pop('sidebar_parameter_rank_source', None)


def _optimization_cache_signature(tmp_args) -> tuple:
    signature = []
    for path in _optimization_cache_file_paths(tmp_args):
        if not path:
            continue
        try:
            stat = os.stat(path)
            signature.append((path, stat.st_mtime_ns, stat.st_size))
        except (OSError, TypeError, ValueError):
            signature.append((path, None, None))
    return tuple(signature)


def _enumerate_classification_heads_cached(tmp_args, model_selection_key: str) -> list[dict]:
    """Cache sidebar head choices across Streamlit reruns."""
    from otitenet.app.services.repeat_recommendations import repeat_members
    if not repeat_members(tmp_args).empty:
        return enumerate_classification_heads(tmp_args)
    cache = st.session_state.setdefault("sidebar_classification_heads_cache", {})
    signature = _optimization_cache_signature(tmp_args)
    metric = str(st.session_state.get("model_order_metric", ""))
    cache_key = (
        str(model_selection_key),
        signature,
        metric,
    )
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    heads = enumerate_classification_heads(tmp_args)
    cache.clear()
    cache[cache_key] = heads
    return heads


def _prefetch_classification_heads(model_selection_key: str, model_row: dict, metric: str) -> None:
    """Background prefetch is disabled because head enumeration touches Streamlit caches."""
    return None


def _split_combo_key_from_values(train_datasets, valid_dataset, test_dataset) -> str:
    return split_config_key(train_datasets, valid_dataset, test_dataset)


def _normalize_sidebar_option(value, prefix: str = "") -> str:
    text = str(value if value is not None else "").strip().lower()
    if prefix and text.startswith(prefix.lower()):
        text = text[len(prefix):]
    return text


def _order_sidebar_options_by_best_valid(
    options,
    models_df: pd.DataFrame,
    column: str,
    *,
    prefix: str = "",
):
    """Rank dropdown values by their best validation MCC across all support fractions."""
    options = list(options or [])
    if len(options) < 2 or models_df is None or models_df.empty or column not in models_df.columns:
        return options
    valid = pd.to_numeric(models_df.get("Valid MCC"), errors="coerce")
    if valid.isna().all():
        valid = pd.to_numeric(models_df.get("MCC"), errors="coerce")
    values = models_df[column].map(lambda v: _normalize_sidebar_option(v, prefix))
    best = {}
    for option in options:
        norm = _normalize_sidebar_option(option, prefix)
        scores = valid[values.eq(norm)].dropna()
        best[str(option)] = float(scores.max()) if not scores.empty else float("-inf")
    return sorted(options, key=lambda value: (-best.get(str(value), float("-inf")), str(value)))


def _resolve_production_head_config(row: dict, selected_head_config=None):
    if selected_head_config is not None and str(selected_head_config).strip() not in {"", "None", "nan", "—"}:
        return selected_head_config
    row = row or {}
    return _first_value(
        row.get('Best Head Config'),
        row.get('Head Config'),
        row.get('head_config'),
        row.get('classification_head_config'),
        row.get('best_classifier_config'),
        default="baseline_linear_svc",
    )


def _resolve_production_head_n_aug(row: dict, selected_head_n_aug=None):
    if selected_head_n_aug is not None and str(selected_head_n_aug).strip() not in {"", "None", "nan", "—"}:
        return selected_head_n_aug
    row = row or {}
    return _first_value(
        row.get('Head N Aug'),
        row.get('Best Head N Aug'),
        row.get('best_head_n_aug'),
        row.get('N Aug'),
        row.get('n_aug'),
    )


def _set_distance_aliases(model_dict: dict, distance: str | None) -> dict:
    """Keep production distance aliases synchronized before persistence/export."""
    if distance is None or str(distance).strip() in {"", "None", "none", "nan", "NaN", "—"}:
        return model_dict
    distance = str(distance).strip().lower()
    if distance not in {"euclidean", "cosine"}:
        return model_dict
    model_dict["Dist_Fct"] = distance
    model_dict["dist_fct"] = distance
    model_dict["dist_metric"] = distance
    model_dict["Distance"] = distance
    return model_dict


def _best_head_metadata_for_model_row(row: dict, selection_key: str | None = None):
    row = row or {}
    selection_key = selection_key or _make_model_selection_key(row)
    selected_head_model_key = st.session_state.get('sidebar_classification_head_model_key')
    selected_head_config = None
    selected_head_n_aug = None
    if selected_head_model_key == selection_key:
        selected_head_config = st.session_state.get('sidebar_classification_head_config')
        selected_head_n_aug = st.session_state.get('sidebar_classification_head_n_aug')

    if selected_head_config is not None and str(selected_head_config).strip() not in {"", "None", "nan", "—"}:
        head_config = str(selected_head_config)
        head_n_aug = _resolve_production_head_n_aug(row, selected_head_n_aug)
        return head_config, head_n_aug

    try:
        heads = _enumerate_classification_heads_cached(
            _args_namespace_from_model_row(row),
            selection_key,
        )
        if heads:
            best_head = max(heads, key=lambda h: h.get("valid_mcc", h.get("mcc", float("-inf"))))
            return str(best_head.get("config")), best_head.get("n_aug")
    except Exception:
        pass

    return _resolve_production_head_config(row), _resolve_production_head_n_aug(row)


def _apply_head_metadata_to_model_dict(model_dict: dict, source_row: dict, selection_key: str | None = None) -> dict:
    """Persist the resolved learned-embedding head alongside a selected model."""
    head_config, head_n_aug = _best_head_metadata_for_model_row(source_row, selection_key)
    if head_config is None or str(head_config).strip() in {"", "None", "nan", "—"}:
        return model_dict

    head_config = str(head_config)
    head_label = format_classifier_config(head_config)
    head_meta = parse_classifier_config(head_config)
    model_dict['Best Head Config'] = head_config
    model_dict['Head Config'] = head_config
    model_dict['head_config'] = head_config
    model_dict['classification_head_config'] = head_config
    model_dict['best_classifier_config'] = head_config
    model_dict['Head'] = head_label
    model_dict['head_name'] = head_label
    model_dict['learned_classifier_label'] = head_label
    model_dict['head_family'] = head_meta.get('family')
    for key, value in head_meta.items():
        if value is not None:
            model_dict[key] = value
    if head_meta.get("family") == "prototype":
        model_dict["Prototypes"] = "class"
        model_dict["prototypes_to_use"] = "class"
        if head_meta.get("strategy") is not None:
            model_dict["prototype_strategy"] = head_meta.get("strategy")
            model_dict["Proto_Strat"] = head_meta.get("strategy")
        if head_meta.get("components") is not None:
            model_dict["prototype_components"] = head_meta.get("components")
            model_dict["Proto_Comp"] = head_meta.get("components")
    elif head_meta.get("family") == "knn" and head_meta.get("k") is not None:
        model_dict["N_Neighbors"] = head_meta.get("k")
        model_dict["n_neighbors"] = head_meta.get("k")

    if head_n_aug is not None and str(head_n_aug).strip() not in {"", "None", "nan", "—"}:
        model_dict['Head N Aug'] = head_n_aug
        model_dict['Best Head N Aug'] = head_n_aug
        model_dict['N Aug'] = head_n_aug
        model_dict['n_aug'] = head_n_aug
        model_dict['head_n_aug'] = head_n_aug

    return model_dict


def _split_combo_key_from_row(row) -> str:
    return split_combo_key_from_row(row)


def _split_combo_label(combo_key: str) -> str:
    train_datasets, valid_dataset, test_dataset = split_combo_key_to_values(combo_key)
    train_label = get_short_dataset_names(train_datasets) or "unknown train"
    valid_label = get_short_dataset_name(valid_dataset) or "unknown valid"
    test_label = get_short_dataset_name(test_dataset) or "unknown test"
    return f"train: {train_label} | valid: {valid_label} | test: {test_label}"


def _split_combo_options(df: pd.DataFrame):
    if df is None or df.empty:
        return [], {}

    labels = {}
    options = []
    for _, row in df.iterrows():
        combo_key = _split_combo_key_from_row(row)
        if not combo_key.replace("|", "").strip():
            continue
        if combo_key not in labels:
            labels[combo_key] = _split_combo_label(combo_key)
            options.append(combo_key)
    return options, labels


def _safe_selectbox_sync(key, options, default_value=None):
    """Ensure a selectbox key in session state is valid for the current options."""
    current = st.session_state.get(key)
    if current not in options:
        if default_value in options:
            st.session_state[key] = default_value
        elif options:
            st.session_state[key] = options[0]
        else:
            st.session_state[key] = None


def _split_segment_from_params(params: dict) -> str:
    """Return the split path segment implied by selected model metadata, if any."""
    if not params:
        return ""
    explicit = params.get("Split Segment")
    if _has_value(explicit):
        return str(explicit).strip()
    split_key = params.get("split_config_key")
    if _has_value(split_key):
        train_datasets, valid_dataset, test_dataset = (str(split_key).replace(";", ",").split("|") + ["", "", ""])[:3]
        return split_config_segment(train_datasets, valid_dataset, test_dataset)
    if _has_value(params.get("_split_config_in_path")) or _has_value(params.get("split_config_in_path")):
        return split_config_segment(
            _first_value(params.get("train_datasets"), params.get("Train Datasets"), default=""),
            _first_value(params.get("valid_dataset"), params.get("Valid Dataset"), default=""),
            _first_value(params.get("test_dataset"), params.get("Test Dataset"), default=""),
        )
    return ""


def build_args_from_sidebar(cursor, conn, is_admin, data_dir='./data'):
    """Build args namespace by constructing sidebar UI and gathering selections.
    
    This function handles all UI widget logic for parameter selection, model ranking,
    and state synchronization.
    
    Args:
        cursor: Database cursor for querying best_models_registry
        is_admin: Whether the current user is an admin
        data_dir: Root data directory path (default: './data')
        
    Returns:
        argparse.Namespace with model and inference parameters
    """
    # For non-admin users, hide all sidebar controls below Current Optimization
    if not is_admin:
        # Return minimal args for non-admin
        return argparse.Namespace(
            model_name='default',
            fgsm='0',
            n_calibration='0',
            n_neighbors=1,
            dloss='triplet',
            prototypes_to_use='class',
            n_positives='1',
            n_negatives='1',
            device='cpu',
            task='otite',
            classif_loss='triplet',
            path=os.path.join(data_dir, 'otite_ds_64'),
            valid_dataset='Banque_Viscaino_Chili_2020',
            dist_fct='euclidean',
            grad_cam_layer=7,
            grad_cam_alpha=0.55,
            shap_layer=4,
            proto_strategies=['mean'],
            new_size=64,
            bs=32,
            groupkfold=1,
            random_recs=0,
            seed=42,
            normalize='yes',
            train_datasets=DEFAULT_APP_TRAIN_DATASETS,
            test_dataset='Banque_Viscaino_Chili_2020',
            model_id=None,
            use_pretrained_encodings=True,
            use_trained_encoder=True,
            prototype_strategy='mean',
            prototype_components=1,
            best_classifier_config='1',
            learned_classifier_label='KNN k=1',
            log_path='',
        )
    
    active_task = st.session_state.get("production_task")
    selected_params = st.session_state.get('selected_model_params') or {}
    selected_task = _first_value(selected_params.get("Task"), selected_params.get("task"))
    if _has_value(active_task) and _has_value(selected_task) and str(selected_task) != str(active_task):
        selected_params = {}
        for key in [
            "selected_model_params",
            "selected_params_version",
            "selected_params_last_sync",
            "selected_model_log_path",
            "selected_model_selection_key",
            "selected_model_version",
            "sidebar_best_model_key",
            "sidebar_best_model_last_sync",
            "sidebar_classification_head_config",
            "sidebar_classification_head_model_key",
        ]:
            st.session_state.pop(key, None)
    selected_params_version = st.session_state.get('selected_params_version')
    last_synced_version = st.session_state.get('selected_params_last_sync')
    should_sync = bool(selected_params) and selected_params_version != last_synced_version
    if should_sync:
        st.session_state['selected_params_last_sync'] = selected_params_version

    def sync_value(key, value):
        if should_sync and value is not None:
            st.session_state[key] = value
    
    # ---- User selects paths ---- #
    with st.sidebar:
        st.header("Model Parameters")

        # ---- Predefine model_dir, model_name, dataset_segment for use in Quick Model Selection ---- #

        # Only create the task selectbox ONCE at the top of the sidebar
        task_root = "logs/best_models"
        task_list = _available_tasks()
        if not task_list:
            st.error("No tasks found in the best-model registry or active task directories.")
            st.stop()
        task_default = _first_value(selected_params.get("Task"), active_task)
        sync_value('task_selectbox', task_default)
        _safe_selectbox_sync('task_selectbox', task_list, task_default)
        task = st.selectbox("task", task_list, key="task_selectbox")
        if task and task != st.session_state.get("production_task"):
            st.session_state["production_task"] = task
            st.session_state["label_scheme"] = label_scheme_for_task(task)
            st.session_state["production_model"] = None
            for key in [
                "selected_model_params",
                "selected_params_version",
                "selected_params_last_sync",
                "selected_model_log_path",
                "selected_model_selection_key",
                "selected_model_version",
                "sidebar_best_model_key",
                "sidebar_best_model_last_sync",
                "sidebar_classification_head_config",
                "sidebar_classification_head_model_key",
                "optimized_k_value",
                "k_opt_current_selection",
                "model_number_map",
                "best_models_table",
                "all_task_models_table",
                "sidebar_dataset_last_key",
                "sidebar_split_combo_key",
            ]:
                st.session_state.pop(key, None)
            _preserve_active_page_for_sidebar_rerun()
            st.rerun()

        model_dir = os.path.join(task_root, task)
        registry_models = []
        try:
            registry_df = load_best_models_registry()
            if not registry_df.empty and {"task", "model_name"}.issubset(registry_df.columns):
                registry_models = sorted(
                    registry_df.loc[registry_df["task"].astype(str) == str(task), "model_name"]
                    .astype(str)
                    .dropna()
                    .unique()
                    .tolist()
                )
        except Exception:
            registry_models = []
        mirrored_models = (
            [name for name in _cached_listdir(model_dir) if not name.endswith('.csv')]
        )
        st.checkbox(
            "Enrich all model metrics (slow)",
            value=False,
            key="leaderboard_enrich_all_metrics",
            help="Off: show saved scores. On: recover every classifier-head cache and supplementary metric.",
        )
        progress_preview = _progress_manifest_model_rows(task)
        progress_models = (
            progress_preview.get("Model Name", pd.Series(dtype=object))
            .dropna().astype(str).str.strip().replace("", pd.NA).dropna().tolist()
            if not progress_preview.empty else []
        )
        model_name_list = sorted(dict.fromkeys(registry_models + mirrored_models + progress_models))
        if not model_name_list:
            st.error(f"No models found for task {task}.")
            st.stop()
        model_name_default = selected_params.get("Model Name")
        # Model and dataset are row-level provenance, not task-level filters.
        # Keep internal fallbacks so the rest of the legacy argument builder can
        # initialize before a row is selected, but do not ask the user to choose
        # them independently and risk an impossible model/path combination.
        model_name_list = [name for name in model_name_list if not any(name.endswith(ext) for ext in ['.json', '.csv', '.txt'])]
        model_name = (
            str(model_name_default)
            if model_name_default in model_name_list
            else model_name_list[0]
        )

        # Determine all dataset folders represented by the task.
        model_dataset_base = os.path.join(model_dir, model_name)
        physical_datasets = [d for d in _available_dataset_paths(data_dir) if d != 'otite_ds_-1']
        available_datasets = _best_model_registry_paths(task, "")
        available_datasets = [_canonical_dataset_path(d) for d in available_datasets]
        if not available_datasets:
            available_datasets = _cached_subdirs(model_dataset_base, 'otite_ds_')
        if not available_datasets:
            available_datasets = physical_datasets
        default_ds = _canonical_dataset_path(selected_params.get('Dataset'))
        selected_path = default_ds if default_ds in available_datasets else (
            available_datasets[0] if available_datasets else None
        )
        dataset_segment = selected_path if selected_path else 'otite_ds_64'
        st.session_state["sidebar_dataset_last_key"] = None
        st.session_state["sidebar_split_combo_key"] = None
        st.caption(
            "Task-wide view: all model names, repeats, and Support levels are shown together. "
            "Selecting a model row sets its saved dataset path automatically."
        )

        # ---- Model Selection from Leaderboard ---- #
        st.subheader("📋 Task Models & Support")
        try:
            model_rows, use_db_rank = _query_sidebar_registry_rows_cached(cursor)

            # Quick Model Selection is scoped by task + dataset below. Do not
            # discard completed trials from other Optuna-selected backbones;
            # the DB query above is likewise not restricted by this legacy
            # model-folder selector.
            _manifest_model_df = _progress_manifest_model_rows(task)
            _df = pd.DataFrame()
            if model_rows or not _manifest_model_df.empty:
                # Align columns with the database query.
                _cols = [
                    "Model ID", "Model Name", "NSize", "FGSM", "Prototypes", "NPos", "NNeg", "DLoss", "Dist_Fct",
                    "Classif_Loss", "N_Calibration", "Accuracy", "MCC", "Normalize", "N_Neighbors", "Log Path",
                    "Proto_Strat", "Proto_Comp", "train_datasets", "valid_dataset", "test_dataset", "split_config_key",
                    "Artifact ID", "Best Model Dir", "Source Run Path",
                ]
                if use_db_rank:
                    _cols = _cols[:16] + ["#"] + _cols[16:]
                if model_rows:
                    _df = pd.DataFrame(model_rows, columns=_cols)
                    if "Registry ID" not in _df.columns and "Model ID" in _df.columns:
                        _df["Registry ID"] = _df["Model ID"]
                    if "exp ID" not in _df.columns:
                        _df["exp ID"] = ""
                if not _manifest_model_df.empty:
                    for col in _cols:
                        if col not in _manifest_model_df.columns:
                            _manifest_model_df[col] = pd.NA
                    if _df.empty:
                        _df = _manifest_model_df.copy()
                    else:
                        for col in _manifest_model_df.columns:
                            if col not in _df.columns:
                                _df[col] = pd.NA
                        for col in _df.columns:
                            if col not in _manifest_model_df.columns:
                                _manifest_model_df[col] = pd.NA
            
            # Add toggle to choose data source
            data_source_option = st.radio(
                "Data Source",
                options=["Database + Manifest (done jobs only)", "Database + Log Tree (all jobs)"],
                key="sidebar_data_source_toggle",
                help="Choose which data source to use for model selection. 'Database + Manifest' shows only completed jobs, while 'Database + Log Tree' shows all available models."
            )
            previous_data_source_option = st.session_state.get("sidebar_data_source_last_key")
            if previous_data_source_option is not None and previous_data_source_option != data_source_option:
                selected_params = {}
                should_sync = False
                for key in [
                    "selected_model_params",
                    "selected_params_version",
                    "selected_params_last_sync",
                    "selected_model_log_path",
                    "selected_model_selection_key",
                    "selected_model_version",
                    "sidebar_best_model_key",
                    "sidebar_best_model_last_sync",
                    "sidebar_classification_head_config",
                    "sidebar_classification_head_model_key",
                    "sidebar_classification_head_n_aug",
                    "optimized_k_value",
                    "k_opt_current_selection",
                    "sidebar_split_combo_key",
                    "sidebar_split_combo_last_key",
                    "sidebar_split_combo_options",
                    "sidebar_split_combo_labels",
                    "top_models_filtered_selection_keys",
                ]:
                    st.session_state.pop(key, None)
                st.session_state["top_models_filters_active"] = False
            st.session_state["sidebar_data_source_last_key"] = data_source_option
            use_log_tree = "Log Tree" in data_source_option
            
            if use_log_tree:
                # Use database + log tree (same as Top Models table)
                # Load directly from leaderboard, skip local processing
                try:
                    from otitenet.app.pages.leaderboard import load_best_models_table
                    _df = load_best_models_table(
                        cursor,
                        task=task,
                        include_sidebar_split=False,
                        include_sidebar_dataset=False,
                    )
                    _df_from_leaderboard = True
                    if _df.empty:
                        st.info("No models found for this task in the log tree.")
                except Exception as e:
                    st.warning(f"Could not load from leaderboard ({e}), falling back to database+manifest")
                    _df = _append_manifest_model_rows(_df, _manifest_model_df)
                    _df_from_leaderboard = False
            else:
                # Use database + manifest (local processing)
                _df = _append_manifest_model_rows(_df, _manifest_model_df)
                _df["Artifact Dataset"] = _df.apply(
                    lambda row: _canonical_dataset_path(
                        extract_params_from_log_path(
                            _first_value(
                                row.get("Best Model Dir"),
                                row.get("Log Path"),
                                row.get("Source Run Path"),
                                default="",
                            )
                        ).get("Dataset", "")
                        or _first_value(
                            row.get("Artifact Dataset"),
                            row.get("Dataset"),
                            row.get("Combo Dataset"),
                            default="",
                        )
                    ),
                    axis=1,
                )
                _df["Dataset"] = _df["Artifact Dataset"]
                for idx, row in _df.iterrows():
                    split_config = get_model_split_config(row.get("Log Path"))
                    for col in ["train_datasets", "valid_dataset", "test_dataset", "split_config_key"]:
                        if col in _df.columns and (pd.isna(row.get(col)) or str(row.get(col)).strip() in {"", "None", "nan"}):
                            _df.at[idx, col] = split_config.get(col)
                    combo_key = _split_combo_key_from_row(_df.loc[idx])
                    inferred_dataset = _dataset_path_for_split_combo(combo_key, physical_datasets)
                    _df.at[idx, "Combo Dataset"] = inferred_dataset
                    _df.at[idx, "Dataset"] = _dataset_with_split_fallback(
                        row.get("Dataset"), inferred_dataset
                    )
                _df = attach_task_column(_df)
                _df = _prefer_source_artifact_paths(_df)
                _df = filter_models_df_by_task(_df, task)
                if _df.empty:
                    st.info("No best models found for this task.")
                _task_filtered_df = _df.copy()
                _manifest_filtered_df = _df[_df.apply(is_done_manifest_model_row, axis=1)].copy()
                if not _manifest_filtered_df.empty and len(_manifest_filtered_df) < len(_task_filtered_df):
                    st.caption(
                        "Some registry models are not present in the current done manifest; "
                        "showing all registry models so dataset-specific synced metrics remain available."
                    )
                _df = _task_filtered_df
                _df_from_leaderboard = False
                
            # The task is the browsing boundary. Split/path metadata remains on
            # every row for provenance and is applied only after a model row is
            # chosen; it is not a prerequisite filter.
            if not _df.empty:
                _df["_split_combo_key"] = _df.apply(_split_combo_key_from_row, axis=1)
                split_options = _unique_preserve_order(
                    [str(v) for v in _df["_split_combo_key"].tolist() if str(v).strip()]
                )
                st.session_state["sidebar_split_combo_options"] = split_options
                st.session_state["sidebar_split_combo_labels"] = {
                    key: _split_combo_label(key) for key in split_options
                }
                st.session_state["sidebar_split_combo_key"] = None
                st.session_state["sidebar_split_combo_last_key"] = None
                _df = _df.drop(columns=["_split_combo_key"])

            _group_cols = [
                "Artifact ID",
                "Model Name", "NSize", "FGSM", "Prototypes", "NPos", "NNeg",
                "DLoss", "Dist_Fct", "Classif_Loss", "N_Calibration", "Normalize", "N_Neighbors",
                "train_datasets", "valid_dataset", "test_dataset",
            ]
            _df = dedupe_model_rows(_df, _group_cols, sort_col="MCC")
            _df = _df.dropna(subset=["Log Path"])
            _df = _df[_df["Log Path"].astype(str) != ""]
            _df = _df.reset_index(drop=True)
            _df = attach_support_columns(_df)
            
            if not _df_from_leaderboard:
                # Attach split metrics so ranking can use the configured validation metric.
                for metric_column in ("Valid MCC", "Valid Accuracy", "Valid AUC"):
                    if metric_column not in _df.columns:
                        _df[metric_column] = pd.NA
                for idx, row in _df.iterrows():
                    if pd.notna(pd.to_numeric(
                        pd.Series([row.get("Valid MCC")]), errors="coerce"
                    ).iloc[0]):
                        continue
                    split_metrics = get_split_mcc_metrics(row.get("Log Path"))
                    if split_metrics:
                        _df.at[idx, "Valid MCC"] = split_metrics.get('valid_mcc', pd.NA)
                        _df.at[idx, "Valid Accuracy"] = split_metrics.get('valid_accuracy', pd.NA)
                        _df.at[idx, "Valid AUC"] = split_metrics.get('valid_auc', pd.NA)

            if "#" in _df.columns and "Registry Rank" not in _df.columns:
                _df["Registry Rank"] = _df["#"]

            from otitenet.app.services.repeat_recommendations import rank_models
            _df = rank_models(_df)

            # Sort by validation MCC first (fallback to MCC), keeping the registry
            # rank as the displayed model number when available.
            valid_sort = pd.to_numeric(_df.get("Valid MCC"), errors="coerce")
            mcc_sort = pd.to_numeric(_df.get("MCC"), errors="coerce")
            _df = _df.assign(
                _valid_sort=valid_sort.fillna(float('-inf')),
                _mcc_sort=mcc_sort.fillna(float('-inf')),
            )
            _df = _df.sort_values(["_valid_sort", "_mcc_sort"], ascending=[False, False]).reset_index(drop=True)
            _df = _df.drop(columns=["_valid_sort", "_mcc_sort"])

            if "Registry Rank" in _df.columns and pd.to_numeric(_df["Registry Rank"], errors="coerce").notna().any():
                _df["#"] = _df["Registry Rank"]
                missing_rank = pd.to_numeric(_df["#"], errors="coerce").isna()
                if missing_rank.any():
                    used_ranks = pd.to_numeric(_df.loc[~missing_rank, "#"], errors="coerce").dropna()
                    next_rank = int(used_ranks.max()) + 1 if not used_ranks.empty else 1
                    _df.loc[missing_rank, "#"] = list(range(next_rank, next_rank + int(missing_rank.sum())))
            else:
                _df["#"] = range(1, len(_df) + 1)
            _df = assign_stable_model_ids(_df)
            cols = ["#"] + [col for col in _df.columns if col != "#"]
            _df = _df[cols]

            inventory_columns = [
                column for column in (
                    "#", "Model ID", "Model Name", "Support", "Repeat",
                    "Inference Train Samples", "N_Calibration", "Repeat Count", "Repeat SD", "Valid MCC", "Valid AUC",
                ) if column in _df.columns
            ]
            st.caption(
                f"{len(_df)} selectable model artifact(s) across all model names and Support levels."
            )
            if inventory_columns:
                st.dataframe(
                    _df[inventory_columns],
                    use_container_width=True,
                    hide_index=True,
                    height=min(420, 38 + 35 * min(len(_df), 10)),
                )

            key_to_row = {}
            key_to_label = {}
            model_number_map = {}
            for _, r in _df.iterrows():
                rd = r.to_dict()
                selection_key = _make_model_selection_key(rd)
                model_id = rd.get("Model ID")
                if selection_key in key_to_row:
                    continue
                key_to_row[selection_key] = rd
                model_num = rd.get("#", "?")
                model_number_map[selection_key] = model_num
                model_label = str(_first_value(rd.get("Model Name"), default="model"))
                support_label = str(_first_value(rd.get("Support"), default="")).strip()
                repeat_value = rd.get("Repeat")
                repeat_label = ""
                try:
                    if repeat_value is not None and not pd.isna(repeat_value):
                        repeat_label = f"R{int(float(repeat_value))}"
                except Exception:
                    pass
                details = [model_label]
                if support_label:
                    details.append(f"Support {support_label}")
                if repeat_label:
                    details.append(repeat_label)
                key_to_label[selection_key] = f"#{model_num} · " + " · ".join(details)
            st.session_state['model_number_map'] = model_number_map
            st.session_state['best_models_table'] = _df.copy()
            st.session_state['best_models_table_metric'] = get_model_order_metric()
            # Keep a task-wide ranking source for the legacy parameter dropdowns below.
            # Values are ordered by the best validation MCC they achieved at any support fraction.
            st.session_state['sidebar_parameter_rank_source'] = _df.copy()

            # Auto-apply the top-ranked model so defaults come from Quick Model Selection
            if not selected_params and len(_df) > 0:
                try:
                    best_row = _df.iloc[0].to_dict()
                    parse_path = _first_value(best_row.get("Best Model Dir"), best_row.get("Log Path"))
                    compatible_dataset = best_row.get("Dataset")
                    best_row.update(extract_params_from_log_path(parse_path))
                    if _has_value(compatible_dataset):
                        best_row["Dataset"] = compatible_dataset
                    best_row = _validate_and_resolve_dataset(best_row, data_dir)
                    best_row["Task"] = _first_value(best_row.get("Task"), active_task)
                    if "N_Neighbors" in best_row:
                        best_row["n_neighbors"] = best_row["N_Neighbors"]
                    if "NSize" in best_row:
                        best_row["new_size"] = best_row["NSize"]
                    if "Dist_Fct" in best_row:
                        best_row["dist_fct"] = best_row["Dist_Fct"]
                    if "Classif_Loss" in best_row:
                        best_row["classif_loss"] = best_row["Classif_Loss"]
                    best_row["model_id"] = best_row.get("Registry ID")

                    best_key = _make_model_selection_key(best_row)
                    best_row = _apply_head_metadata_to_model_dict(best_row, best_row, best_key)
                    selected_params = best_row
                    st.session_state.selected_model_params = best_row
                    st.session_state.selected_params_version = st.session_state.get('selected_params_version', 0) + 1
                    st.session_state.selected_model_log_path = best_row.get('Log Path')
                    st.session_state.selected_model_selection_key = best_key
                    st.session_state.selected_model_version = st.session_state.get('selected_model_version', 0) + 1
                    st.session_state.sidebar_best_model_key = best_key
                    should_sync = True
                    # Classification head widget renders after model selectbox
                except Exception as auto_exc:
                    st.warning(f"Could not auto-apply best model: {auto_exc}")

            for selection, model_row in key_to_row.items():
                if model_row.get('Repeat Count', 1) > 1:
                    key_to_label[selection] += f" | all {int(model_row['Repeat Count'])} repeats; validation mean"
            sidebar_options = _unique_preserve_order(list(key_to_row.keys()))
            
            try:
                clear_completed()
                active_metric = get_model_order_metric()
                for prefetch_key in sidebar_options[:5]:
                    row_for_prefetch = key_to_row.get(prefetch_key)
                    if row_for_prefetch:
                        _prefetch_classification_heads(prefetch_key, row_for_prefetch, active_metric)
            except Exception:
                pass

            # Sync this widget to the canonical selection (log_path)
            canonical_key = st.session_state.get('selected_model_selection_key')
            if canonical_key and canonical_key in sidebar_options:
                last = st.session_state.get('sidebar_best_model_last_sync')
                ver = st.session_state.get('selected_model_version')
                if ver is not None and ver != last:
                    st.session_state['sidebar_best_model_key'] = canonical_key
                    st.session_state['sidebar_best_model_last_sync'] = ver

            # Ensure the selectbox value is valid before rendering to avoid "not in iterable" errors.
            current_sidebar_key = st.session_state.get('sidebar_best_model_key')
            if current_sidebar_key not in sidebar_options:
                st.session_state['sidebar_best_model_key'] = sidebar_options[0] if sidebar_options else None

            selected_key = st.selectbox(
                "Model to use for inference / head work:",
                options=sidebar_options,
                format_func=lambda k: key_to_label.get(k, str(k)),
                index=0,
                key="sidebar_best_model_key",
            )

            if selected_key and selected_key in key_to_row:
                try:
                    _render_classification_head_selector(key_to_row[selected_key], selected_key)
                except Exception as clf_exc:
                    st.warning(f"Could not load classification heads: {clf_exc}")

            if selected_key and st.button("✅ Apply Selected Model", key="apply_sidebar_model"):
                rd = key_to_row.get(selected_key)
                if rd:
                    model_dict = {
                        '#': rd.get('#'),
                        'model_number': rd.get('#'),
                        'Model ID': rd.get('Model ID'),
                        'Registry ID': rd.get('Registry ID'),
                        'model_id': rd.get('Registry ID'),
                        'exp ID': rd.get('exp ID'),
                        'Model Name': rd.get('Model Name'),
                        'NSize': rd.get('NSize'),
                        'FGSM': rd.get('FGSM'),
                        'Prototypes': rd.get('Prototypes'),
                        'NPos': rd.get('NPos'),
                        'NNeg': rd.get('NNeg'),
                        'DLoss': rd.get('DLoss'),
                        'Dist_Fct': rd.get('Dist_Fct'),
                        'Classif_Loss': rd.get('Classif_Loss'),
                        'N_Calibration': rd.get('N_Calibration'),
                        'n_cal': rd.get('n_cal', rd.get('N_Calibration')),
                        'Accuracy': rd.get('Accuracy'),
                        'MCC': rd.get('MCC'),
                        'Normalize': rd.get('Normalize'),
                        'N_Neighbors': rd.get('N_Neighbors'),
                        'prototype_strategy': rd.get('Proto_Strat'),
                        'prototype_components': rd.get('Proto_Comp'),
                        'train_datasets': rd.get('train_datasets'),
                        'valid_dataset': rd.get('valid_dataset'),
                        'test_dataset': rd.get('test_dataset'),
                        'split_config_key': rd.get('split_config_key'),
                        'Dataset': rd.get('Dataset'),
                        'Artifact Dataset': rd.get('Artifact Dataset'),
                        'Combo Dataset': rd.get('Combo Dataset'),
                        'Log Path': rd.get('Log Path'),
                        'Artifact Log Path': rd.get('Artifact Log Path'),
                        'Best Model Dir': rd.get('Best Model Dir'),
                        'Source Run Path': rd.get('Source Run Path'),
                        'Artifact ID': rd.get('Artifact ID'),
                    }
                    parse_path = _first_value(model_dict.get("Best Model Dir"), model_dict.get("Log Path"))
                    compatible_dataset = model_dict.get("Dataset")
                    model_dict.update(extract_params_from_log_path(parse_path))
                    if _has_value(compatible_dataset):
                        model_dict["Dataset"] = compatible_dataset
                    model_dict = _validate_and_resolve_dataset(model_dict, data_dir)
                    model_dict["Task"] = _first_value(model_dict.get("Task"), active_task)
                    if "N_Neighbors" in model_dict:
                        model_dict["n_neighbors"] = model_dict["N_Neighbors"]
                    if "NSize" in model_dict:
                        model_dict["new_size"] = model_dict["NSize"]
                    if "Dist_Fct" in model_dict:
                        model_dict["dist_fct"] = model_dict["Dist_Fct"]
                        model_dict = _set_distance_aliases(model_dict, model_dict["Dist_Fct"])
                    if "Classif_Loss" in model_dict:
                        model_dict["classif_loss"] = model_dict["Classif_Loss"]

                    model_dict = _apply_head_metadata_to_model_dict(model_dict, rd, selected_key)
                    st.session_state.selected_model_params = model_dict
                    st.session_state.selected_params_version = st.session_state.get('selected_params_version', 0) + 1
                    st.session_state.selected_model_log_path = model_dict.get('Log Path')
                    st.session_state.selected_model_selection_key = selected_key
                    st.session_state.selected_model_version = st.session_state.get('selected_model_version', 0) + 1
                    if model_dict.get('best_classifier_config') is not None:
                        st.session_state['sidebar_classification_head_model_key'] = selected_key
                        st.session_state['sidebar_classification_head_config'] = str(model_dict.get('best_classifier_config'))
                        st.session_state['optimized_k_value'] = str(model_dict.get('best_classifier_config'))
                        st.session_state['learned_classifier_label'] = model_dict.get('learned_classifier_label')
                    if model_dict.get('Head N Aug') is not None:
                        st.session_state['sidebar_classification_head_n_aug'] = model_dict.get('Head N Aug')

                    # The dataset path is provenance on the selected model row;
                    # it is no longer a separate user-facing browsing choice.
                    st.session_state.pop('dataset_selectbox', None)
                    try:
                        if _has_value(model_dict.get('Task')):
                            st.session_state['production_task'] = model_dict['Task']
                    except Exception:
                        pass
                    try:
                        if model_dict.get('new_size') is not None:
                            st.session_state['new_size_input'] = int(float(model_dict['new_size']))
                    except Exception:
                        pass
                    try:
                        if model_dict.get('n_neighbors') is not None:
                            st.session_state['n_neighbors_input'] = int(float(model_dict['n_neighbors']))
                    except Exception:
                        pass
                    try:
                        if _has_value(model_dict.get('Dist_Fct')):
                            st.session_state['dist_fct_selectbox'] = str(model_dict.get('Dist_Fct')).strip().lower()
                    except Exception:
                        pass
                    # Other selectors (best-effort; choose_dataset etc. will validate on rerun)
                    for key_name, dict_key in [
                        ('fgsm_selectbox', 'FGSM'),
                        ('n_calibration_selectbox', 'N_Calibration'),
                        ('classif_loss_selectbox', 'Classif_Loss'),
                        ('dloss_selectbox', 'DLoss'),
                        ('prototypes_selectbox', 'Prototypes'),
                        ('npos_selectbox', 'NPos'),
                        ('nneg_selectbox', 'NNeg'),
                    ]:
                        try:
                            v = model_dict.get(dict_key)
                            if v is not None:
                                st.session_state[key_name] = v
                        except Exception:
                            pass
                    try:
                        normalize_value = model_dict.get('Normalize')
                        if _has_value(normalize_value) and str(normalize_value) in ['yes', 'no', 'per_image', 'imagenet']:
                            st.session_state['normalize_input'] = normalize_value
                    except Exception:
                        pass
                    st.success(f"✅ Applied: {model_dict.get('Model Name')}")
                    _preserve_active_page_for_sidebar_rerun()
                    st.rerun()

            # Admin: Production model control (outside the Apply button so it persists)
            if is_admin and selected_key:
                st.divider()
                rd = key_to_row.get(selected_key)
                if rd:
                    if st.button("🚀 Set as Production Model", key="set_production_model"):
                        production_task = _first_value(active_task, rd.get("Task"), default="notNormal")
                        model_dict = {
                            'label_task': production_task,
                            'label_scheme': label_scheme_for_task(production_task),
                            'Model ID': rd.get('Model ID'),
                            'Registry ID': rd.get('Registry ID'),
                            'model_id': rd.get('Registry ID'),
                            'exp ID': rd.get('exp ID'),
                            'Model Name': rd.get('Model Name'),
                            'NSize': rd.get('NSize'),
                            'FGSM': rd.get('FGSM'),
                            'Prototypes': rd.get('Prototypes'),
                            'NPos': rd.get('NPos'),
                            'NNeg': rd.get('NNeg'),
                            'DLoss': rd.get('DLoss'),
                            'Dist_Fct': rd.get('Dist_Fct'),
                            'Classif_Loss': rd.get('Classif_Loss'),
                            'N_Calibration': rd.get('N_Calibration'),
                        'n_cal': rd.get('n_cal', rd.get('N_Calibration')),
                            'Accuracy': rd.get('Accuracy'),
                            'MCC': rd.get('MCC'),
                            'Normalize': rd.get('Normalize'),
                            'N_Neighbors': rd.get('N_Neighbors'),
                            'prototype_strategy': rd.get('Proto_Strat'),
                            'prototype_components': rd.get('Proto_Comp'),
                            'train_datasets': rd.get('train_datasets'),
                            'valid_dataset': rd.get('valid_dataset'),
                            'test_dataset': rd.get('test_dataset'),
                            'split_config_key': rd.get('split_config_key'),
                            'Dataset': rd.get('Dataset'),
                            'Artifact Dataset': rd.get('Artifact Dataset'),
                            'Combo Dataset': rd.get('Combo Dataset'),
                            'Log Path': _first_value(
                                rd.get('Log Path'),
                                rd.get('Artifact Log Path'),
                                rd.get('Best Model Dir'),
                                rd.get('Source Run Path'),
                            ),
                            'Artifact Log Path': rd.get('Artifact Log Path'),
                            'Best Model Dir': rd.get('Best Model Dir'),
                            'Source Run Path': rd.get('Source Run Path'),
                            'Artifact ID': rd.get('Artifact ID'),
                            'model_number': st.session_state.model_number_map.get(selected_key, '?'),
                        }
                        model_dict = _apply_head_metadata_to_model_dict(model_dict, rd, selected_key)

                        # Allow any head to be set as production model; deployment script enforces restriction
                        set_by_email = st.session_state.get('user_email', 'unknown')
                        runtime_dist_fct = str(
                            st.session_state.get(
                                'dist_fct_selectbox',
                                _first_value(model_dict.get('dist_fct'), model_dict.get('Dist_Fct'), default='euclidean'),
                            )
                        ).strip().lower()
                        if runtime_dist_fct not in {'euclidean', 'cosine'}:
                            runtime_dist_fct = str(_first_value(model_dict.get('dist_fct'), model_dict.get('Dist_Fct'), default='euclidean')).strip().lower()
                        model_dict = _set_distance_aliases(model_dict, runtime_dist_fct)

                        runtime_args = argparse.Namespace(
                            dist_fct=runtime_dist_fct,
                            dist_metric=runtime_dist_fct,
                        )
                        saved_model = set_production_model(
                            model_dict,
                            cursor=cursor,
                            conn=conn,
                            task=production_task,
                            label_scheme=label_scheme_for_task(production_task),
                            args=runtime_args,
                        )
                        if saved_model:
                            st.session_state['production_model'] = saved_model
                            st.session_state['production_model_cache_task'] = production_task
                            st.session_state['production_model_cache_ts'] = 0.0
                            st.session_state['new_analysis_model_source'] = "Production model"
                            st.success("✅ Model set as production model for this labeling scenario")
                        else:
                            st.error("❌ Failed to save production model to database")
                    
                    # Show current production model
                    if 'production_model' in st.session_state:
                        prod = st.session_state['production_model']
                        prod_head = (
                            _first_value(
                                prod.get('Head'),
                                prod.get('head_name'),
                                prod.get('learned_classifier_label'),
                            )
                            or format_classifier_config(
                                _first_value(
                                    prod.get('Head Config'),
                                    prod.get('head_config'),
                                    prod.get('classification_head_config'),
                                    prod.get('best_classifier_config'),
                                )
                            )
                        )
                        if not _has_value(prod_head):
                            prod_head = 'head not stored yet'
                        prod_n_aug = _resolve_production_head_n_aug(prod)
                        n_aug_suffix = ""
                        if prod_n_aug is not None and str(prod_n_aug).strip() not in {"", "None", "nan", "—"}:
                            n_aug_suffix = f" / n_aug={prod_n_aug}"
                        st.info(f"🎯 **Current Production Model:** {prod.get('Model Name')} (#{prod.get('model_number', '?')}) - {prod_head}{n_aug_suffix}")
                    else:
                        st.warning("⚠️ No production model set")
        except Exception as e:
            st.warning(f"Could not load models: {e}")

        # A task-wide row selection owns the concrete model and dataset path.
        # Rebind the legacy argument-builder locals after auto-selection or a
        # previous Apply action so downstream inference loads the chosen row.
        selected_model_name = _first_value(
            selected_params.get("Model Name"), selected_params.get("model_name")
        )
        if _has_value(selected_model_name):
            model_name = str(selected_model_name)
        selected_dataset = _canonical_dataset_path(
            _first_value(
                selected_params.get("Dataset"),
                selected_params.get("Artifact Dataset"),
                selected_params.get("Combo Dataset"),
            )
        )
        if selected_dataset:
            selected_path = selected_dataset
            dataset_segment = selected_dataset
        model_dataset_base = os.path.join(model_dir, model_name, dataset_segment)

        st.divider()

        # nsize selectbox is rendered after dataset + split selection (see below)

        # ---- Build model_dataset_dir: task/model/dataset/[split]/nsize{N} ---- #
        # Only hashed split_* values are physical folders. Plain split_config_key values
        # are metadata filters and must not be appended to artifact paths.
        sidebar_split_key = st.session_state.get("sidebar_split_combo_key")
        physical_split_key = sidebar_split_key if str(sidebar_split_key or "").startswith("split_") else None
        if physical_split_key:
            model_dataset_dir = os.path.join(model_dir, model_name, dataset_segment, physical_split_key)
            split_segment = physical_split_key
        else:
            # Fallback: use first available split subfolder if present
            dataset_base = os.path.join(model_dir, model_name, dataset_segment)
            split_folders = _cached_subdirs(dataset_base, "split_")
            if split_folders:
                model_dataset_dir = os.path.join(dataset_base, split_folders[0])
                split_segment = split_folders[0]
            else:
                model_dataset_dir = dataset_base
                split_segment = None

        # ---- nsize selectbox: scan filesystem for available nsize dirs ---- #
        available_nsize_dirs = _cached_subdirs(model_dataset_dir, 'nsize')
        available_sizes = []
        for d in available_nsize_dirs:
            try:
                available_sizes.append(int(d[len('nsize'):]))
            except ValueError:
                pass
        available_sizes = sorted(available_sizes)

        if available_sizes:
            # Default from DB / selected params; fallback to first available
            nsize_default = _first_value(selected_params.get('new_size'), selected_params.get('NSize'))
            try:
                nsize_default = int(nsize_default) if nsize_default is not None else None
            except (TypeError, ValueError):
                nsize_default = None
            if nsize_default not in available_sizes:
                nsize_default = available_sizes[0]
            sync_value('nsize_selectbox', nsize_default)
            _safe_selectbox_sync('nsize_selectbox', available_sizes, nsize_default)
            new_size = st.selectbox("new_size (nsize)", available_sizes, key="nsize_selectbox")
        else:
            nsize_default = _first_value(selected_params.get('new_size'), selected_params.get('NSize'))
            try:
                new_size = int(nsize_default) if nsize_default is not None else _infer_new_size_from_dataset_path(selected_path)
            except (TypeError, ValueError):
                new_size = _infer_new_size_from_dataset_path(selected_path)
            st.caption(f"No nsize mirror folders found; using registry new_size={new_size}")

        # Navigate into nsize dir
        nsize_subdir = os.path.join(model_dataset_dir, f"nsize{new_size}")
        if os.path.isdir(nsize_subdir):
            model_dataset_dir = nsize_subdir

        # ---- FGSM selection ---- #
        # Look for fgsm* directories under model_dataset_dir (now inside nsize dir)
        possible_fgsm = _cached_subdirs(model_dataset_dir, 'fgsm')
        if possible_fgsm:
            fgsm_list = possible_fgsm
        else:
            fgsm_list = [str(_first_value(selected_params.get("FGSM"), selected_params.get("fgsm"), default="0"))]
            st.caption("No FGSM mirror folders found; using registry value.")
        _rank_df = st.session_state.get('sidebar_parameter_rank_source')
        fgsm_list = _order_sidebar_options_by_best_valid(fgsm_list, _rank_df, 'FGSM', prefix='fgsm')

        fgsm_default = selected_params.get("FGSM")
        sync_value('fgsm_selectbox', fgsm_default)
        _safe_selectbox_sync('fgsm_selectbox', fgsm_list, fgsm_default)
        fgsm = st.selectbox("fgsm", fgsm_list, key="fgsm_selectbox")

        n_cal_dir = os.path.join(model_dataset_dir, fgsm)
        n_calibration_list = _cached_subdirs(n_cal_dir)
        if not n_calibration_list:
            n_calibration_list = [str(_first_value(selected_params.get("n_cal"), selected_params.get("N_Calibration"), selected_params.get("n_calibration"), default="0"))]
            st.caption("No calibration mirror folders found; using registry value.")
        n_calibration_list = _order_sidebar_options_by_best_valid(n_calibration_list, _rank_df, 'N_Calibration', prefix='ncal')
        n_calibration_default = _first_value(selected_params.get("n_cal"), selected_params.get("N_Calibration"))
        sync_value('n_calibration_selectbox', n_calibration_default)
        _safe_selectbox_sync('n_calibration_selectbox', n_calibration_list, n_calibration_default)
        n_calibration = st.selectbox("n_calibration", n_calibration_list, key="n_calibration_selectbox")

        classif_dir = os.path.join(n_cal_dir, n_calibration)
        classif_loss_list = _cached_subdirs(classif_dir)
        if not classif_loss_list:
            classif_loss_list = [str(_first_value(selected_params.get("classif_loss"), selected_params.get("Classif_Loss"), default="triplet"))]
            st.caption("No classif_loss mirror folders found; using registry value.")
        classif_loss_list = _order_sidebar_options_by_best_valid(classif_loss_list, _rank_df, 'Classif_Loss')
        classif_loss_default = _first_value(selected_params.get("classif_loss"), selected_params.get("Classif_Loss"))
        sync_value('classif_loss_selectbox', classif_loss_default)
        _safe_selectbox_sync('classif_loss_selectbox', classif_loss_list, classif_loss_default)
        classif_loss = st.selectbox("classif_loss", classif_loss_list, key="classif_loss_selectbox")

        dloss_dir = os.path.join(classif_dir, classif_loss)
        dloss_list = _cached_subdirs(dloss_dir)
        if not dloss_list:
            dloss_list = [str(_first_value(selected_params.get("DLoss"), selected_params.get("dloss"), default="triplet"))]
            st.caption("No dloss mirror folders found; using registry value.")
        dloss_list = _order_sidebar_options_by_best_valid(dloss_list, _rank_df, 'DLoss')
        dloss_default = selected_params.get("DLoss")
        sync_value('dloss_selectbox', dloss_default)
        _safe_selectbox_sync('dloss_selectbox', dloss_list, dloss_default)
        dloss = st.selectbox("dloss", dloss_list, key="dloss_selectbox")

        proto_dir = os.path.join(dloss_dir, dloss)
        prototypes_list = _cached_subdirs(proto_dir)
        if not prototypes_list:
            prototypes_list = [str(_first_value(selected_params.get("Prototypes"), selected_params.get("prototypes_to_use"), default="class"))]
            st.caption("No prototype mirror folders found; using registry value.")
        prototypes_list = _order_sidebar_options_by_best_valid(prototypes_list, _rank_df, 'Prototypes', prefix='prototypes_')

        prototypes_default = selected_params.get("Prototypes")

        if prototypes_default is not None:
            prototypes_default = str(prototypes_default)

            if prototypes_default not in prototypes_list:
                prefixed = f"prototypes_{prototypes_default}"
                if prefixed in prototypes_list:
                    prototypes_default = prefixed

        sync_value('prototypes_selectbox', prototypes_default)
        _safe_selectbox_sync('prototypes_selectbox', prototypes_list, prototypes_default)
        prototypes_to_use = st.selectbox("prototypes_to_use", prototypes_list, key="prototypes_selectbox")
        # Prototype classification strategies
        st.markdown("**Prototype Strategies**")
        proto_strategies = st.multiselect(
            "Use prototype classification with strategies:",
            options=['mean', 'kmeans', 'gmm'],
            default=['mean', 'kmeans', 'gmm'],
            key='proto_strategies_checkbox',
            help="Select strategies to compute prototype-based predictions. Empty = KNN only."
        )

        npos_dir = os.path.join(proto_dir, prototypes_to_use)
        n_positives_list = _cached_subdirs(npos_dir)
        if not n_positives_list:
            n_positives_list = [str(_first_value(selected_params.get("NPos"), selected_params.get("n_positives"), default="1"))]
            st.caption("No npos mirror folders found; using registry value.")
        n_positives_list = _order_sidebar_options_by_best_valid(n_positives_list, _rank_df, 'NPos', prefix='npos')
        npos_default = str(selected_params.get("NPos")) if selected_params.get("NPos") is not None else None
        sync_value('npos_selectbox', npos_default)
        _safe_selectbox_sync('npos_selectbox', n_positives_list, npos_default)
        n_positives = st.selectbox('npos', n_positives_list, key="npos_selectbox")

        nneg_dir = os.path.join(npos_dir, n_positives)
        n_negatives_list = _cached_subdirs(nneg_dir)
        if not n_negatives_list:
            n_negatives_list = [str(_first_value(selected_params.get("NNeg"), selected_params.get("n_negatives"), default="1"))]
            st.caption("No nneg mirror folders found; using registry value.")
        n_negatives_list = _order_sidebar_options_by_best_valid(n_negatives_list, _rank_df, 'NNeg', prefix='nneg')
        nneg_default = str(selected_params.get("NNeg")) if selected_params.get("NNeg") is not None else None
        sync_value('nneg_selectbox', nneg_default)
        _safe_selectbox_sync('nneg_selectbox', n_negatives_list, nneg_default)
        n_negatives = st.selectbox('nneg', n_negatives_list, key="nneg_selectbox")

        n_neighbors_default = selected_params.get("n_neighbors")
        if should_sync and n_neighbors_default is not None:
            try:
                st.session_state['n_neighbors_input'] = int(n_neighbors_default)
            except (TypeError, ValueError):
                st.session_state['n_neighbors_input'] = 1
        n_neighbors_default_value = st.session_state.get('n_neighbors_input', 1)
        n_neighbors = st.number_input("n_neighbors", value=int(n_neighbors_default_value), step=1, key="n_neighbors_input")

        normalize_options = ['yes', 'no', 'per_image', 'imagenet']
        normalize_default = selected_params.get("Normalize", "yes")
        if should_sync and normalize_default is not None:
            st.session_state['normalize_input'] = normalize_default
        _safe_selectbox_sync('normalize_input', normalize_options, normalize_default)
        normalize = st.selectbox("normalize", normalize_options, key="normalize_input")

        device = st.selectbox("device", ['cpu', 'cuda'], index=1, key="device_selectbox")
        valid_dataset_default = selected_params.get('valid_dataset', '')
        if should_sync and valid_dataset_default is not None:
            st.session_state['valid_dataset_input'] = valid_dataset_default
        valid_dataset = st.text_input("valid_dataset", value=st.session_state.get('valid_dataset_input', valid_dataset_default), key="valid_dataset_input")
        train_datasets_default = selected_params.get('train_datasets', DEFAULT_APP_TRAIN_DATASETS)
        if should_sync and train_datasets_default is not None:
            st.session_state['train_datasets_input'] = str(train_datasets_default)
        train_datasets = st.text_input(
            "train_datasets",
            value=st.session_state.get('train_datasets_input', str(train_datasets_default or "")),
            key="train_datasets_input",
            disabled=True,
            help="Loaded from the selected task model and its saved dataset provenance.",
        )
        test_dataset_default = selected_params.get('test_dataset', valid_dataset)
        if should_sync and test_dataset_default is not None:
            st.session_state['test_dataset_input'] = str(test_dataset_default)
        test_dataset = st.text_input(
            "test_dataset",
            value=st.session_state.get('test_dataset_input', str(test_dataset_default or "")),
            key="test_dataset_input",
            disabled=True,
            help="Loaded from the selected task model and its saved dataset provenance.",
        )
        dist_fct_options = ['euclidean', 'cosine']
        dist_fct_default = str(_first_value(selected_params.get('dist_fct'), selected_params.get('Dist_Fct'), default='euclidean')).strip().lower()
        if dist_fct_default not in dist_fct_options:
            dist_fct_default = 'euclidean'

        # If Streamlit has a stale value for this widget, it can crash with
        # "<value> is not in iterable" during serialization. Repair it before rendering.
        current_dist_fct = st.session_state.get('dist_fct_selectbox')
        if current_dist_fct is not None:
            current_dist_fct = str(current_dist_fct).strip().lower()
        if current_dist_fct not in dist_fct_options:
            st.session_state['dist_fct_selectbox'] = dist_fct_default

        if should_sync and dist_fct_default is not None:
            st.session_state['dist_fct_selectbox'] = dist_fct_default

        dist_fct = st.selectbox(
            "dist_fct",
            dist_fct_options,
            index=dist_fct_options.index(st.session_state['dist_fct_selectbox']),
            key="dist_fct_selectbox",
        )

        # Explanation parameters are fixed here to avoid cluttering the sidebar UI.
        grad_cam_layer = int(st.session_state.get('grad_cam_layer', 7))
        grad_cam_alpha = float(st.session_state.get('grad_cam_alpha', 0.55))
        shap_layer = int(st.session_state.get('shap_layer', 4))

        st.session_state['grad_cam_layer'] = grad_cam_layer
        st.session_state['grad_cam_alpha'] = grad_cam_alpha
        st.session_state['shap_layer'] = shap_layer

    # ---- Build args Namespace ---- #
    # Build the correct path including the split subfolder if present
    sidebar_split_key = st.session_state.get("sidebar_split_combo_key")
    if selected_path:
        if str(sidebar_split_key or "").startswith("split_"):
            path_with_split = os.path.join(data_dir, selected_path, sidebar_split_key)
        else:
            path_with_split = os.path.join(data_dir, selected_path)
    else:
        path_with_split = None

    args = argparse.Namespace(
        model_name=model_name,
        fgsm=fgsm,
        n_calibration=n_calibration,
        n_neighbors=n_neighbors,
        dloss=dloss,
        prototypes_to_use=prototypes_to_use,
        n_positives=n_positives,
        n_negatives=n_negatives,
        device=device,
        task=task,
        classif_loss=classif_loss,
        path=path_with_split,
        valid_dataset=valid_dataset,
        dist_fct=dist_fct,
        grad_cam_layer=grad_cam_layer,
        grad_cam_alpha=grad_cam_alpha,
        shap_layer=shap_layer,
        proto_strategies=proto_strategies
    )

    # Fixed parameters (TODO: Remove these later)
    args.new_size = new_size
    args.bs = 32
    args.groupkfold = 1
    args.random_recs = 0
    args.seed = 42
    args.normalize = normalize
    args.train_datasets = str(_first_value(train_datasets, selected_params.get('train_datasets', DEFAULT_APP_TRAIN_DATASETS), default=DEFAULT_APP_TRAIN_DATASETS))
    args.test_dataset = str(_first_value(test_dataset, selected_params.get('test_dataset', valid_dataset), default=valid_dataset))
    args.split_config_in_path = _has_value(
        _first_value(
            selected_params.get('_split_config_in_path'),
            selected_params.get('Split Segment'),
            selected_params.get('split_config_key'),
        )
    )
    args._split_config_in_path = args.split_config_in_path
    args.model_id = _first_value(selected_params.get('model_id'), selected_params.get('Registry ID'))
    args.log_path = _first_value(
        selected_params.get('Artifact Log Path'),
        selected_params.get('Best Model Dir'),
        selected_params.get('Source Run Path'),
        selected_params.get('Log Path'),
        selected_params.get('log_path'),
        st.session_state.get('selected_model_log_path'),
        default='',
    )
    args.use_pretrained_encodings = bool(st.session_state.get('use_saved_encodings_tab1', True))
    args.use_trained_encoder = args.use_pretrained_encodings
    args.siamese_inference = str(_first_value(selected_params.get("siamese_inference"), default="knn"))

    args.prototype_strategy = str(_first_value(
        selected_params.get('Proto_Strat'),
        selected_params.get('prototype_strategy'),
        default='mean',
    ))
    try:
        args.prototype_components = int(_first_value(
            selected_params.get('Proto_Comp'),
            selected_params.get('prototype_components'),
            default=1,
        ))
    except (TypeError, ValueError):
        args.prototype_components = 1

    selected_head_model_key = st.session_state.get("sidebar_classification_head_model_key")
    current_model_key = st.session_state.get("selected_model_selection_key")
    selected_head = None
    if selected_head_model_key and current_model_key and selected_head_model_key == current_model_key:
        selected_head = st.session_state.get("sidebar_classification_head_config")
        selected_head_n_aug = st.session_state.get("sidebar_classification_head_n_aug")
        if selected_head_n_aug is not None:
            try:
                args.n_aug = int(float(str(selected_head_n_aug)))
            except Exception:
                args.n_aug = selected_head_n_aug
    if _has_value(selected_head):
        args.best_classifier_config = str(selected_head)
    else:
        selected_params_head = _first_value(
            selected_params.get('best_classifier_config'),
            selected_params.get('classification_head_config'),
            selected_params.get('Head Config'),
            selected_params.get('Best Head Config'),
            selected_params.get('head_config'),
        )
        if _has_value(selected_params_head):
            args.best_classifier_config = str(selected_params_head)
            selected_head_n_aug = _resolve_production_head_n_aug(selected_params)
            if selected_head_n_aug is not None:
                try:
                    args.n_aug = int(float(str(selected_head_n_aug)))
                except Exception:
                    args.n_aug = selected_head_n_aug
        elif args.siamese_inference == "linearsvc":
            args.best_classifier_config = "baseline_linear_svc"
        elif args.siamese_inference == "logisticregression":
            args.best_classifier_config = "baseline_logreg"
        else:
            args.best_classifier_config = resolve_best_classifier_config(args, use_optimized=True)
    args.learned_classifier_label = format_classifier_config(args.best_classifier_config)
    head_meta = parse_classifier_config(args.best_classifier_config)
    args.classification_head_family = head_meta.get("family")
    if head_meta.get("family") == "prototype":
        args.prototypes_to_use = "class"
        args.prototype_strategy = str(head_meta.get("strategy", args.prototype_strategy))
        args.prototype_components = int(head_meta.get("components", args.prototype_components))
    elif head_meta.get("family") == "knn":
        args.n_neighbors = int(head_meta.get("k", args.n_neighbors))
        args.siamese_inference = "knn"
    elif head_meta.get("family") == "baseline":
        baseline_name = str(head_meta.get("name", ""))
        if baseline_name == "linear_svc":
            args.siamese_inference = "linearsvc"
        elif baseline_name in {"logreg", "logistic_regression"}:
            args.siamese_inference = "logisticregression"
    st.session_state["optimized_k_value"] = args.best_classifier_config
    st.session_state["learned_classifier_label"] = args.learned_classifier_label
    if not str(args.best_classifier_config).isdigit():
        st.session_state["selected_prototype_approach"] = args.best_classifier_config

    return args


def get_args(cursor, is_admin, data_dir='./data'):
    """Wrapper for backward compatibility. Call build_args_from_sidebar directly."""
    return build_args_from_sidebar(cursor, is_admin, data_dir)
