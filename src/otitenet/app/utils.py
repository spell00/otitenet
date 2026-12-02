"""
Utility functions for the Streamlit app.

This module contains helper functions for:
- String/filename processing
- Model parameter path construction
- Database operations
- Calibration metrics computation
- Model selection key generation
"""

import os
import json
import math
import random
import hashlib
import re
import glob
from functools import lru_cache
import numpy as np
import pandas as pd
import streamlit as st
import pickle

from otitenet.app.artifact_registry import preferred_model_artifact_dir


def normalize_model_order_metric(metric=None) -> str:
    text = str(metric or os.environ.get("OTITENET_BEST_MODEL_METRIC") or "valid_mcc").strip().lower()
    aliases = {
        "mcc": "valid_mcc",
        "valid mcc": "valid_mcc",
        "valid_mcc": "valid_mcc",
        "val_mcc": "valid_mcc",
        "auc": "valid_auc",
        "valid auc": "valid_auc",
        "valid_auc": "valid_auc",
        "val_auc": "valid_auc",
        "accuracy": "valid_accuracy",
        "acc": "valid_accuracy",
        "valid accuracy": "valid_accuracy",
        "valid_accuracy": "valid_accuracy",
    }
    return aliases.get(text, text if text in {"test_mcc", "test_auc", "train_mcc", "train_auc"} else "valid_mcc")


def get_model_order_metric() -> str:
    metric = normalize_model_order_metric(st.session_state.get("best_model_order_metric"))
    return metric if metric.startswith("valid_") else "valid_mcc"


def metric_value_from_mapping(mapping, metric=None, default=np.nan):
    if mapping is None:
        return default
    metric = normalize_model_order_metric(metric or get_model_order_metric())
    candidates = {
        "valid_mcc": ["Valid MCC", "valid_mcc", "Best Valid MCC", "Best Head MCC", "mcc", "MCC"],
        "valid_auc": ["Valid AUC", "valid_auc", "Best Valid AUC", "Best Head AUC", "auc", "AUC"],
        "valid_accuracy": ["Valid Accuracy", "valid_accuracy", "Accuracy", "accuracy"],
        "test_mcc": ["Test MCC", "test_mcc"],
        "test_auc": ["Test AUC", "test_auc"],
        "train_mcc": ["Train MCC", "train_mcc"],
        "train_auc": ["Train AUC", "train_auc"],
    }.get(metric, [metric])
    getter = mapping.get if hasattr(mapping, "get") else lambda _key, _default=None: _default
    for key in candidates:
        value = getter(key)
        try:
            if value is not None and not pd.isna(value):
                return float(value)
        except Exception:
            try:
                return float(value)
            except Exception:
                continue
    return default


def ensure_calibration_alias_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure model tables expose all calibration-count aliases used by the UI."""
    if df is None or df.empty:
        return df

    out = df.copy()
    aliases = ["N_Calibration", "n_cal", "n_calibration"]
    present = [col for col in aliases if col in out.columns]
    if not present:
        return out

    def _has_value(value) -> bool:
        try:
            if pd.isna(value):
                return False
        except Exception:
            pass
        return str(value).strip() not in {"", "None", "nan", "NaN", "<NA>", "—"}

    base = out[present[0]].copy()
    for col in present[1:]:
        missing = ~base.map(_has_value)
        if missing.any():
            base.loc[missing] = out.loc[missing, col]

    for col in aliases:
        if col not in out.columns:
            out[col] = base
        else:
            missing = ~out[col].map(_has_value)
            if missing.any():
                out.loc[missing, col] = base.loc[missing]
    return out


def sort_dataframe_by_model_metric(df, metric=None) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    metric = normalize_model_order_metric(metric or get_model_order_metric())
    if not metric.startswith("valid_"):
        metric = "valid_mcc"  # test metrics are reporting-only, never model selection
    out = df.copy()
    out["_model_order_score"] = out.apply(
        lambda row: metric_value_from_mapping(row, metric=metric, default=float("-inf")),
        axis=1,
    )
    if "Valid MCC" in out.columns:
        out["_model_order_valid_mcc"] = pd.to_numeric(out["Valid MCC"], errors="coerce").fillna(float("-inf"))
    elif "MCC" in out.columns:
        out["_model_order_valid_mcc"] = pd.to_numeric(out["MCC"], errors="coerce").fillna(float("-inf"))
    else:
        out["_model_order_valid_mcc"] = float("-inf")
    out = out.sort_values(["_model_order_score", "_model_order_valid_mcc"], ascending=[False, False])
    return out.drop(columns=["_model_order_score", "_model_order_valid_mcc"], errors="ignore")

# ---- String/Filename Utilities ---- #

def _non_missing_text(value) -> str:
    try:
        if value is None:
            return ""
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return ""
    except Exception:
        pass
    text = str(value).strip()
    return "" if text.lower() in {"", "none", "nan", "null", "<na>"} else text


def set_random_seeds(seed=1, deterministic=False):
    """Set app-level random seeds without importing training-only dependencies."""
    try:
        seed_int = int(seed)
    except Exception:
        seed_int = 1

    random.seed(seed_int)
    np.random.seed(seed_int)

    try:
        import torch
    except Exception:
        return

    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def strip_extension(filename):
    """Remove common image extensions from filename."""
    for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.JPG', '.PNG', '.JPEG']:
        if filename.endswith(ext):
            return filename[:-len(ext)]
    return filename


def ensure_int(val):
    """Safely convert value to int by stripping common parameter prefixes."""
    if val is None:
        return 0
    s = str(val).lower()
    for prefix in ['npos', 'nneg', 'nsize', 'fgsm', 'ncal', 'n_neighbors', 'bs']:
        if s.startswith(prefix):
            s = s[len(prefix):]
    try:
        return int(float(s))
    except ValueError:
        return 0


def _unique_preserve_order(items):
    """Return a list of unique items preserving first-seen order."""
    return list(dict.fromkeys(items))


def normalize_train_datasets(value) -> str:
    """Canonical comma-separated training dataset combination."""
    if _non_missing_text(value) == "":
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [_non_missing_text(x) for x in value]
    else:
        parts = [x.strip() for x in str(value).replace(";", ",").split(",")]
    # Sort alphabetically to ensure consistent ordering regardless of input order
    filtered = [x for x in parts if x and x.lower() not in {"none", "nan", "null", "<na>"}]
    return ",".join(sorted(filtered))


LEGACY_TRAIN_DATASETS = "Banque_Comert_Turquie_2020_jpg,Banque_Calaman_USA_2020_trie_CM"
LEGACY_VALID_DATASET = "Banque_Viscaino_Chili_2020"


def legacy_split_config(valid_dataset="") -> dict:
    valid = _non_missing_text(valid_dataset) or LEGACY_VALID_DATASET
    train = normalize_train_datasets(LEGACY_TRAIN_DATASETS)
    return {
        "train_datasets": train,
        "valid_dataset": valid,
        "test_dataset": valid,
        "split_config_key": split_config_key(train, valid, valid),
    }


def split_config_values(_args) -> dict:
    """Return train/valid/test dataset identifiers for a model run."""
    return {
        "train_datasets": normalize_train_datasets(getattr(_args, "train_datasets", "")),
        "valid_dataset": _non_missing_text(getattr(_args, "valid_dataset", "")),
        "test_dataset": _non_missing_text(getattr(_args, "test_dataset", "")),
    }


def split_config_key(train_datasets="", valid_dataset="", test_dataset="") -> str:
    return "|".join([
        normalize_train_datasets(train_datasets),
        _non_missing_text(valid_dataset),
        _non_missing_text(test_dataset),
    ])


def split_combo_key_from_row(row) -> str:
    if row is None:
        return ""
    getter = row.get if hasattr(row, "get") else lambda _key, _default=None: _default
    key = _non_missing_text(getter("split_config_key"))
    if key:
        return key.replace(";", ",")
    train_datasets = _non_missing_text(getter("train_datasets")) or _non_missing_text(getter("Train Datasets"))
    valid_dataset = _non_missing_text(getter("valid_dataset")) or _non_missing_text(getter("Valid Dataset"))
    test_dataset = _non_missing_text(getter("test_dataset")) or _non_missing_text(getter("Test Dataset"))
    return split_config_key(
        train_datasets,
        valid_dataset,
        test_dataset,
    )


def split_combo_key_to_values(combo_key: str) -> tuple[str, str, str]:
    return tuple((_non_missing_text(combo_key).split("|") + ["", "", ""])[:3])


def split_config_segment(train_datasets="", valid_dataset="", test_dataset="") -> str:
    """Compact path segment that separates best-model artifacts by split combo."""
    key = split_config_key(train_datasets, valid_dataset, test_dataset)
    if not key.replace("|", ""):
        return ""
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"split_{digest}"


# ---- Model Parameter Path Construction ---- #

def dataset_path_segment(path: str) -> str:
    """Return a portable dataset segment for paths stored under best_models.

    Runtime dataset paths may be absolute (for example
    ``/home/simon/otitenet/data/otite_ds_224/...``).  Artifact paths must not
    embed the host-specific prefix, so keep only the portion below ``data/``.
    """
    text = str(path or "").strip().replace("\\", "/")
    if "/data/" in text:
        text = text.split("/data/", 1)[1]
    else:
        text = text.lstrip("/")
        for prefix in ("./data/", "data/"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
    text = text.strip("/")
    # Preserve dataset subdirectory if present (e.g., otite_ds_64/USA_Turquie_Chili)
    return text or "otite_ds_64"

def get_model_params_path(_args):
    """Construct the standardized relative path for model parameters folders."""
    nsize = ensure_int(getattr(_args, "new_size", 224))
    fgsm = ensure_int(getattr(_args, "fgsm", 0))
    ncal = ensure_int(getattr(_args, "n_calibration", 0))
    npos = ensure_int(getattr(_args, "n_positives", 1))
    nneg = ensure_int(getattr(_args, "n_negatives", 1))
    n_neighbors = ensure_int(getattr(_args, "n_neighbors", 1))
    
    dataset_name = dataset_path_segment(getattr(_args, "path", ""))
    
    # Strip "prototypes_" prefix if present (training may add it)
    proto_val = str(getattr(_args, "prototypes_to_use", "no"))
    if proto_val.startswith("prototypes_"):
        proto_val = proto_val[len("prototypes_"):]
    
    # Get distance function and normalize values
    dist_fct_val = str(getattr(_args, 'dist_fct', 'none') or 'none').strip() or 'none'
    normalize_val = str(getattr(_args, 'normalize', 'no'))
    
    # Strategy and components for prototypes
    proto_strat = str(getattr(_args, 'prototype_strategy', 'mean') or 'mean').strip() or 'mean'
    proto_comp = getattr(_args, 'prototype_components', 1)

    split_segment = ""
    if bool(getattr(_args, "split_config_in_path", False) or getattr(_args, "_split_config_in_path", False)):
        split_vals = split_config_values(_args)
        split_segment = split_config_segment(**split_vals)

    params = f'{dataset_name}/'
    if split_segment:
        params += f'{split_segment}/'
    params += f'nsize{nsize}/fgsm{fgsm}/ncal{ncal}/' \
             f'{_args.classif_loss}/{_args.dloss}/prototypes_{proto_val}/' \
             f'npos{npos}/nneg{nneg}/' \
             f'protoagg_{proto_strat}_{proto_comp}/' \
             f'norm{normalize_val}/' \
             f'dist_{dist_fct_val}/' \
             f'knn{n_neighbors}'
    return params


def extract_params_from_log_path(log_path: str):
    """Derive leaderboard defaults from the stored best-model log path."""
    params = {}
    if not log_path:
        return params
    log_path = _non_missing_text(log_path)
    parts = log_path.strip("/").split("/")
    try:
        base_idx = parts.index("best_models")
    except ValueError:
        return params

    if len(parts) > base_idx + 1:
        params["Task"] = parts[base_idx + 1]
    if len(parts) > base_idx + 2:
        params["Model Name"] = parts[base_idx + 2]

    raw_data_parts = parts[base_idx + 3:]
    dataset_parts = []
    data_parts = []
    for p in raw_data_parts:
        if p.startswith("nsize"):
            data_parts.append(p)
            continue
        if p.startswith("split_") and re.match(r"^split_[0-9a-f]{12}$", p):
            params["Split Segment"] = p
            params["_split_config_in_path"] = True
            data_parts.append(p)
            continue
        if data_parts:
            data_parts.append(p)
        else:
            dataset_parts.append(p)

    if dataset_parts:
        joined = "/".join(dataset_parts)
        if joined != "otite_ds_-1":
            params["Dataset"] = joined

    # Rest of the segments are positional but we can be more robust by checking prefixes.
    for p in data_parts:
        if p.startswith("otite_ds_") and p != "otite_ds_-1":
            params["Dataset"] = p
        elif p.startswith("nsize"):
            params["new_size"] = p[len("nsize"):]
        elif p.startswith("fgsm"):
            params["FGSM"] = p[len("fgsm"):]
        elif p.startswith("ncal"):
            params["N_Calibration"] = p[len("ncal"):]
        elif p.startswith("prototypes_"):
            params["Prototypes"] = p[len("prototypes_"):]
        elif p.startswith("npos"):
            params["NPos"] = p[len("npos"):]
        elif p.startswith("nneg"):
            params["NNeg"] = p[len("nneg"):]
        elif p.startswith("norm"):
            params["Normalize"] = p[len("norm"):]
        elif p.startswith("dist_"):
            params["Dist_Fct"] = p[len("dist_"):]
        elif p.startswith("knn"):
            params["N_Neighbors"] = p[len("knn"):]
        elif p.startswith("protoagg_"):
            # New segment! Format: protoagg_strategy_components
            agg_parts = p.split("_")
            if len(agg_parts) >= 2:
                params["prototype_strategy"] = agg_parts[1]
            if len(agg_parts) >= 3:
                params["prototype_components"] = agg_parts[2]
        elif p in ["triplet", "arcface", "softmax_contrastive", "ce"]:
            # This is likely classif_loss or dloss. 
            # In the current structure, classif_loss is at index 4 (relative to dataset)
            # and dloss is at index 5.
            pass

    # Fallback to positional indices for fixed-position fields without unique prefixes.
    param_parts = [p for p in data_parts if not re.match(r"^split_[0-9a-f]{12}$", p)]
    if len(param_parts) > 3:
        params.setdefault("classif_loss", param_parts[3])
    if len(param_parts) > 4:
        params.setdefault("DLoss", param_parts[4])
    
    return params


def task_from_model_row(row, default=None):
    """Return a model row task, falling back to the task encoded in log_path."""
    if row is None:
        return default

    getter = row.get if hasattr(row, "get") else None
    if getter is None:
        return default

    def _first_scalar_text(value) -> str:
        if isinstance(value, pd.Series):
            for item in value.tolist():
                text = _first_scalar_text(item)
                if text:
                    return text
            return ""
        try:
            if value is None or pd.isna(value):
                return ""
        except Exception:
            pass
        text = str(value).strip()
        return "" if text.lower() in {"", "none", "nan", "null", "<na>"} else text

    for key in ("Task", "task", "label_task"):
        task = _first_scalar_text(getter(key))
        if task:
            return task

    path_keys = (
        "Artifact Log Path",
        "artifact_log_path",
        "Best Model Dir",
        "best_model_dir",
        "Source Run Path",
        "source_run_log_path",
        "Log Path",
        "log_path",
        "run_log_path",
        "path",
    )
    for key in path_keys:
        path = _first_scalar_text(getter(key))
        if not path:
            continue
        parsed = extract_params_from_log_path(path)
        task = _first_scalar_text(parsed.get("Task"))
        if task:
            return task

        parts = path.strip("/").split("/")
        if "logs" not in parts:
            continue
        logs_idx = parts.index("logs")
        tail = parts[logs_idx + 1 :]
        if len(tail) < 2:
            continue
        if tail[0] in {"best_models", "progresses", "progresses_old"}:
            return tail[1]
        if tail[0] not in {"dvc_exp"}:
            return tail[0]

    return default


def attach_task_column(models_df: pd.DataFrame, default=None) -> pd.DataFrame:
    """Ensure leaderboard-style dataframes have a Task column."""
    if models_df is None or models_df.empty:
        return models_df

    df = models_df.copy()
    if "Task" not in df.columns:
        df["Task"] = None

    df["Task"] = df.apply(lambda r: task_from_model_row(r, default=default), axis=1)
    return df


INFERENCE_TRAIN_SAMPLES_COLUMN = "Inference Train Samples"
SUPPORT_COLUMN = "Support"
REPEAT_COLUMN = "Repeat"
FOLD_COLUMN = "Fold"


def _clean_dataset_path_value(value) -> str:
    try:
        if value is None or pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    return "" if text.lower() in {"", "none", "nan", "null", "<na>"} else text


def canonical_dataset_path(dataset_path) -> str:
    """Return a portable dataset identity relative to the repository data dir.

    Historical artifact mirrors sometimes encode an absolute runtime path as a
    relative directory, for example ``home/simon/otitenet/data/otite_ds_64/...``.
    Treat everything below the final ``data/`` component as the dataset key so
    those rows compare equal to ``otite_ds_64/...`` from the live data tree.
    """
    text = _clean_dataset_path_value(dataset_path).replace("\\", "/")
    if not text:
        return ""
    if "/data/" in text:
        text = text.rsplit("/data/", 1)[1]
    else:
        for prefix in ("./data/", "data/"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
    return text.rstrip("/")


@lru_cache(maxsize=2048)
def inference_train_sample_count_from_path(dataset_path: str):
    """Count unique inference-dataset rows assigned to the training split."""
    raw_path = _clean_dataset_path_value(dataset_path)
    if not raw_path:
        return pd.NA

    normalized = os.path.normpath(raw_path)
    portable = canonical_dataset_path(raw_path)
    candidates = []
    if os.path.basename(normalized).lower() == "infos.csv":
        candidates.append(normalized)
    else:
        candidates.append(os.path.join(normalized, "infos.csv"))
        if not os.path.isabs(normalized):
            candidates.append(os.path.join("data", normalized, "infos.csv"))
        if portable and portable != normalized:
            candidates.append(os.path.join("data", portable, "infos.csv"))

    infos_path = next((path for path in candidates if os.path.isfile(path)), None)
    if infos_path is None:
        return pd.NA
    try:
        infos = pd.read_csv(infos_path, usecols=lambda col: col in {"dataset", "name", "group"})
    except Exception:
        return pd.NA
    if not {"dataset", "group"}.issubset(infos.columns):
        return pd.NA

    dataset_mask = infos["dataset"].astype(str).str.strip().str.casefold().eq("inference")
    train_mask = infos["group"].astype(str).str.strip().str.casefold().eq("train")
    selected = infos.loc[dataset_mask & train_mask]
    if "name" in selected.columns:
        return int(selected["name"].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique())
    return int(len(selected))


def inference_train_sample_count_from_row(row) :
    """Resolve the inference training-sample count from a model-like row."""
    getter = row.get if hasattr(row, "get") else lambda _key, _default=None: _default
    existing = getter(INFERENCE_TRAIN_SAMPLES_COLUMN)
    try:
        if existing is not None and not pd.isna(existing):
            return int(existing)
    except Exception:
        pass

    for key in ("Dataset", "Artifact Dataset", "Combo Dataset", "Path", "path"):
        value = _clean_dataset_path_value(getter(key))
        if not value:
            continue
        count = inference_train_sample_count_from_path(value)
        try:
            if not pd.isna(count):
                return int(count)
        except Exception:
            pass
    return pd.NA


def _model_row_provenance_text(row) -> str:
    getter = row.get if hasattr(row, "get") else lambda _key, _default=None: _default
    values = []
    for key in (
        "Dataset", "Artifact Dataset", "Combo Dataset", "Path", "path",
        "exp ID", "exp_id", "run_tag", "Log Path", "Artifact Log Path",
        "Best Model Dir", "Source Run Path",
    ):
        value = _clean_dataset_path_value(getter(key))
        if value:
            values.append(value)
    return " ".join(values)


def support_fraction_from_model_row(row):
    """Return the new-data support proportion encoded by a scenario artifact."""
    text = _model_row_provenance_text(row)
    match = re.search(r"(?:^|[_/])train(?P<fraction>0(?:p\d+)?)(?:_seed|[_/]|$)", text, re.I)
    if not match:
        match = re.search(r"(?:^|_)P(?P<fraction>0(?:p\d+)?)(?:_S\d+|_|$)", text, re.I)
    if not match:
        return pd.NA
    token = match.group("fraction").lower()
    try:
        return float(token.replace("p", "."))
    except ValueError:
        return pd.NA


def support_label_from_model_row(row) -> str:
    """Format a scenario's support fraction as a human-readable percentage."""
    fraction = support_fraction_from_model_row(row)
    try:
        if pd.isna(fraction):
            return ""
    except Exception:
        return ""
    percent = float(fraction) * 100.0
    return f"{percent:g}%"


def repeat_from_model_row(row):
    """Return the repeated-holdout/CV repetition encoded by an artifact."""
    getter = row.get if hasattr(row, "get") else lambda _key, _default=None: _default
    existing = getter(REPEAT_COLUMN)
    try:
        if existing is not None and not pd.isna(existing):
            return int(float(existing))
    except Exception:
        pass
    text = _model_row_provenance_text(row)
    match = re.search(r"(?:^|_)R(?P<repeat>\d+)_CV\d+", text, re.I)
    if not match:
        match = re.search(r"(?:^|[_/])r(?P<repeat>\d+)_(?:holdout|cv)\d+", text, re.I)
    return int(match.group("repeat")) if match else pd.NA


def fold_from_model_row(row):
    """Return the CV/holdout fold encoded by an artifact."""
    getter = row.get if hasattr(row, "get") else lambda _key, _default=None: _default
    for key in (FOLD_COLUMN, "fold_in_repeat", "cv_fold", "CV Fold"):
        existing = getter(key)
        try:
            if existing is not None and not pd.isna(existing):
                return int(float(existing))
        except Exception:
            continue
    text = _model_row_provenance_text(row)
    match = re.search(r"(?:^|_)R\d+_CV(?P<fold>\d+)", text, re.I)
    if not match:
        match = re.search(r"(?:^|[_/])r\d+_(?:holdout|cv)(?P<fold>\d+)", text, re.I)
    return int(match.group("fold")) if match else pd.NA


def attach_support_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Expose task-level support and repeat provenance for model tables."""
    if df is None or df.empty:
        return df
    out = df.copy()
    out[SUPPORT_COLUMN] = out.apply(support_label_from_model_row, axis=1)
    out[REPEAT_COLUMN] = out.apply(repeat_from_model_row, axis=1)
    out[FOLD_COLUMN] = out.apply(fold_from_model_row, axis=1)
    return out


def attach_inference_train_sample_count(df: pd.DataFrame) -> pd.DataFrame:
    """Add inference training counts and correct fraction-experiment calibration metadata.

    In inference-fraction scenarios the samples are already assigned to ``train``
    in infos.csv.  ``n_calibration`` is the experiment's support-size label, not
    a request to draw additional samples from valid/test.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    out[INFERENCE_TRAIN_SAMPLES_COLUMN] = out.apply(inference_train_sample_count_from_row, axis=1)
    out = attach_support_columns(out)

    def _is_fraction_experiment(row) -> bool:
        values = [
            row.get("Dataset"), row.get("Path"), row.get("path"),
            row.get("exp ID"), row.get("exp_id"), row.get("run_tag"),
            row.get("Artifact Log Path"), row.get("Source Run Path"), row.get("Log Path"),
        ]
        return any("inference_fraction" in str(value or "").lower() for value in values)

    fraction_mask = out.apply(_is_fraction_experiment, axis=1)
    count_values = pd.to_numeric(out[INFERENCE_TRAIN_SAMPLES_COLUMN], errors="coerce")
    override_mask = fraction_mask & count_values.notna()
    for column in ("N_Calibration", "n_calibration", "n_cal"):
        if column not in out.columns:
            out[column] = pd.NA
        out.loc[override_mask, column] = count_values.loc[override_mask].astype(int)
    return out


def filter_models_df_by_task(models_df: pd.DataFrame, task: str | None) -> pd.DataFrame:
    """Filter best-model rows to the active task without requiring a DB task column."""
    if models_df is None or models_df.empty or not task:
        return models_df

    df = attach_task_column(models_df)
    task_text = str(task)
    return df[df["Task"].astype(str) == task_text].reset_index(drop=True)


def dedupe_model_rows(df: pd.DataFrame, group_cols: list[str], sort_col: str = "MCC") -> pd.DataFrame:
    """Drop duplicate model rows using a stable row key without tripping on empty frames."""
    if df is None or df.empty:
        return df

    present_group_cols = [col for col in group_cols if col in df.columns]
    if not present_group_cols:
        return df

    out = df.copy()
    dedupe_frame = out.loc[:, present_group_cols].fillna("").astype(str)
    key_series = dedupe_frame.apply(lambda row: "|".join(row.tolist()), axis=1)
    if isinstance(key_series, pd.DataFrame):
        key_series = pd.Series(["|".join(map(str, values)) for values in dedupe_frame.to_numpy()], index=out.index)
    elif not isinstance(key_series, pd.Series):
        key_series = pd.Series(key_series, index=out.index)

    out["_dedupe_key"] = key_series.astype(str)
    if sort_col in out.columns:
        out = out.sort_values(sort_col, ascending=False)
    return out.drop_duplicates(subset=["_dedupe_key"], keep="first").drop(columns=["_dedupe_key"])


LEADERBOARD_DONE_MANIFEST_CACHE_KEY = "done_manifest_config_cache"


def _normalize_manifest_value(value):
    """Normalize values before comparing registry rows to manifest rows."""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip().lower()
    if text in {"nan", "none"}:
        return ""
    return text


def _build_manifest_config_key(task, model_name, fgsm, n_calibration, classif_loss, dloss, prototypes, n_positives, n_negatives, normalize):
    """Build a stable key shared by manifest rows and leaderboard rows."""
    return "|".join([
        _normalize_manifest_value(task),
        _normalize_manifest_value(model_name),
        _normalize_manifest_value(fgsm),
        _normalize_manifest_value(n_calibration),
        _normalize_manifest_value(classif_loss),
        _normalize_manifest_value(dloss),
        _normalize_manifest_value(prototypes),
        _normalize_manifest_value(n_positives),
        _normalize_manifest_value(n_negatives),
        _normalize_manifest_value(normalize),
    ])


def _resolve_manifest_path(task_name: str) -> str | None:
    """Resolve the manifest CSV path for a task across legacy and per-dataset layouts."""
    if not task_name:
        return None

    # Legacy layout: logs/progresses/<task>/csv/PROD_<task>_job_manifest.csv
    legacy_path = os.path.join("logs", "progresses", task_name, "csv", f"PROD_{task_name}_job_manifest.csv")
    if os.path.exists(legacy_path):
        return legacy_path

    # New layout: logs/progresses/<task>/<dataset_key>/csv/PROD_<task>_job_manifest.csv
    pattern = os.path.join("logs", "progresses", task_name, "*", "csv", f"PROD_{task_name}_job_manifest.csv")
    matches = [p for p in glob.glob(pattern) if os.path.isfile(p)]
    if not matches:
        return None

    # Prefer the most recently modified manifest when multiple dataset-key folders exist.
    return max(matches, key=os.path.getmtime)


def _get_done_manifest_config_keys(task: str):
    """Return the set of completed manifest config keys for a task, or None if unavailable."""
    task_name = _normalize_manifest_value(task)
    if not task_name:
        return None

    cache = st.session_state.setdefault(LEADERBOARD_DONE_MANIFEST_CACHE_KEY, {})
    if task_name in cache:
        return cache[task_name]

    manifest_path = _resolve_manifest_path(task_name)
    if not manifest_path or not os.path.exists(manifest_path):
        cache[task_name] = None
        return None

    try:
        manifest_df = pd.read_csv(manifest_path)
    except Exception:
        cache[task_name] = None
        return None

    if "job_state" not in manifest_df.columns:
        cache[task_name] = None
        return None

    done_df = manifest_df[manifest_df["job_state"].astype(str).str.strip().str.lower() == "done"].copy()
    if "task" in done_df.columns:
        done_df = done_df[done_df["task"].astype(str).str.strip().str.lower() == task_name]
    done_keys = set()
    for _, row in done_df.iterrows():
        loss_value = row.get("classif_loss")
        if _normalize_manifest_value(loss_value) == "":
            loss_value = row.get("loss")
        done_keys.add(
            _build_manifest_config_key(
                task=row.get("task", task_name),
                model_name=row.get("model"),
                fgsm=row.get("fgsm"),
                n_calibration=row.get("n_calibration"),
                classif_loss=loss_value,
                dloss=row.get("dloss"),
                prototypes=row.get("prototype"),
                n_positives=row.get("n_positives"),
                n_negatives=row.get("n_negatives"),
                normalize=row.get("normalize"),
            )
        )

    cache[task_name] = done_keys
    return done_keys


def is_done_manifest_model_row(row):
    """Return True when a leaderboard row corresponds to a done manifest job."""
    if row is None:
        return False

    log_path = row.get("Log Path") if hasattr(row, "get") else None
    parsed = extract_params_from_log_path(log_path)
    task = row.get("Task") if hasattr(row, "get") else None
    if not task:
        task = parsed.get("Task")

    done_keys = _get_done_manifest_config_keys(task)
    if done_keys is None:
        return True

    row_key = _build_manifest_config_key(
        task=task,
        model_name=row.get("Model Name") if hasattr(row, "get") else None,
        fgsm=row.get("FGSM") if hasattr(row, "get") else None,
        n_calibration=row.get("N_Calibration") if hasattr(row, "get") else None,
        classif_loss=row.get("Classif_Loss") if hasattr(row, "get") else None,
        dloss=row.get("DLoss") if hasattr(row, "get") else None,
        prototypes=row.get("Prototypes") if hasattr(row, "get") else None,
        n_positives=row.get("NPos") if hasattr(row, "get") else None,
        n_negatives=row.get("NNeg") if hasattr(row, "get") else None,
        normalize=row.get("Normalize") if hasattr(row, "get") else None,
    )
    return row_key in done_keys


def get_done_manifest_models_df(task: str):
    """Load manifest and return dataframe of only 'done' models with key columns for filtering registry.
    
    Returns a dataframe with columns: model, fgsm, n_calibration, loss, dloss, prototype, n_positives, n_negatives, normalize
    or None if manifest not available.
    """
    task_name = _normalize_manifest_value(task)
    if not task_name:
        return None
    
    manifest_path = _resolve_manifest_path(task_name)
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    
    try:
        manifest_df = pd.read_csv(manifest_path)
    except Exception:
        return None
    
    if "job_state" not in manifest_df.columns:
        return None
    
    done_df = manifest_df[manifest_df["job_state"].astype(str).str.strip().str.lower() == "done"].copy()
    if "task" in done_df.columns:
        done_df = done_df[done_df["task"].astype(str).str.strip().str.lower() == task_name]
    if done_df.empty:
        return None
    
    # Select and rename columns to match registry parameter names
    try:
        result = done_df[[
            "model", "fgsm", "n_calibration", "dloss", "prototype", "n_positives", "n_negatives", "normalize"
        ]].copy()
        
        # Add classif_loss (use "classif_loss" if present, otherwise "loss")
        if "classif_loss" in manifest_df.columns:
            result["classif_loss"] = done_df["classif_loss"]
        elif "loss" in manifest_df.columns:
            result["classif_loss"] = done_df["loss"]
        else:
            result["classif_loss"] = None
            
        return result
    except KeyError:
        return None


def filter_models_df_by_done_manifest(models_df: pd.DataFrame, task: str):
    """Filter models_df to only rows matching done manifest models.
    
    Returns filtered dataframe or original if manifest unavailable.
    """
    done_manifest_df = get_done_manifest_models_df(task)
    if done_manifest_df is None or done_manifest_df.empty:
        return models_df  # Fallback to all models if manifest not available
    
    # Normalize column names in models_df for comparison
    models_df = models_df.copy()
    
    # Build a mask by checking if each row matches a done manifest row
    def row_in_done_manifest(row):
        # Extract the key parameters from the row
        row_model = _normalize_manifest_value(row.get("Model Name"))
        row_fgsm = _normalize_manifest_value(row.get("FGSM"))
        row_ncal = _normalize_manifest_value(row.get("N_Calibration"))
        row_dloss = _normalize_manifest_value(row.get("DLoss"))
        row_proto = _normalize_manifest_value(row.get("Prototypes"))
        row_npos = _normalize_manifest_value(row.get("NPos"))
        row_nneg = _normalize_manifest_value(row.get("NNeg"))
        row_norm = _normalize_manifest_value(row.get("Normalize"))
        row_classif_loss = _normalize_manifest_value(row.get("Classif_Loss"))
        
        # Check if this row matches any done manifest entry
        for _, manifest_row in done_manifest_df.iterrows():
            m_model = _normalize_manifest_value(manifest_row.get("model"))
            m_fgsm = _normalize_manifest_value(manifest_row.get("fgsm"))
            m_ncal = _normalize_manifest_value(manifest_row.get("n_calibration"))
            m_dloss = _normalize_manifest_value(manifest_row.get("dloss"))
            m_proto = _normalize_manifest_value(manifest_row.get("prototype"))
            m_npos = _normalize_manifest_value(manifest_row.get("n_positives"))
            m_nneg = _normalize_manifest_value(manifest_row.get("n_negatives"))
            m_norm = _normalize_manifest_value(manifest_row.get("normalize"))
            m_classif_loss = _normalize_manifest_value(manifest_row.get("classif_loss"))
            
            if (row_model == m_model and row_fgsm == m_fgsm and row_ncal == m_ncal and
                row_dloss == m_dloss and row_proto == m_proto and row_npos == m_npos and
                row_nneg == m_nneg and row_norm == m_norm and row_classif_loss == m_classif_loss):
                return True
        return False
    
    mask = models_df.apply(row_in_done_manifest, axis=1)
    return models_df[mask].copy()


def build_params_from_args(_args, keys):
    """Build parameter string from args and key list."""
    parts = []
    for key in keys:
        value = getattr(_args, key, None)
        if value is not None:
            parts.append(f"{key}{value}")
    return "/".join(parts)


# ---- Calibration Metrics ---- #

LEADERBOARD_CAL_CACHE_KEY = "calibration_metrics_cache"
LEADERBOARD_CAL_POS_LABEL = "NotNormal"
LEADERBOARD_CAL_N_BINS = 10


def _resolve_predictions_csv(log_path: str, split: str = "valid"):
    """Return the best available path to split predictions, if any."""
    if not log_path:
        return None

    split = str(split or "valid").strip().lower()
    direct_csv_path = os.path.join(log_path, f"{split}_predictions.csv")
    if os.path.exists(direct_csv_path):
        return direct_csv_path

    metadata_csv_path = _resolve_predictions_csv_from_metadata(log_path, split)
    if metadata_csv_path:
        return metadata_csv_path

    return _resolve_predictions_csv_from_models_csv(log_path, split)


def _resolve_valid_predictions_csv(log_path: str):
    """Return the best available path to validation predictions, if any."""
    return _resolve_predictions_csv(log_path, "valid")


def _resolve_predictions_csv_from_metadata(log_path: str, split: str):
    """Find a predictions CSV referenced by run metadata/summary files."""
    if not log_path:
        return None

    summary_path = os.path.join(log_path, "run_summary.json")
    try:
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as summary_file:
                summary = json.load(summary_file)

            artifacts = summary.get("artifacts") or {}
            artifact_csv_path = artifacts.get(f"{split}_predictions_csv")
            if artifact_csv_path:
                if not os.path.isabs(artifact_csv_path):
                    artifact_csv_path = os.path.join(log_path, artifact_csv_path)
                if os.path.exists(artifact_csv_path):
                    return artifact_csv_path
    except Exception:
        pass

    metadata_path = os.path.join(log_path, "run_metadata.json")
    try:
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)

            complete_log_path = metadata.get("complete_log_path")
            if complete_log_path and complete_log_path != log_path:
                direct_path = os.path.join(complete_log_path, f"{split}_predictions.csv")
                if os.path.exists(direct_path):
                    return direct_path
                return _resolve_predictions_csv_from_metadata(complete_log_path, split)
    except Exception:
        pass

    return None


def _norm_model_csv_value(value):
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        return ""
    return text


def _norm_model_csv_token(value):
    text = _norm_model_csv_value(value)
    if "/" in text and text.endswith("_inference"):
        text = text[: -len("_inference")]
    for prefix in ["prototypes_", "nsize", "fgsm", "fsgm", "ncal", "npos", "nneg", "dist_"]:
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text


def _best_models_csv_match_score(row, parsed):
    """Score how well one legacy models.csv row matches a best-model log path."""
    checks = [
        ("model", parsed.get("Model Name"), False),
        ("path", parsed.get("Dataset"), False),
        ("n_neighbors", parsed.get("N_Neighbors"), False),
        ("nsize", parsed.get("new_size"), False),
        ("fgsm", parsed.get("FGSM"), False),
        ("n_calibration", parsed.get("N_Calibration"), False),
        ("loss", parsed.get("classif_loss"), True),
        ("dloss", parsed.get("DLoss"), True),
        ("dist_fct", parsed.get("Dist_Fct"), True),
        ("prototype", parsed.get("Prototypes"), False),
        ("n_positives", parsed.get("NPos"), False),
        ("n_negatives", parsed.get("NNeg"), False),
        ("normalize", parsed.get("Normalize"), True),
    ]

    score = 0
    required_misses = 0
    for csv_col, parsed_value, raw_compare in checks:
        if parsed_value is None:
            continue
        row_value = row.get(csv_col)
        left = _norm_model_csv_value(row_value) if raw_compare else _norm_model_csv_token(row_value)
        right = _norm_model_csv_value(parsed_value) if raw_compare else _norm_model_csv_token(parsed_value)
        if not left or not right:
            continue
        if left == right:
            score += 1
        elif csv_col in {"model", "path"}:
            required_misses += 1

    if required_misses:
        return -1
    return score


def _resolve_predictions_csv_from_models_csv(log_path: str, split: str):
    """Use legacy best_models/<task>/models.csv to find original run artifacts."""
    parsed = extract_params_from_log_path(log_path)
    task = parsed.get("Task")
    if not task:
        return None

    models_csv_path = os.path.join("logs", "best_models", task, "models.csv")
    if not os.path.exists(models_csv_path):
        return None

    try:
        models_df = pd.read_csv(models_csv_path)
    except Exception:
        return None

    if models_df.empty or "complete_log_path" not in models_df.columns:
        return None

    scored_rows = []
    for _, row in models_df.iterrows():
        score = _best_models_csv_match_score(row, parsed)
        if score < 0:
            continue
        complete_log_path = row.get("complete_log_path")
        if not complete_log_path or _norm_model_csv_value(complete_log_path) == "":
            continue
        csv_path = os.path.join(str(complete_log_path), f"{split}_predictions.csv")
        if os.path.exists(csv_path):
            scored_rows.append((score, csv_path))

    if not scored_rows:
        return None

    scored_rows.sort(key=lambda item: item[0], reverse=True)
    return scored_rows[0][1]


def _compute_calibration_metrics(log_path: str, split: str = "valid"):
    """Compute calibration metrics from the saved split predictions."""
    from sklearn.calibration import calibration_curve

    from otitenet.logging.metrics import expected_calibration_error, brier_score

    if not log_path:
        return None

    split = str(split or "valid").strip().lower()
    csv_path = _resolve_predictions_csv(log_path, split)
    if csv_path is None:
        return None

    try:
        df_cal = pd.read_csv(csv_path)
    except Exception as exc:
        return {"error": f"Could not read {os.path.basename(csv_path)}: {exc}"}

    if "label" not in df_cal.columns:
        return {"error": "Missing columns: label"}

    prob_cols = [col for col in df_cal.columns if col.startswith("probs_")]
    if not prob_cols:
        return {"error": "Missing probability columns: expected columns named probs_<label>"}

    labels = [col[len("probs_"):] for col in prob_cols]
    y_label = df_cal["label"].astype(str).to_numpy()
    probs = df_cal[prob_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite_rows = np.isfinite(probs).all(axis=1)
    known_rows = np.isin(y_label, labels)
    valid_mask = finite_rows & known_rows

    y_label = y_label[valid_mask]
    probs = probs[valid_mask]
    if len(y_label) == 0:
        return {"error": "No valid labels/probabilities for calibration", "n_samples": 0}

    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.divide(
        probs,
        row_sums,
        out=np.full_like(probs, 1.0 / len(labels), dtype=float),
        where=row_sums != 0,
    )

    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_idx = np.asarray([label_to_idx[label] for label in y_label], dtype=int)

    if len(labels) == 2:
        pos_label = LEADERBOARD_CAL_POS_LABEL if LEADERBOARD_CAL_POS_LABEL in label_to_idx else labels[1]
        pos_idx = label_to_idx[pos_label]
        y_true_filt = (y_idx == pos_idx).astype(int)
        y_prob_filt = np.clip(probs[:, pos_idx], 0.0, 1.0)
        if set(np.unique(y_true_filt)) != {0, 1}:
            return {
                "error": f"Calibration requires both binary classes in {split} labels",
                "n_samples": int(len(y_true_filt)),
            }
    else:
        y_prob_filt = np.clip(probs[np.arange(len(y_idx)), y_idx], 0.0, 1.0)
        y_true_filt = (np.argmax(probs, axis=1) == y_idx).astype(int)
        if len(np.unique(y_true_filt)) < 2:
            return {
                "error": f"Multiclass calibration requires at least one correct and one incorrect {split} prediction",
                "n_samples": int(len(y_true_filt)),
            }

    try:
        prob_true, prob_pred = calibration_curve(
            y_true_filt,
            y_prob_filt,
            n_bins=LEADERBOARD_CAL_N_BINS,
        )
        ece_val = expected_calibration_error(
            y_prob_filt,
            y_true_filt,
            n_bins=LEADERBOARD_CAL_N_BINS,
        )
        brier_val = brier_score(y_prob_filt, y_true_filt)
    except Exception as exc:
        return {"error": f"Calibration computation failed: {exc}"}

    return {
        "error": None,
        "ece": float(ece_val),
        "brier": float(brier_val),
        "prob_true": prob_true.tolist(),
        "prob_pred": prob_pred.tolist(),
        "n_points": int(len(prob_true)),
        "n_samples": int(len(y_true_filt)),
        "n_classes": int(len(labels)),
        "class_labels": labels,
        "split": split,
        "path": csv_path,
    }


def get_calibration_metrics(log_path: str, split: str = "valid"):
    """Return cached calibration metrics for a given log path, computing if needed."""
    if not log_path:
        return None
    split = str(split or "valid").strip().lower()
    cache = st.session_state.setdefault(LEADERBOARD_CAL_CACHE_KEY, {})
    cache_key = f"{split}|{log_path}"
    if cache_key in cache:
        return cache[cache_key]
    metrics = _compute_calibration_metrics(log_path, split=split)
    cache[cache_key] = metrics
    return metrics


def _compute_auc_from_predictions_csv(csv_path: str, pos_label: str = LEADERBOARD_CAL_POS_LABEL):
    """Compute binary AUC from a saved predictions CSV.

    Expected columns:
      - label
      - probs_<pos_label>, for example probs_NotNormal
    """
    if not csv_path or not os.path.exists(csv_path):
        return np.nan

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return np.nan

    prob_col = f"probs_{pos_label}"

    if "label" not in df.columns or prob_col not in df.columns:
        return np.nan

    y_true = (df["label"].astype(str) == str(pos_label)).astype(int).to_numpy()
    y_score = pd.to_numeric(df[prob_col], errors="coerce").to_numpy()

    valid_mask = np.isfinite(y_score)
    y_true = y_true[valid_mask]
    y_score = y_score[valid_mask]

    # AUC is undefined if only one class is present
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return np.nan

    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return np.nan


def _prediction_class_labels(df: pd.DataFrame):
    """Return class labels visible in a saved predictions CSV."""
    labels = []

    for col in df.columns:
        if col.startswith("probs_"):
            labels.append(str(col[len("probs_"):]))

    for col in ["label", "pred"]:
        if col in df.columns:
            values = df[col].dropna().astype(str).tolist()
            labels.extend([v for v in values if v and v.lower() not in {"nan", "none"}])

    preferred = ["Normal", "NotNormal", "Wax", "Tube"]
    labels = _unique_preserve_order(labels)
    return [c for c in preferred if c in labels] + [c for c in labels if c not in preferred]


def _compute_per_class_metrics_from_predictions_csv(csv_path: str, split: str):
    """Compute per-class one-vs-rest scores from a saved predictions CSV."""
    if not csv_path or not os.path.exists(csv_path):
        return {}

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {}

    if "label" not in df.columns or "pred" not in df.columns:
        return {}

    labels = _prediction_class_labels(df)
    if not labels:
        return {}

    y_true = df["label"].fillna("").astype(str)
    y_pred = df["pred"].fillna("").astype(str)
    prefix = str(split).strip().title()
    out = {}

    for label in labels:
        true_pos = (y_true == label)
        pred_pos = (y_pred == label)
        tp = int((true_pos & pred_pos).sum())
        fp = int((~true_pos & pred_pos).sum())
        fn = int((true_pos & ~pred_pos).sum())
        support = int(true_pos.sum())

        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = (2 * precision * recall / (precision + recall)) if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) else np.nan

        out[f"{prefix} F1 {label}"] = float(f1) if np.isfinite(f1) else np.nan
        out[f"{prefix} Recall {label}"] = float(recall) if np.isfinite(recall) else np.nan
        out[f"{prefix} Precision {label}"] = float(precision) if np.isfinite(precision) else np.nan
        out[f"{prefix} Support {label}"] = support

    return out


def _resolve_split_predictions_csv(log_path: str, split: str):
    """Find train/valid/test predictions CSV from common locations."""
    if not log_path:
        return None

    direct_path = os.path.join(log_path, f"{split}_predictions.csv")
    if os.path.exists(direct_path):
        return direct_path

    metadata_path = _resolve_predictions_csv_from_metadata(log_path, split)
    if metadata_path:
        return metadata_path

    return _resolve_predictions_csv_from_models_csv(log_path, split)


def _load_split_mcc_metrics(log_path: str):
    """Load train/valid/test MCC and AUC from run artifacts when available."""
    empty = {
        "train_mcc": np.nan,
        "valid_mcc": np.nan,
        "test_mcc": np.nan,
        "train_auc": np.nan,
        "valid_auc": np.nan,
        "test_auc": np.nan,
    }

    if not log_path:
        return empty

    summary_candidates = [os.path.join(log_path, "run_summary.json")]
    run_metadata_path = os.path.join(log_path, "run_metadata.json")

    try:
        if os.path.exists(run_metadata_path):
            with open(run_metadata_path, "r", encoding="utf-8") as f:
                run_metadata = json.load(f)
            original_log_path = run_metadata.get("complete_log_path")
            if original_log_path:
                summary_candidates.append(os.path.join(original_log_path, "run_summary.json"))
    except Exception:
        pass

    out = empty.copy()

    # First: get MCC, and AUC too if already saved in run_summary.json
    for summary_path in summary_candidates:
        try:
            if not summary_path or not os.path.exists(summary_path):
                continue

            with open(summary_path, "r", encoding="utf-8") as f:
                payload = json.load(f)

            best_values = payload.get("best_values") or {}

            out.update({
                "train_mcc": best_values.get("train", {}).get("mcc", np.nan),
                "valid_mcc": best_values.get("valid", {}).get("mcc", np.nan),
                "test_mcc": best_values.get("test", {}).get("mcc", np.nan),

                # These will work if you later save auc directly in run_summary.json
                "train_auc": best_values.get("train", {}).get("auc", np.nan),
                "valid_auc": best_values.get("valid", {}).get("auc", np.nan),
                "test_auc": best_values.get("test", {}).get("auc", np.nan),
            })
            break
        except Exception:
            continue

    # Second: compute AUC and per-class scores from saved prediction CSVs.
    for split in ["train", "valid", "test"]:
        key = f"{split}_auc"
        csv_path = _resolve_split_predictions_csv(log_path, split)

        if pd.isna(out.get(key, np.nan)):
            # Also check original_log_path if needed
            if csv_path is None:
                try:
                    if os.path.exists(run_metadata_path):
                        with open(run_metadata_path, "r", encoding="utf-8") as f:
                            run_metadata = json.load(f)
                        original_log_path = run_metadata.get("complete_log_path")
                        if original_log_path:
                            csv_path = _resolve_split_predictions_csv(original_log_path, split)
                except Exception:
                    pass

            out[key] = _compute_auc_from_predictions_csv(csv_path)

        if csv_path is not None:
            out.update(_compute_per_class_metrics_from_predictions_csv(csv_path, split))

    return out


def _compute_basic_prediction_metrics(csv_path: str, split: str) -> dict:
    if not csv_path or not os.path.exists(csv_path):
        return {}
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {}
    if "label" not in df.columns or "pred" not in df.columns:
        return {}

    y_true = df["label"].fillna("").astype(str)
    y_pred = df["pred"].fillna("").astype(str)
    prefix = str(split).strip().lower()
    out = {}
    try:
        from sklearn.metrics import accuracy_score, matthews_corrcoef

        out[f"{prefix}_mcc"] = float(matthews_corrcoef(y_true, y_pred))
        out[f"{prefix}_accuracy"] = float(accuracy_score(y_true, y_pred))
    except Exception:
        pass
    out[f"{prefix}_auc"] = _compute_auc_from_predictions_csv(csv_path)
    out.update(_compute_per_class_metrics_from_predictions_csv(csv_path, split))
    return out


def _run_artifact_cache_from_predictions(_args) -> dict:
    """Build a minimal learned-head cache from a completed training run folder.

    Paper reproduction runs save the final model and prediction CSVs, but may not
    have a separate knn_optimization_cache.pkl. In that case the trained KNN head
    can still be represented from the run's saved params and predictions.
    """
    candidate_paths = []
    for attr in ["log_path", "complete_log_path", "best_model_dir", "source_run_log_path", "model_dir"]:
        value = getattr(_args, attr, None)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() not in {"none", "nan", "null"} and text not in candidate_paths:
            candidate_paths.append(text)

    for log_path in candidate_paths:
        if os.path.isfile(log_path):
            log_path = os.path.dirname(log_path)
        if not os.path.isdir(log_path):
            continue

        summary_path = os.path.join(log_path, "run_summary.json")
        metadata_path = os.path.join(log_path, "run_metadata.json")
        summary = {}
        metadata = {}
        try:
            if os.path.exists(summary_path):
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary = json.load(f) or {}
        except Exception:
            summary = {}
        try:
            if os.path.exists(metadata_path):
                with open(metadata_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f) or {}
        except Exception:
            metadata = {}

        params = summary.get("params") if isinstance(summary, dict) else {}
        if not isinstance(params, dict):
            params = {}
        optimized_params = metadata.get("optimized_params") if isinstance(metadata, dict) else {}
        if not isinstance(optimized_params, dict):
            optimized_params = {}

        k_val = (
            params.get("n_neighbors")
            or optimized_params.get("n_neighbors")
            or getattr(_args, "n_neighbors", 1)
            or 1
        )
        try:
            k_val = int(float(k_val))
        except Exception:
            k_val = 1

        n_aug = params.get("n_aug") or optimized_params.get("n_aug") or 0
        try:
            n_aug = int(float(n_aug))
        except Exception:
            n_aug = 0

        metrics = {"k": k_val, "details": f"Recovered from saved predictions in {log_path}"}
        for split in ["train", "valid", "test"]:
            metrics.update(_compute_basic_prediction_metrics(_resolve_split_predictions_csv(log_path, split), split))

        if pd.isna(metrics.get("valid_mcc", np.nan)):
            best_mcc = summary.get("best_mcc") if isinstance(summary, dict) else None
            try:
                metrics["valid_mcc"] = float(best_mcc)
            except Exception:
                pass
        if pd.isna(metrics.get("valid_accuracy", np.nan)):
            best_acc = summary.get("best_acc") if isinstance(summary, dict) else None
            try:
                metrics["valid_accuracy"] = float(best_acc)
            except Exception:
                pass

        if pd.isna(metrics.get("valid_mcc", np.nan)):
            continue

        return {
            n_aug: {
                "head_cache_version": "run_artifact_fallback",
                "train_datasets": getattr(_args, "train_datasets", None),
                "valid_dataset": getattr(_args, "valid_dataset", None),
                "test_dataset": getattr(_args, "test_dataset", None),
                "knn": {"mcc_per_k": [metrics]},
                "prototypes": {},
                "baselines": {},
                "best_k": k_val,
                "best_mcc": metrics.get("valid_mcc"),
                "best_config": str(k_val),
                "best_head_metrics": metrics,
            }
        }

    return {}


def get_split_mcc_metrics(log_path: str):
    """Return cached train/valid/test MCC metrics for a given model log path."""
    if not log_path:
        return None
    cache = st.session_state.setdefault('leaderboard_split_mcc_cache', {})
    if log_path in cache:
        return cache[log_path]
    metrics = _load_split_mcc_metrics(log_path)
    cache[log_path] = metrics
    return metrics


def _load_run_n_aug(log_path: str):
    """Load the effective n_aug value for a best-model folder from saved metadata."""
    if not log_path:
        return np.nan

    run_metadata_path = os.path.join(log_path, 'run_metadata.json')
    summary_candidates = [os.path.join(log_path, 'run_summary.json')]

    try:
        if os.path.exists(run_metadata_path):
            with open(run_metadata_path, 'r', encoding='utf-8') as f:
                run_metadata = json.load(f)

            optimized_n_aug = (run_metadata.get('optimized_params') or {}).get('n_aug')
            if optimized_n_aug is not None:
                return optimized_n_aug

            args_n_aug = (run_metadata.get('args') or {}).get('n_aug')
            if args_n_aug is not None:
                return args_n_aug

            original_log_path = run_metadata.get('complete_log_path')
            if original_log_path:
                summary_candidates.append(os.path.join(original_log_path, 'run_summary.json'))
    except Exception:
        pass

    for summary_path in summary_candidates:
        try:
            if not summary_path or not os.path.exists(summary_path):
                continue
            with open(summary_path, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            params = payload.get('params') or {}
            if params.get('n_aug') is not None:
                return params.get('n_aug')
        except Exception:
            continue

    return np.nan


def get_run_n_aug(log_path: str):
    """Return cached n_aug metadata for a given model log path."""
    if not log_path:
        return np.nan
    cache = st.session_state.setdefault('leaderboard_n_aug_cache', {})
    if log_path in cache:
        return cache[log_path]
    value = _load_run_n_aug(log_path)
    cache[log_path] = value
    return value


def _load_run_split_config(log_path: str) -> dict:
    if not log_path:
        return {}

    candidates = [
        os.path.join(log_path, "run_summary.json"),
        os.path.join(log_path, "run_metadata.json"),
    ]
    try:
        metadata_path = os.path.join(log_path, "run_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            original_log_path = metadata.get("complete_log_path")
            if original_log_path:
                candidates.extend([
                    os.path.join(original_log_path, "run_summary.json"),
                    os.path.join(original_log_path, "run_metadata.json"),
                ])
    except Exception:
        pass

    for path in candidates:
        try:
            if not path or not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            split_config = payload.get("split_config") or {}
            args_payload = payload.get("args") or {}
            out = {
                "train_datasets": split_config.get("train_datasets") or args_payload.get("train_datasets"),
                "valid_dataset": split_config.get("valid_dataset") or args_payload.get("valid_dataset"),
                "test_dataset": split_config.get("test_dataset") or args_payload.get("test_dataset"),
            }
            if any(out.values()):
                out["train_datasets"] = normalize_train_datasets(out.get("train_datasets"))
                out["valid_dataset"] = str(out.get("valid_dataset") or "").strip()
                out["test_dataset"] = str(out.get("test_dataset") or "").strip()
                if not out["train_datasets"]:
                    out["train_datasets"] = normalize_train_datasets(LEGACY_TRAIN_DATASETS)
                if not out["valid_dataset"]:
                    out["valid_dataset"] = LEGACY_VALID_DATASET
                if not out["test_dataset"]:
                    out["test_dataset"] = out["valid_dataset"]
                out["split_config_key"] = split_config_key(
                    out["train_datasets"],
                    out["valid_dataset"],
                    out["test_dataset"],
                )
                return out
        except Exception:
            continue
    return legacy_split_config()


def get_model_split_config(log_path: str) -> dict:
    if not log_path:
        return {}
    cache = st.session_state.setdefault("leaderboard_split_config_cache", {})
    if log_path in cache:
        return cache[log_path]
    value = _load_run_split_config(log_path)
    cache[log_path] = value
    return value


# ---- Model Selection Key Generation ---- #

def _normalize_value(v):
    """Normalize values to stable strings for key generation."""
    try:
        if v is None:
            return ""
        if isinstance(v, float) and math.isnan(v):
            return ""
        if isinstance(v, (np.floating,)) and np.isnan(v):
            return ""
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            if float(v).is_integer():
                return str(int(v))
            s = ("%g" % float(v)).strip()
            return s.lower()
        s = str(v).strip()
        if s.lower() in {"", "nan", "none", "null", "<na>"}:
            return ""
        return s.lower()
    except Exception:
        return ""


def _model_run_identity(row_dict: dict) -> str:
    """Return the strongest available identity for one trained run/trial."""
    for key in ("Artifact ID", "artifact_id", "UUID", "uuid"):
        value = _normalize_value(row_dict.get(key))
        if value:
            return f"artifact:{value}"

    for key in (
        "Artifact Log Path",
        "Best Model Dir",
        "best_model_dir",
        "Source Run Path",
        "source_run_log_path",
        "Log Path",
        "log_path",
    ):
        value = _normalize_value(row_dict.get(key))
        if value:
            normalized_path = value.replace(chr(92), "/")
            return f"path:{normalized_path}"

    for key in ("Registry ID", "DB Model ID", "model_id", "id"):
        value = _normalize_value(row_dict.get(key))
        if value:
            return f"registry:{value}"

    exp_id = _normalize_value(row_dict.get("exp ID", row_dict.get("exp_id", row_dict.get("run_tag"))))
    trial = _normalize_value(row_dict.get("Trial", row_dict.get("trial_index")))
    if exp_id or trial:
        return f"experiment:{exp_id}|trial:{trial}"
    return ""


def _make_model_selection_key(row_dict: dict) -> str:
    """Create a stable key for one concrete trained model/run.

    Hyperparameters alone are not unique: Optuna trials can share the same
    displayed configuration while still having different checkpoints and
    sampled optimizer settings.  Append run identity whenever it is available
    so every trained trial remains independently selectable.
    """
    parts = [
        _normalize_value(row_dict.get("Model Name", "")),
        _normalize_value(row_dict.get("NSize", "")),
        _normalize_value(row_dict.get("FGSM", "")),
        _normalize_value(row_dict.get("Prototypes", "")),
        _normalize_value(row_dict.get("NPos", "")),
        _normalize_value(row_dict.get("NNeg", "")),
        _normalize_value(row_dict.get("DLoss", "")),
        _normalize_value(row_dict.get("Dist_Fct", "")),
        _normalize_value(row_dict.get("Classif_Loss", "")),
        _normalize_value(row_dict.get("N_Calibration", "")),
        _normalize_value(row_dict.get("Normalize", "")),
        _normalize_value(row_dict.get("N_Neighbors", "")),
        _normalize_value(row_dict.get("train_datasets", row_dict.get("Train Datasets", ""))),
        _normalize_value(row_dict.get("valid_dataset", row_dict.get("Valid Dataset", ""))),
        _normalize_value(row_dict.get("test_dataset", row_dict.get("Test Dataset", ""))),
    ]
    run_identity = _model_run_identity(row_dict)
    if run_identity:
        parts.append(run_identity)
    return "|".join(parts)


def _blank_model_identifier(value) -> bool:
    try:
        if value is None or pd.isna(value):
            return True
    except Exception:
        pass
    return str(value).strip().lower() in {"", "none", "nan", "<na>"}


def _int_model_identifier(value):
    if _blank_model_identifier(value):
        return None
    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def stable_model_id_for_row(row_dict: dict) -> int:
    """Return a stable numeric display id for a model row."""
    registry_id = _int_model_identifier(
        row_dict.get("Registry ID")
        if "Registry ID" in row_dict
        else row_dict.get("DB Model ID", row_dict.get("model_id", row_dict.get("id")))
    )
    if registry_id is not None:
        return registry_id

    selection_key = _make_model_selection_key(row_dict)
    digest = hashlib.sha1(selection_key.encode("utf-8")).hexdigest()
    return 900_000_000 + (int(digest[:10], 16) % 99_000_000)


def assign_stable_model_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Populate stable `Model ID` values while preserving DB ids as `Registry ID`."""
    if df is None or df.empty:
        return df

    out = df.copy()
    if "Registry ID" not in out.columns:
        if "Model ID" in out.columns:
            out["Registry ID"] = out["Model ID"]
        else:
            out["Registry ID"] = pd.NA

    used_ids = set()
    model_ids = []
    for _, row in out.iterrows():
        row_dict = row.to_dict()
        model_id = stable_model_id_for_row(row_dict)
        while model_id in used_ids:
            model_id += 1
        used_ids.add(model_id)
        model_ids.append(model_id)

    out["Model ID"] = model_ids
    return out


def _lookup_model_number(mapping_rd: dict, model_number_map: dict) -> str:
    """Resolve the model number from the map with graceful fallback."""
    # First, attempt exact match
    exact_key = _make_model_selection_key(mapping_rd)
    num = model_number_map.get(exact_key)
    if num is not None:
        return num

    # Fallback: fuzzy match on all fields except N_Neighbors
    expected_parts_wo_neighbors = [
        _normalize_value(mapping_rd.get("Model Name", "")),
        _normalize_value(mapping_rd.get("NSize", "")),
        _normalize_value(mapping_rd.get("FGSM", "")),
        _normalize_value(mapping_rd.get("Prototypes", "")),
        _normalize_value(mapping_rd.get("NPos", "")),
        _normalize_value(mapping_rd.get("NNeg", "")),
        _normalize_value(mapping_rd.get("DLoss", "")),
        _normalize_value(mapping_rd.get("Dist_Fct", "")),
        _normalize_value(mapping_rd.get("Classif_Loss", "")),
        _normalize_value(mapping_rd.get("N_Calibration", "")),
        _normalize_value(mapping_rd.get("Normalize", "")),
    ]
    want_neighbors = _normalize_value(mapping_rd.get("N_Neighbors", ""))

    for k, v in model_number_map.items():
        parts = k.split("|")
        if len(parts) < 12:
            continue
        if parts[:11] == expected_parts_wo_neighbors:
            if want_neighbors == "":
                return v
            if parts[11] == want_neighbors:
                return v

    return "?"


def _ensure_model_number_map(cursor):
    """Ensure model_number_map and best_models_table exist in session state."""
    active_metric = get_model_order_metric()
    model_number_map = st.session_state.get('model_number_map', {})
    best_models_table = st.session_state.get('best_models_table', None)
    cached_metric = st.session_state.get("best_models_table_metric")
    if model_number_map and best_models_table is not None and cached_metric == active_metric:
        try:
            cached_df = sort_dataframe_by_model_metric(pd.DataFrame(best_models_table)).reset_index(drop=True)
            cached_df = ensure_calibration_alias_columns(cached_df)
            cached_df["#"] = np.arange(1, len(cached_df) + 1)
            refreshed_map = {}
            for _, row in cached_df.iterrows():
                rd = row.to_dict()
                refreshed_map[_make_model_selection_key(rd)] = rd.get("#", "?")
            st.session_state['model_number_map'] = refreshed_map
            st.session_state['best_models_table'] = cached_df.copy()
            return refreshed_map, cached_df.copy()
        except Exception:
            return model_number_map, best_models_table
    if cached_metric is not None and cached_metric != active_metric:
        model_number_map = {}
        best_models_table = None
        st.session_state.pop('model_number_map', None)
        st.session_state.pop('best_models_table', None)
        st.session_state.pop('best_models_table_metric', None)

    try:
        from otitenet.app.pages.leaderboard import load_best_models_table

        active_task = st.session_state.get("production_task")
        leaderboard_df = load_best_models_table(cursor, task=active_task)
        leaderboard_df = apply_selection_keys_to_models_df(
            leaderboard_df,
            st.session_state.get("top_models_filtered_selection_keys"),
            filters_active=bool(st.session_state.get("top_models_filters_active")),
        )
        if leaderboard_df is not None and not leaderboard_df.empty:
            refreshed_map = {}
            for _, row in leaderboard_df.iterrows():
                rd = row.to_dict()
                refreshed_map[_make_model_selection_key(rd)] = rd.get("#", "?")
            st.session_state['model_number_map'] = refreshed_map
            st.session_state['best_models_table'] = leaderboard_df.copy()
            st.session_state['best_models_table_metric'] = active_metric
            return refreshed_map, leaderboard_df.copy()
    except Exception:
        pass

    try:
        try:
            cursor.execute(
                """
                 SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct,
                     classif_loss, n_calibration, accuracy, mcc, normalize, n_neighbors, log_path, model_rank,
                     prototype_strategy, prototype_components, test_mcc, valid_auc, test_auc,
                     train_datasets, valid_dataset, test_dataset, split_config_key,
                     artifact_id, best_model_dir, source_run_log_path
                FROM best_models_registry
                ORDER BY (model_rank IS NULL) ASC, model_rank ASC, mcc DESC
                """
            )
            model_rows = cursor.fetchall()
        except Exception:
            cursor.execute(
                """
                 SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct,
                     classif_loss, n_calibration, accuracy, mcc, normalize, n_neighbors, log_path, model_rank,
                     prototype_strategy, prototype_components, test_mcc, valid_auc, test_auc,
                     train_datasets, valid_dataset, test_dataset, split_config_key
                FROM best_models_registry
                ORDER BY (model_rank IS NULL) ASC, model_rank ASC, mcc DESC
                """
            )
            model_rows = [tuple(list(row) + [None, None, None]) for row in (cursor.fetchall() or [])]
        use_db_rank = True
    except Exception:
        try:
            try:
                cursor.execute(
                    """
                     SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct,
                         classif_loss, n_calibration, accuracy, mcc, normalize, n_neighbors, log_path,
                         prototype_strategy, prototype_components, test_mcc, valid_auc, test_auc,
                         train_datasets, valid_dataset, test_dataset, split_config_key,
                         artifact_id, best_model_dir, source_run_log_path
                    FROM best_models_registry
                    ORDER BY mcc DESC
                    """
                )
                model_rows = cursor.fetchall()
            except Exception:
                cursor.execute(
                    """
                     SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct,
                         classif_loss, n_calibration, accuracy, mcc, normalize, n_neighbors, log_path,
                         prototype_strategy, prototype_components, test_mcc, valid_auc, test_auc,
                         train_datasets, valid_dataset, test_dataset, split_config_key
                    FROM best_models_registry
                    ORDER BY mcc DESC
                    """
                )
                model_rows = [tuple(list(row) + [None, None, None]) for row in (cursor.fetchall() or [])]
        except Exception:
            cursor.execute(
                """
                 SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg, dloss, dist_fct,
                     classif_loss, n_calibration, accuracy, mcc, normalize, n_neighbors, log_path,
                     prototype_strategy, prototype_components, test_mcc, valid_auc, test_auc
                FROM best_models_registry
                ORDER BY mcc DESC
                """
            )
            model_rows = [tuple(list(row) + [None, None, None, None, None, None, None]) for row in (cursor.fetchall() or [])]
        use_db_rank = False

    if not model_rows:
        st.session_state['model_number_map'] = model_number_map
        return model_number_map, best_models_table

    if use_db_rank:
        cols = [
            "Model ID", "Model Name", "NSize", "FGSM", "Prototypes", "NPos", "NNeg", "DLoss", "Dist_Fct",
            "Classif_Loss", "N_Calibration", "Accuracy", "MCC", "Normalize", "N_Neighbors", "Log Path", "#",
            "Proto_Strat", "Proto_Comp", "Test_MCC", "Valid_AUC", "Test_AUC",
            "train_datasets", "valid_dataset", "test_dataset", "split_config_key",
            "Artifact ID", "Best Model Dir", "Source Run Path",
        ]
    else:
        cols = [
            "Model ID", "Model Name", "NSize", "FGSM", "Prototypes", "NPos", "NNeg", "DLoss", "Dist_Fct",
            "Classif_Loss", "N_Calibration", "Accuracy", "MCC", "Normalize", "N_Neighbors", "Log Path",
            "Proto_Strat", "Proto_Comp", "Test_MCC", "Valid_AUC", "Test_AUC",
            "train_datasets", "valid_dataset", "test_dataset", "split_config_key",
            "Artifact ID", "Best Model Dir", "Source Run Path",
        ]
    df = pd.DataFrame(model_rows, columns=cols)
    df = ensure_calibration_alias_columns(df)
    if "Best Model Dir" not in df.columns:
        df["Best Model Dir"] = df.get("Log Path", "")
    if "Source Run Path" not in df.columns:
        df["Source Run Path"] = ""
    for idx, row in df.iterrows():
        preferred = preferred_model_artifact_dir(row.to_dict())
        if preferred:
            df.at[idx, "Artifact Log Path"] = preferred
            df.at[idx, "Log Path"] = preferred
    group_cols = [
        "Model Name", "NSize", "FGSM", "Prototypes", "NPos", "NNeg",
        "DLoss", "Dist_Fct", "Classif_Loss", "N_Calibration", "Normalize", "N_Neighbors",
        "train_datasets", "valid_dataset", "test_dataset",
    ]
    df = dedupe_model_rows(df, group_cols, sort_col="MCC")
    df = df.dropna(subset=["Log Path"])
    df = df[df["Log Path"].astype(str) != ""]
    df = df.reset_index(drop=True)
    df["N_Aug"] = np.nan
    df["Train MCC"] = np.nan
    df["Valid MCC"] = np.nan
    df["Test MCC"] = np.nan
    df["Train AUC"] = np.nan
    df["Valid AUC"] = np.nan
    df["Test AUC"] = np.nan
    for idx, row in df.iterrows():
        df.at[idx, "N_Aug"] = get_run_n_aug(row.get("Log Path"))
        metrics = get_split_mcc_metrics(row.get("Log Path"))
        if metrics:
            df.at[idx, "Train MCC"] = metrics.get('train_mcc', np.nan)
            df.at[idx, "Valid MCC"] = metrics.get('valid_mcc', np.nan)
            df.at[idx, "Test MCC"] = metrics.get('test_mcc', np.nan)
            df.at[idx, "Train AUC"] = metrics.get('train_auc', np.nan)
            df.at[idx, "Valid AUC"] = metrics.get('valid_auc', np.nan)
            df.at[idx, "Test AUC"] = metrics.get('test_auc', np.nan)
            for metric_name, metric_value in metrics.items():
                if " F1 " in metric_name or " Recall " in metric_name or " Precision " in metric_name or " Support " in metric_name:
                    if metric_name not in df.columns:
                        df[metric_name] = np.nan
                    df.at[idx, metric_name] = metric_value
        head_metrics = best_cached_head_metrics_for_model_row(row.to_dict())
        if head_metrics:
            for metric_name, metric_value in head_metrics.items():
                if metric_value is None:
                    continue
                if metric_name not in df.columns:
                    df[metric_name] = np.nan
                df.at[idx, metric_name] = metric_value

    df = sort_dataframe_by_model_metric(df).reset_index(drop=True)
    df = apply_selection_keys_to_models_df(
        df,
        st.session_state.get("top_models_filtered_selection_keys"),
        filters_active=bool(st.session_state.get("top_models_filters_active")),
    )

    df["#"] = np.arange(1, len(df) + 1)
    preferred_metrics = [
        "Accuracy", "MCC",
        "Train MCC", "Valid MCC", "Test MCC",
        "Train AUC", "Valid AUC", "Test AUC",
    ]
    per_class_cols = [
        c for c in df.columns
        if " F1 " in c or " Recall " in c or " Precision " in c or " Support " in c
    ]
    preferred = ["#"] + [c for c in df.columns if c != "#" and c not in preferred_metrics and c not in per_class_cols]
    preferred += [c for c in preferred_metrics if c in df.columns]
    preferred += sorted(per_class_cols)
    preferred += [c for c in df.columns if c not in preferred]
    df = df[preferred]

    model_number_map = {}
    for _, r in df.iterrows():
        rd = r.to_dict()
        selection_key = _make_model_selection_key(rd)
        model_number_map[selection_key] = rd.get("#", "?")

    st.session_state['model_number_map'] = model_number_map
    st.session_state['best_models_table'] = df.copy()
    return model_number_map, df.copy()


def apply_selection_keys_to_models_df(
    df: pd.DataFrame,
    selection_keys,
    filters_active: bool = False,
) -> pd.DataFrame:
    """Filter a model dataframe by stable model selection keys."""
    if df is None or df.empty:
        return df
    if selection_keys is None:
        return df
    if not selection_keys and filters_active:
        return df.iloc[0:0].copy()
    key_set = {str(key) for key in selection_keys}
    mask = df.apply(lambda row: _make_model_selection_key(row.to_dict()) in key_set, axis=1)
    return df[mask].reset_index(drop=True)


_BASELINE_DISPLAY_NAMES = {
    'logreg': 'Logistic Regression',
    'mlp_head': 'MLP Head',
    'ridge': 'Ridge Classifier',
    'naive_bayes': 'Naive Bayes',
    'linear_svc': 'Linear SVC',
    'rbf_svc': 'RBF SVC',
    'random_forest': 'Random Forest',
    'gradient_boosting': 'Gradient Boosting',
    'decision_tree': 'Decision Tree',
    'lda': 'Linear Discriminant',
    'qda': 'Quadratic Discriminant',
}


def split_embedding_view_config(best_config) -> tuple[str, str]:
    """Split ``l2::baseline_logreg`` while preserving legacy raw configs."""
    config = "" if best_config is None else str(best_config).strip()
    if "::" in config:
        view, base = config.split("::", 1)
        if view in {"raw", "l2"}:
            return view, base
    return "raw", config


def apply_embedding_view(values, view: str = "raw"):
    """Apply the same embedding geometry at head training and inference."""
    arr = np.asarray(values)
    if str(view or "raw").lower() == "raw":
        return arr
    if str(view).lower() != "l2":
        raise ValueError(f"Unknown embedding view: {view}")
    arr = np.asarray(arr, dtype=np.float32)
    one_dimensional = arr.ndim == 1
    matrix = arr.reshape(1, -1) if one_dimensional else arr
    norms = np.linalg.norm(matrix, ord=2, axis=1, keepdims=True)
    normalized = matrix / np.maximum(norms, np.finfo(np.float32).eps)
    return normalized.reshape(-1) if one_dimensional else normalized


def format_classifier_config(best_config) -> str:
    """Human-readable label for a learned-embedding classifier config."""
    if best_config is None:
        return "—"
    embedding_view, best_k_str = split_embedding_view_config(best_config)
    if not best_k_str:
        return "—"
    if best_k_str.startswith('protot_'):
        parts = best_k_str.split('_')
        strategy = parts[1] if len(parts) > 1 else 'unknown'
        n_comp = parts[2] if len(parts) > 2 else '?'
        label = f"Prototype: {strategy.upper()} (n_comp={n_comp})"
        return f"{label} [{embedding_view}]"
    if best_k_str.startswith('baseline_'):
        baseline_name = best_k_str.replace('baseline_', '')
        label = _BASELINE_DISPLAY_NAMES.get(baseline_name, baseline_name.replace('_', ' ').title())
        return f"{label} [{embedding_view}]"
    if best_k_str.startswith('kde'):
        return f"KDE ({best_k_str})"
    try:
        k_val = int(float(best_k_str))
        if k_val >= 1:
            return f"KNN (k={k_val}) [{embedding_view}]"
        return best_k_str
    except ValueError:
        return best_k_str


def best_display_classifier_heads(rows: list[dict]) -> list[dict]:
    """Return every available trained head, ordered by validation MCC."""
    if not rows:
        return []

    df = pd.DataFrame(rows)
    if "Valid MCC" not in df.columns:
        return rows

    df["Valid MCC"] = pd.to_numeric(df["Valid MCC"], errors="coerce")
    return df.sort_values("Valid MCC", ascending=False, na_position="last").to_dict("records")


def _row_candidate_log_paths(row_dict: dict) -> list[str]:
    """Return unique model artifact path candidates stored in a registry row."""
    candidates = []
    for key in ["Log Path", "log_path", "Artifact Log Path", "Best Model Dir", "best_model_dir", "Source Run Path", "source_run_log_path"]:
        value = row_dict.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() not in {"none", "nan", "null"} and text not in candidates:
            candidates.append(text)
    return candidates


def _candidate_head_cache_paths_for_row(row_dict: dict) -> list[str]:
    """Return likely knn_optimization_cache.pkl locations for a model row."""
    candidates = []

    def _add(path):
        if not path:
            return
        normalized = os.path.normpath(str(path))
        if normalized not in candidates:
            candidates.append(normalized)

    for path in _row_candidate_log_paths(row_dict):
        cursor_path = path
        if os.path.isfile(cursor_path):
            cursor_path = os.path.dirname(cursor_path)
        _add(os.path.join(cursor_path, "knn_optimization_cache.pkl"))

        parts = cursor_path.replace("\\", "/").split("/")
        for idx, part in enumerate(parts):
            if part.startswith("dist_") or part.startswith("knn"):
                parent = "/".join(parts[:idx])
                _add(os.path.join(parent, "knn_optimization_cache.pkl") if parent else "knn_optimization_cache.pkl")
                break

        parent = cursor_path
        for _ in range(5):
            parent = os.path.dirname(parent)
            if not parent or parent == "." or parent == os.path.dirname(parent):
                break
            _add(os.path.join(parent, "knn_optimization_cache.pkl"))
            _add(os.path.join(parent, "normyes", "knn_optimization_cache.pkl"))
            _add(os.path.join(parent, "normno", "knn_optimization_cache.pkl"))

    return candidates


def _best_head_from_cache_result(result: dict, n_aug=None) -> dict | None:
    best = None
    best_score = float("-inf")

    def _consider(config, metrics):
        nonlocal best, best_score
        if config is None:
            return
        if not isinstance(metrics, dict):
            metrics = {"valid_mcc": metrics}
        score = metric_value_from_mapping(metrics, default=float("-inf"))
        if score <= best_score:
            return
        best_score = score
        best = {
            "config": str(config),
            "label": format_classifier_config(config),
            "n_aug": n_aug,
            "train_mcc": metrics.get("train_mcc"),
            "valid_mcc": metrics.get("valid_mcc", metrics.get("mcc", metrics.get("best_mcc"))),
            "test_mcc": metrics.get("test_mcc"),
            "all_mcc": metrics.get("all_mcc"),
            "valid_accuracy": metrics.get("valid_accuracy"),
            "train_auc": metrics.get("train_auc"),
            "valid_auc": metrics.get("valid_auc", metrics.get("auc")),
            "test_auc": metrics.get("test_auc"),
            "all_auc": metrics.get("all_auc"),
        }

    baselines = result.get("baselines") or {}
    if isinstance(baselines, dict):
        for baseline_name, baseline_data in baselines.items():
            if isinstance(baseline_data, dict):
                _consider(f"baseline_{baseline_name}", baseline_data)

    knn_data = result.get("knn") or {}
    if isinstance(knn_data, dict):
        for idx, item in enumerate(knn_data.get("mcc_per_k", []) or []):
            if isinstance(item, dict):
                _consider(item.get("k", idx + 1), item)
            else:
                _consider(idx + 1, {"valid_mcc": item})

    proto_data = result.get("prototypes") or {}
    if isinstance(proto_data, dict):
        for strategy, strategy_data in proto_data.items():
            if isinstance(strategy_data, dict):
                n_comp = strategy_data.get("best_n_components", 1)
                _consider(f"protot_{strategy}_{n_comp}", strategy_data)

    if result.get("best_config") is not None:
        _consider(result.get("best_config"), result.get("best_head_metrics") or {"valid_mcc": result.get("best_mcc")})
    elif result.get("best_k") is not None:
        _consider(result.get("best_k"), {"valid_mcc": result.get("best_mcc")})

    return best


def _best_cached_head_metrics_from_files(row_dict: dict) -> dict | None:
    best = None
    best_score = float("-inf")
    for cache_path in _candidate_head_cache_paths_for_row(row_dict):
        if not os.path.exists(cache_path):
            continue
        try:
            with open(cache_path, "rb") as f:
                cache = pickle.load(f)
        except Exception:
            continue
        if not isinstance(cache, dict):
            continue
        for n_aug, result in cache.items():
            if not isinstance(result, dict):
                continue
            candidate = _best_head_from_cache_result(result, n_aug=n_aug)
            if not candidate:
                continue
            score = metric_value_from_mapping(candidate, default=float("-inf"))
            if score > best_score:
                best = candidate
                best_score = score
    return best


def best_cached_head_metrics_for_model_row(row_dict: dict, base_args=None) -> dict | None:
    """Load the best persisted learned-head metrics for a model row.

    This intentionally does not depend on Streamlit session state. It lets
    leaderboards recover classifier-head MCC/AUC after an app/session reset
    from the durable knn_optimization_cache.pkl files.
    """
    if not isinstance(row_dict, dict):
        return None

    try:
        from argparse import Namespace
        from otitenet.app.services.embedding_optimization_service import args_from_model_row
    except Exception:
        return None

    base_args = base_args if base_args is not None else Namespace()
    best = None
    best_score = float("-inf")

    candidate_rows = [dict(row_dict)]
    for path in _row_candidate_log_paths(row_dict):
        candidate = dict(row_dict)
        candidate["Log Path"] = path
        candidate_rows.append(candidate)

    seen_paths = set()
    for candidate in candidate_rows:
        path_key = str(candidate.get("Log Path") or "").strip()
        if path_key in seen_paths:
            continue
        seen_paths.add(path_key)
        try:
            model_args = args_from_model_row(base_args, candidate)
            heads = enumerate_classification_heads(model_args, include_all_n_aug=True) or []
        except Exception:
            continue
        for head in heads:
            if not isinstance(head, dict):
                continue
            score = metric_value_from_mapping(head, default=float("-inf"))
            if score > best_score:
                best = dict(head)
                best_score = score

    if best is None:
        best = _best_cached_head_metrics_from_files(row_dict)
    if best is None:
        return None

    config = best.get("config") or best.get("Config")
    metrics = {
        "Config": config,
        "Head Config": config,
        "Head": best.get("label") or best.get("Head") or format_classifier_config(config),
        "Head Family": parse_classifier_config(config).get("family"),
        "Head N Aug": best.get("n_aug", best.get("N Aug")),
        "Train MCC": best.get("train_mcc", best.get("Train MCC")),
        "Valid MCC": best.get("valid_mcc", best.get("Valid MCC", best.get("mcc"))),
        "Test MCC": best.get("test_mcc", best.get("Test MCC")),
        "All MCC": best.get("all_mcc", best.get("All MCC")),
        "Valid Accuracy": best.get("valid_accuracy", best.get("Valid Accuracy")),
        "Train AUC": best.get("train_auc", best.get("Train AUC")),
        "Valid AUC": best.get("valid_auc", best.get("Valid AUC")),
        "Test AUC": best.get("test_auc", best.get("Test AUC")),
        "All AUC": best.get("all_auc", best.get("All AUC")),
    }
    # Keep per-class metrics and confusion matrices with the winning head so
    # downstream summaries can report sensitivity/specificity for that exact
    # MCC-selected classifier.
    metrics.update(_classification_head_extra_metrics(best))
    return metrics


def parse_classifier_config(best_config) -> dict:
    """Return structured metadata for a learned-embedding classifier config."""
    full_config = "" if best_config is None else str(best_config).strip()
    embedding_view, config = split_embedding_view_config(full_config)
    if not config or config in {"None", "nan", "—"}:
        return {"config": full_config, "base_config": config, "embedding_view": embedding_view, "family": "unknown"}

    if config.startswith("protot_"):
        parts = config.split("_")
        strategy = parts[1] if len(parts) > 1 and parts[1] else "mean"
        try:
            components = int(parts[2]) if len(parts) > 2 else 1
        except Exception:
            components = 1
        return {
            "config": full_config,
            "base_config": config,
            "embedding_view": embedding_view,
            "family": "prototype",
            "strategy": strategy,
            "components": max(1, components),
        }

    if config.startswith("baseline_"):
        return {
            "config": full_config,
            "base_config": config,
            "embedding_view": embedding_view,
            "family": "baseline",
            "name": config.replace("baseline_", "", 1),
        }

    if config.startswith("kde"):
        return {"config": full_config, "base_config": config, "embedding_view": embedding_view, "family": "kde"}

    try:
        k_val = int(float(config))
        if k_val >= 1:
            return {"config": full_config, "base_config": str(k_val), "embedding_view": embedding_view, "family": "knn", "k": k_val}
        return {"config": full_config, "base_config": config, "embedding_view": embedding_view, "family": "unknown"}
    except ValueError:
        return {"config": full_config, "base_config": config, "embedding_view": embedding_view, "family": "unknown"}


def _canonical_optimization_cache_file_path(_args) -> str:
    """Legacy parameter-derived cache path retained for read compatibility."""
    params = get_model_params_path(_args)
    parts = params.split('/')
    base_params = '/'.join(parts[:-3]) if len(parts) > 3 else params
    normalize_val = str(getattr(_args, 'normalize', 'no'))
    return os.path.join(
        f'logs/best_models/{_args.task}/{_args.model_name}',
        base_params,
        f'norm{normalize_val}',
        'knn_optimization_cache.pkl',
    )


def _artifact_optimization_cache_file_path(_args) -> str:
    """Return a cache path scoped to one exact checkpoint directory."""
    for attr in ("log_path", "source_run_log_path", "Source Run Path"):
        value = getattr(_args, attr, None)
        try:
            if value is None or pd.isna(value):
                continue
        except Exception:
            pass
        path = str(value or "").strip()
        if not path or path.lower() in {"none", "nan", "null", "—"}:
            continue
        if os.path.isfile(path) or path.lower().endswith((".pth", ".pt")):
            path = os.path.dirname(path)
        return os.path.join(path, "knn_optimization_cache.pkl")
    return ""


def get_optimization_cache_file_path(_args) -> str:
    """Return the checkpoint-local learned-head cache path when provenance exists."""
    return _artifact_optimization_cache_file_path(
        _args
    ) or _canonical_optimization_cache_file_path(_args)


def _optimization_cache_file_paths(_args) -> list[str]:
    """Return split-aware and legacy optimization cache locations for an args namespace."""
    paths = [get_optimization_cache_file_path(_args)]

    proto_comp = getattr(_args, "prototype_components", 1)
    proto_strat = str(getattr(_args, "prototype_strategy", "mean") or "mean")

    def add_path(path: str):
        if path and path not in paths:
            paths.append(path)

    # Old releases shared parameter-derived caches across different source
    # checkpoints. Read those only as a fallback; all new writes are scoped to
    # the exact artifact directory above.
    add_path(_canonical_optimization_cache_file_path(_args))

    # Older mirrored artifacts sometimes stored blank prototype aggregation as
    # `protoagg__1` while current args normalize the missing strategy to `mean`.
    # Check that legacy cache location too.
    for path in list(paths):
        legacy_protoagg = f"protoagg__{proto_comp}"
        current_protoagg = f"protoagg_{proto_strat}_{proto_comp}"
        if current_protoagg in path:
            add_path(path.replace(current_protoagg, legacy_protoagg))

    if bool(getattr(_args, "split_config_in_path", False) or getattr(_args, "_split_config_in_path", False)):
        old_split_flag = getattr(_args, "split_config_in_path", False)
        old_private_flag = getattr(_args, "_split_config_in_path", False)
        try:
            _args.split_config_in_path = False
            _args._split_config_in_path = False
            legacy_path = _canonical_optimization_cache_file_path(_args)
            add_path(legacy_path)
            legacy_protoagg = f"protoagg__{proto_comp}"
            current_protoagg = f"protoagg_{proto_strat}_{proto_comp}"
            if current_protoagg in legacy_path:
                add_path(legacy_path.replace(current_protoagg, legacy_protoagg))
        finally:
            _args.split_config_in_path = old_split_flag
            _args._split_config_in_path = old_private_flag
    return paths


def _cache_result_matches_args_split(result: dict, _args) -> bool:
    target_key = split_config_key(**split_config_values(_args))
    if not target_key.replace("|", "").strip():
        return True

    result_key = split_config_key(
        result.get("train_datasets"),
        result.get("valid_dataset"),
        result.get("test_dataset"),
    )
    if not result_key.replace("|", "").strip():
        return not bool(getattr(_args, "split_config_in_path", False) or getattr(_args, "_split_config_in_path", False))
    return result_key == target_key


def _merge_optimization_cache_entries(
    target_cache: dict,
    source_cache: dict,
    _args=None,
    replace_existing: bool = False,
    allow_no_split_fallback: bool = False,
) -> dict:
    """Merge source cache into target.

    Split-aware cache files are loaded before legacy files. Existing entries
    therefore win by default so older no-split caches cannot override freshly
    retrained split-specific head metrics for the same n_aug.
    """
    if not isinstance(source_cache, dict):
        return target_cache
    for n_aug_key, result in source_cache.items():
        try:
            n_aug_int = int(n_aug_key)
        except Exception:
            continue
        if _args is not None and isinstance(result, dict) and not _cache_result_matches_args_split(result, _args):
            result_key = split_config_key(
                result.get("train_datasets"),
                result.get("valid_dataset"),
                result.get("test_dataset"),
            )
            if not (allow_no_split_fallback and not result_key.replace("|", "").strip()):
                continue
        current = target_cache.get(n_aug_int)
        if current is None:
            target_cache[n_aug_int] = result
            continue
        if not replace_existing:
            continue
        current_mcc = float(current.get('best_mcc', -1)) if isinstance(current, dict) else -1
        new_mcc = float(result.get('best_mcc', -1)) if isinstance(result, dict) else -1
        if new_mcc > current_mcc:
            target_cache[n_aug_int] = result
    return target_cache


@lru_cache(maxsize=256)
def _load_pickle_cache_file_cached(cache_path: str, mtime_ns: int, size: int):
    """Load a pickle cache file with invalidation tied to file metadata."""
    del mtime_ns, size
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


def _load_pickle_cache_file(cache_path: str):
    if not cache_path:
        return None
    try:
        stat = os.stat(cache_path)
    except (OSError, TypeError, ValueError):
        return None
    return _load_pickle_cache_file_cached(cache_path, stat.st_mtime_ns, stat.st_size)


def load_optimization_cache_dict(_args) -> dict:
    """Load merged optimization cache (unified + legacy paths)."""
    import glob
    merged_cache = {}
    cache_dirs = []
    for cache_idx, cache_path in enumerate(_optimization_cache_file_paths(_args)):
        if not cache_path:
            continue
        try:
            cache_dir = os.path.dirname(cache_path)
        except (TypeError, ValueError):
            continue
        if cache_dir not in cache_dirs:
            cache_dirs.append(cache_dir)
        if not os.path.exists(cache_path):
            continue
        try:
            loaded_cache = _load_pickle_cache_file(cache_path)
            if not isinstance(loaded_cache, dict):
                continue
            merged_cache = _merge_optimization_cache_entries(
                merged_cache,
                loaded_cache,
                _args=_args,
                replace_existing=(cache_idx == 0),
                allow_no_split_fallback=(cache_idx > 0),
            )
        except Exception as e:
            print(f"[Cache] Could not load optimization cache {cache_path}: {e}")
    for cache_dir in cache_dirs:
        legacy_pattern = os.path.join(cache_dir, 'dist_*', 'knn*', 'knn_optimization_cache.pkl')
        for legacy_file in glob.glob(legacy_pattern):
            try:
                merged_cache = _merge_optimization_cache_entries(
                    merged_cache,
                    _load_pickle_cache_file(legacy_file),
                    _args=_args,
                    allow_no_split_fallback=True,
                )
            except Exception as e:
                print(f"[Cache] Could not load legacy cache {legacy_file}: {e}")
    
    # Fallback to database if no pickle cache found
    if not merged_cache:
        try:
            from otitenet.app.database import load_learned_embedding_heads
            import streamlit as st
            
            cursor = None
            try:
                if 'db_cursor' in st.session_state:
                    cursor = st.session_state.db_cursor
            except Exception:
                pass
            
            if cursor:
                log_path = getattr(_args, 'log_path', None)
                db_heads = load_learned_embedding_heads(cursor, log_path=log_path)
                if db_heads:
                    # Convert database heads back to cache format
                    merged_cache = _convert_db_heads_to_cache(db_heads, _args)
                    print(f"[Cache] Loaded {len(db_heads)} heads from database as fallback")
        except Exception as e:
            print(f"[Cache] Database fallback failed: {e}")

    if not merged_cache:
        merged_cache = _run_artifact_cache_from_predictions(_args)
    
    return merged_cache


def _convert_db_heads_to_cache(heads: list[dict], _args) -> dict:
    """Convert database heads back to cache format for compatibility."""
    cache = {}
    
    # Group by n_aug
    by_n_aug = {}
    for head in heads:
        n_aug = head.get('n_aug', 0)
        if n_aug not in by_n_aug:
            by_n_aug[n_aug] = []
        by_n_aug[n_aug].append(head)
    
    # Convert to cache format
    for n_aug, n_aug_heads in by_n_aug.items():
        cache_entry = {
            'head_cache_version': 2,
            'train_datasets': n_aug_heads[0].get('train_datasets'),
            'valid_dataset': n_aug_heads[0].get('valid_dataset'),
            'test_dataset': n_aug_heads[0].get('test_dataset'),
            'knn': {'mcc_per_k': []},
            'prototypes': {},
            'baselines': {},
        }
        best_head = None
        best_score = float("-inf")

        def _score_for_head(value):
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        def _remember_best(config, metrics):
            nonlocal best_head, best_score
            score = _score_for_head(metric_value_from_mapping(metrics))
            if score is None:
                score = _score_for_head(metrics.get("valid_mcc", metrics.get("mcc", metrics.get("best_mcc"))))
            if score is None or score <= best_score:
                return
            best_score = score
            best_head = (str(config), dict(metrics))
        
        for head in n_aug_heads:
            config = head.get('config', '')
            family = head.get('family', '')
            valid_mcc = head.get('valid_mcc')
            
            if family == 'knn' or config.isdigit():
                try:
                    k = int(config) if config.isdigit() else 1
                    metrics = {
                        'k': k,
                        'valid_mcc': valid_mcc,
                        'test_mcc': head.get('test_mcc'),
                        'valid_auc': head.get('valid_auc'),
                        'test_auc': head.get('test_auc'),
                    }
                    cache_entry['knn']['mcc_per_k'].append(metrics)
                    _remember_best(k, metrics)
                except Exception:
                    pass
            elif family in ['gmm', 'kmeans', 'mean'] or 'protot' in config:
                config_parts = str(config).lower().split('_')
                if 'gmm' in config_parts:
                    strategy = 'gmm'
                elif 'kmeans' in config_parts:
                    strategy = 'kmeans'
                elif 'mean' in config_parts:
                    strategy = 'mean'
                else:
                    strategy = family if family in ['gmm', 'kmeans', 'mean'] else 'mean'
                n_comp = 1
                if str(config).split('_')[-1].isdigit():
                    n_comp = int(str(config).split('_')[-1])
                elif strategy == 'gmm':
                    n_comp = 2
                
                if strategy not in cache_entry['prototypes']:
                    cache_entry['prototypes'][strategy] = {}
                proto_config = f"protot_{strategy}_{n_comp}"
                metrics = {
                    'best_mcc': valid_mcc,
                    'valid_mcc': valid_mcc,
                    'best_n_components': n_comp,
                    'train_mcc': head.get('train_mcc'),
                    'test_mcc': head.get('test_mcc'),
                    'valid_auc': head.get('valid_auc'),
                    'test_auc': head.get('test_auc'),
                }
                cache_entry['prototypes'][strategy].update(metrics)
                _remember_best(proto_config, metrics)
            elif 'baseline' in config or family in ['logreg', 'ridge', 'naive_bayes', 'svc', 'random_forest', 'gradient_boosting', 'decision_tree', 'lda', 'qda']:
                baseline_name = family if 'baseline' not in config else config.replace('baseline_', '')
                metrics = {
                    'mcc': valid_mcc,
                    'valid_mcc': valid_mcc,
                    'train_mcc': head.get('train_mcc'),
                    'test_mcc': head.get('test_mcc'),
                    'valid_auc': head.get('valid_auc'),
                    'test_auc': head.get('test_auc'),
                }
                cache_entry['baselines'][baseline_name] = metrics
                _remember_best(f"baseline_{baseline_name}", metrics)
        
        # Set best overall
        if best_head is not None:
            best_config, best_metrics = best_head
            cache_entry['best_mcc'] = best_score
            cache_entry['best_config'] = best_config
            cache_entry['best_head_metrics'] = best_metrics
            cache_entry['best_k'] = best_config
        
        cache[n_aug] = cache_entry
    
    return cache


def load_best_classifier_from_cache(_args):
    """Load the best classifier configuration from the optimization cache.
    
    Returns:
        dict: {
            'best_config': str (e.g. 'baseline_xgboost', '5', 'protot_kmeans_5'),
            'best_mcc': float,
            'n_aug': int,
            'all_results': dict
        } or None if cache not found
    """
    try:
        cache = load_optimization_cache_dict(_args)
        if not cache:
            return None

        best_overall = None
        best_mcc = -1.0
        best_n_aug = 0

        for n_aug, result in cache.items():
            if not isinstance(result, dict):
                continue
            mcc = float(result.get('best_mcc', -1))
            if mcc > best_mcc:
                best_mcc = mcc
                best_overall = result
                best_n_aug = int(n_aug)

        if best_overall:
            best_config = best_overall.get('best_config')
            if best_config is None:
                best_config = best_overall.get('best_k')
        else:
            best_config = None

        if best_config is not None:
            return {
                'best_config': best_config,
                'best_mcc': best_mcc,
                'n_aug': best_n_aug,
                'best_head_metrics': best_overall.get('best_head_metrics'),
                'all_results': best_overall,
            }
    except Exception as e:
        print(f"Error loading optimization cache: {e}")

    return None


def _update_classification_head(
    best_by_config: dict,
    config: str,
    mcc: float,
    details: str = "",
    dedupe_key: str | None = None,
    **metrics,
):
    """Keep the highest-MCC entry per classification-head config key."""
    if config is None or mcc is None:
        return
    try:
        mcc_f = float(mcc)
    except (TypeError, ValueError):
        return
    if mcc_f < 0:
        return
    key = str(dedupe_key if dedupe_key is not None else config)
    current = best_by_config.get(key)
    if current is None or mcc_f > current.get("mcc", -1):
        entry = {"config": str(config), "mcc": mcc_f, "valid_mcc": mcc_f, "details": details}
        entry.update({k: v for k, v in metrics.items() if v is not None})
        best_by_config[key] = entry


def _classification_head_extra_metrics(source: dict | None) -> dict:
    if not isinstance(source, dict):
        return {}
    allowed = {
        "train_mcc",
        "valid_mcc",
        "test_mcc",
        "all_mcc",
        "train_accuracy",
        "valid_accuracy",
        "test_accuracy",
        "train_auc",
        "valid_auc",
        "test_auc",
        "all_auc",
        "ece",
        "brier",
        "valid_ece",
        "valid_brier",
        "train_confusion_matrix",
        "train_confusion_labels",
        "valid_confusion_matrix",
        "valid_confusion_labels",
        "test_confusion_matrix",
        "test_confusion_labels",
    }
    out = {}
    for key, value in source.items():
        if (
            key in allowed
            or " F1 " in str(key)
            or " Recall " in str(key)
            or " Precision " in str(key)
            or " Support " in str(key)
        ):
            out[key] = value
    return out


def enumerate_classification_heads(_args, include_all_n_aug: bool = False):
    """List classification heads from the learned-embedding optimization cache.

    Returns one entry per approach by default (best validation MCC across n_aug),
    or one entry per approach+n_aug when include_all_n_aug=True.
    Each item: {config, label, mcc, details}.
    """
    from otitenet.app.services.repeat_recommendations import heads_for_repeats
    if not getattr(_args, '_single_repeat_head_read', False):
        import copy
        def enumerate_one(member_args, all_aug):
            member_args = copy.copy(member_args)
            member_args._single_repeat_head_read = True
            return enumerate_classification_heads(member_args, include_all_n_aug=all_aug)
        repeated = heads_for_repeats(_args, enumerate_one, include_all_n_aug)
        if repeated is not None:
            return repeated
    cache = load_optimization_cache_dict(_args)
    if not cache:
        return []

    best_by_config = {}

    cache_items = []
    for n_aug_val, cached_result in cache.items():
        if not isinstance(cached_result, dict):
            continue
        views = cached_result.get("embedding_views") or {}
        if isinstance(views, dict) and views:
            for view, view_result in views.items():
                if not isinstance(view_result, dict):
                    continue
                merged = dict(cached_result)
                merged.update(view_result)
                merged["_embedding_view"] = str(view)
                merged["_embedding_view_explicit"] = True
                cache_items.append((n_aug_val, merged))
        else:
            legacy = dict(cached_result)
            legacy["_embedding_view"] = "raw"
            legacy["_embedding_view_explicit"] = False
            cache_items.append((n_aug_val, legacy))

    for n_aug_val, result in cache_items:
        if not isinstance(result, dict):
            continue
        try:
            n_aug = int(n_aug_val)
        except (TypeError, ValueError):
            n_aug = n_aug_val
        head_cache_version = result.get("head_cache_version")
        embedding_view = str(result.get("_embedding_view", "raw"))
        config_prefix = f"{embedding_view}::" if result.get("_embedding_view_explicit") else ""
        split_metrics = {
            "train_datasets": result.get("train_datasets"),
            "valid_dataset": result.get("valid_dataset"),
            "test_dataset": result.get("test_dataset"),
        }

        knn_data = result.get("knn", {}) or {}
        mcc_list = knn_data.get("mcc_per_k", []) or []
        for k_idx, item in enumerate(mcc_list):
            if isinstance(item, dict):
                k_val = item.get("k", k_idx + 1)
                mcc_val = item.get("valid_mcc", item.get("mcc"))
            elif isinstance(item, (int, float)):
                k_val = k_idx + 1
                mcc_val = item
            else:
                continue
            if mcc_val is not None:
                config = f"{config_prefix}{int(k_val)}"
                _update_classification_head(
                    best_by_config,
                    config,
                    mcc_val,
                    f"view={embedding_view}, k={int(k_val)}, n_aug={n_aug}",
                    dedupe_key=f"{config}|n_aug={n_aug}" if include_all_n_aug else config,
                    n_aug=n_aug,
                    head_cache_version=head_cache_version,
                    **_classification_head_extra_metrics(item),
                    **split_metrics,
                )

        best_k_overall = result.get("best_k")
        best_mcc_overall = result.get("best_mcc")
        if isinstance(best_k_overall, (int, float)) and best_mcc_overall is not None:
            if not mcc_list:
                _update_classification_head(
                    best_by_config,
                    f"{config_prefix}{int(best_k_overall)}",
                    best_mcc_overall,
                    f"view={embedding_view}, k={int(best_k_overall)}, n_aug={n_aug}",
                    dedupe_key=(f"{config_prefix}{int(best_k_overall)}|n_aug={n_aug}" if include_all_n_aug else f"{config_prefix}{int(best_k_overall)}"),
                    n_aug=n_aug,
                    head_cache_version=head_cache_version,
                    **split_metrics,
                )

        proto_data = result.get("prototypes", {}) or {}
        for strategy in ("mean", "kmeans", "gmm"):
            strat_data = proto_data.get(strategy, {}) or {}
            mcc_val = strat_data.get("best_mcc")
            if mcc_val is None:
                continue
            n_comp = strat_data.get("best_n_components", 1)
            config = f"{config_prefix}protot_{strategy}_{n_comp}"
            _update_classification_head(
                best_by_config,
                config,
                mcc_val,
                f"view={embedding_view}, n_comp={n_comp}, n_aug={n_aug}",
                dedupe_key=f"{config}|n_aug={n_aug}" if include_all_n_aug else config,
                n_aug=n_aug,
                head_cache_version=head_cache_version,
                **_classification_head_extra_metrics(strat_data),
                **split_metrics,
            )

        baseline_data = result.get("baselines", {}) or {}
        if not isinstance(baseline_data, dict):
            baseline_data = {}
        for baseline_name in _BASELINE_DISPLAY_NAMES:
            if baseline_name in ("label_map", "label_encoder"):
                continue
            b_data = baseline_data.get(baseline_name, {}) or {}
            if not isinstance(b_data, dict):
                continue
            mcc_val = b_data.get("mcc")
            if mcc_val is None:
                continue
            config = f"{config_prefix}baseline_{baseline_name}"
            _update_classification_head(
                best_by_config,
                config,
                mcc_val,
                f"view={embedding_view}, n_aug={n_aug}",
                dedupe_key=f"{config}|n_aug={n_aug}" if include_all_n_aug else config,
                n_aug=n_aug,
                head_cache_version=head_cache_version,
                **_classification_head_extra_metrics(b_data),
                **split_metrics,
            )

    heads = []
    for entry in best_by_config.values():
        cfg = entry["config"]
        head = {
            "config": cfg,
            "label": format_classifier_config(cfg),
            "embedding_view": split_embedding_view_config(cfg)[0],
            "mcc": entry["mcc"],
            "valid_mcc": entry.get("valid_mcc", entry["mcc"]),
            "train_mcc": entry.get("train_mcc"),
            "test_mcc": entry.get("test_mcc"),
            "valid_auc": entry.get("valid_auc"),
            "train_auc": entry.get("train_auc"),
            "test_auc": entry.get("test_auc"),
            "n_aug": entry.get("n_aug"),
            "head_cache_version": entry.get("head_cache_version"),
            "train_datasets": entry.get("train_datasets"),
            "valid_dataset": entry.get("valid_dataset"),
            "test_dataset": entry.get("test_dataset"),
            "details": entry.get("details", ""),
        }
        head.update(_classification_head_extra_metrics(entry))
        heads.append(head)
    return sorted(heads, key=lambda h: h["mcc"], reverse=True)


def resolve_best_classifier_config(_args, use_optimized: bool = True):
    """Resolve classifier config from optimization cache or training n_neighbors."""
    default = str(getattr(_args, "n_neighbors", 1))
    if not use_optimized:
        return default
    heads = enumerate_classification_heads(_args)
    if heads:
        return heads[0]["config"]
    from otitenet.app.services.repeat_recommendations import repeat_members
    if not repeat_members(_args).empty:
        raise ValueError('No head has complete validation scores across all repeats')
    best_info = load_best_classifier_from_cache(_args)
    if best_info and best_info.get("best_config") is not None:
        return str(best_info["best_config"])
    return default


def get_model_cache_key(args):
    """Build a stable cache key for the current model selection.
    
    This key is used to cache artifacts like fitted KNN classifiers, embeddings, etc.
    that depend on the specific model and configuration.
    
    Args:
        args: Arguments namespace with model configuration parameters
        
    Returns:
        str: Stable cache key combining all model/config parameters
        
    Example:
        key = get_model_cache_key(args)
        if key in cache:
            knn = cache[key]['knn']
    """
    params = [
        str(getattr(args, 'path', '')),
        str(getattr(args, 'device', 'cpu')),
        str(getattr(args, 'model_name', '')),
        str(getattr(args, 'new_size', 224)),
        str(getattr(args, 'fgsm', 0)),
        str(getattr(args, 'prototypes_to_use', 'combined')),
        str(getattr(args, 'n_positives', 1)),
        str(getattr(args, 'n_negatives', 1)),
        str(getattr(args, 'dloss', 'arcface')),
        str(getattr(args, 'dist_fct', 'euclidean')),
        str(getattr(args, 'classif_loss', 'ce')),
        str(getattr(args, 'n_calibration', 0)),
        str(getattr(args, 'normalize', 'no')),
        str(getattr(args, 'n_neighbors', 5)),
        str(
            getattr(args, 'classification_head_config', None)
            or getattr(args, 'best_classifier_config', None)
            or getattr(args, 'head_config', None)
            or ''
        ),
    ]
    return "|".join(params)
