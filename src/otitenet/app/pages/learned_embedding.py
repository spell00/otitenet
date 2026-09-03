
# /home/simon/otitenet/otitenet/app/pages/learned_embedding.py

from __future__ import annotations

import os
import pickle
import re
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from matplotlib import pyplot as plt

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from otitenet.app.display_metrics import _arrow_safe_dataframe
from otitenet.app.model_loading import load_model_and_prototypes
from otitenet.app.model_loading import clear_cached_model, resolve_model_paths
from otitenet.app.utils_dataset_names import get_short_dataset_name, get_short_dataset_names
from otitenet.app.utils import (
    attach_task_column,
    inference_train_sample_count_from_row,
    enumerate_classification_heads,
    filter_models_df_by_task,
    format_classifier_config,
    get_model_params_path,
    get_optimization_cache_file_path,
    load_optimization_cache_dict,
    fold_from_model_row,
    repeat_from_model_row,
    support_label_from_model_row,
    _resolve_split_predictions_csv,
    split_config_key,
    split_combo_key_from_row,
    split_combo_key_to_values,
)
from otitenet.app.services.embedding_optimization_service import (
    args_from_model_row,
    fetch_best_model_rows,
)
from otitenet.logging.metrics import MCC
from otitenet.data.labels import labels_for_task
from otitenet.utils.encoding_utils import (
    compute_prototypes_by_strategy,
    flatten_prototype_dict,
)


BASELINE_DISPLAY_NAMES = {
    "logreg": "Logistic Regression",
    "ridge": "Ridge Classifier",
    "naive_bayes": "Naive Bayes",
    "linear_svc": "Linear SVC",
    "rbf_svc": "RBF SVC",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "decision_tree": "Decision Tree",
    "lda": "Linear Discriminant",
    "qda": "Quadratic Discriminant",
}

LEARNED_HEAD_CACHE_VERSION = 3


# -------------------------------------------------
# Display helpers from your current page
# -------------------------------------------------

def _safe_float(x):
    try:
        if x is None:
            return None
        val = float(x)
        if pd.isna(val):
            return None
        return val
    except Exception:
        return None


def _is_blank_value(value) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    text = str(value).strip()
    return text == "" or text.lower() in {"none", "nan", "null"}


def _first_nonblank(*values):
    for value in values:
        if not _is_blank_value(value):
            return value
    return None


def _infer_head_family(config_or_label) -> str:
    text = str(config_or_label or "").lower()

    if text.strip().isdigit():
        return "knn"
    if "knn" in text or "neighbor" in text:
        return "knn"
    if "kmeans" in text or "k-means" in text:
        return "kmeans"
    if "gmm" in text or "gaussian" in text:
        return "gmm"
    if re.search(r"\bmean\b", text):
        return "mean"

    for key in BASELINE_DISPLAY_NAMES:
        if key in text:
            return key

    if "logistic" in text:
        return "logreg"
    if "ridge" in text:
        return "ridge"
    if "forest" in text:
        return "random_forest"
    if "svc" in text or "svm" in text:
        return "linear_svc"

    return "other"


def _family_display_name(family: str) -> str:
    if family == "knn":
        return "KNN"
    if family == "mean":
        return "Mean prototypes"
    if family == "kmeans":
        return "KMeans prototypes"
    if family == "gmm":
        return "GMM prototypes"
    return BASELINE_DISPLAY_NAMES.get(family, family)


def _architecture_from_model_row(model_row, model_args=None) -> str:
    """Apply the app-wide CNN/Siamese convention to a model row."""
    row = model_row if isinstance(model_row, dict) else {}
    def first_architecture_value(*values):
        for value in values:
            if value is None:
                continue
            text = str(value).strip()
            if text and text.lower() not in {"nan", "null", "<na>"}:
                return text
        return ""

    classif_loss = first_architecture_value(
        row.get("Classif_Loss"), row.get("classif_loss"), row.get("loss"),
        getattr(model_args, "classif_loss", None),
    )
    dist_fct = first_architecture_value(
        row.get("Dist_Fct"), row.get("dist_fct"),
        getattr(model_args, "dist_fct", None),
    )
    if str(classif_loss or "").strip().lower() == "ce" and str(
        dist_fct or ""
    ).strip().lower() == "none":
        return "CNN"
    return "Siamese"


def _normalize_head_entry(entry, model_row, model_args=None):
    model_id = (
        model_row.get("Model ID")
        or model_row.get("id")
        or model_row.get("model_id")
    )
    # If model_id is still None, try to get it from the entry itself (e.g., from database-loaded heads)
    if model_id is None and isinstance(entry, dict):
        model_id = entry.get("model_id") or entry.get("Model ID") or entry.get("id")
    model_name = (
        model_row.get("Model Name")
        or model_row.get("model_name")
        or model_row.get("model")
    )
    task = model_row.get("Task") or model_row.get("task") or getattr(model_args, "task", None)
    model_train_mcc = model_row.get("Train MCC") or model_row.get("train_mcc")
    model_valid_mcc = model_row.get("Valid MCC") or model_row.get("valid_mcc") or model_row.get("MCC") or model_row.get("mcc")
    model_test_mcc = model_row.get("Test MCC") or model_row.get("test_mcc")
    inference_train_samples = inference_train_sample_count_from_row(model_row)
    log_path = model_row.get("Log Path") or model_row.get("log_path") or getattr(model_args, "log_path", None)
    fraction_experiment = "inference_fraction" in " ".join(
        str(model_row.get(key, "") or "").lower()
        for key in ("Dataset", "Log Path", "Source Run Path", "exp ID", "exp_id", "run_tag")
    )
    n_calibration = _first_nonblank(
        model_row.get("n_calibration"),
        model_row.get("N_Calibration"),
        model_row.get("N Calibration"),
        getattr(model_args, "n_calibration", None),
    )
    if fraction_experiment and not _is_blank_value(inference_train_samples):
        n_calibration = int(inference_train_samples)
    train_datasets = _first_nonblank(
        model_row.get("train_datasets"),
        model_row.get("Train Datasets"),
        getattr(model_args, "train_datasets", None),
    )
    valid_dataset = _first_nonblank(
        model_row.get("valid_dataset"),
        model_row.get("Valid Dataset"),
        getattr(model_args, "valid_dataset", None),
    )
    test_dataset = _first_nonblank(
        model_row.get("test_dataset"),
        model_row.get("Test Dataset"),
        getattr(model_args, "test_dataset", None),
    )
    architecture = _architecture_from_model_row(model_row, model_args)
    provenance = {
        key: model_row.get(key)
        for key in (
            "Dataset", "Artifact Dataset", "Combo Dataset", "Path", "path",
            "exp ID", "exp_id", "run_tag", "Artifact Log Path",
            "Best Model Dir", "Source Run Path", "Repeat", "Fold", "Support",
        )
        if not _is_blank_value(model_row.get(key))
    }

    n_aug = None

    if not isinstance(entry, dict):
        cfg = str(entry)
        family = _infer_head_family(cfg)
        return {
            **provenance,
            "Model ID": model_id,
            "Task": task,
            "Model": model_name,
            "Architecture": architecture,
            "Inference Train Samples": inference_train_samples,
            "Log Path": log_path,
            "train_datasets": train_datasets,
            "valid_dataset": valid_dataset,
            "test_dataset": test_dataset,
            "Train Datasets": train_datasets,
            "Valid Dataset": valid_dataset,
            "Test Dataset": test_dataset,
            "n_calibration": n_calibration,
            "N_Calibration": n_calibration,
            "N Aug": n_aug,
            "Family": family,
            "Classifier": _family_display_name(family),
            "Head": cfg,
            "Head Origin": "Saved/recalculated head",
            "Config": cfg,
            "Train MCC": None,
            "Valid MCC": None,
            "Test MCC": None,
            "All MCC": None,
            "Valid Accuracy": None,
            "Train AUC": None,
            "Valid AUC": None,
            "Test AUC": None,
            "All AUC": None,
            "Model Train MCC": _safe_float(model_train_mcc),
            "Model Valid MCC": _safe_float(model_valid_mcc),
            "Model Test MCC": _safe_float(model_test_mcc),
            "Details": "",
        }

    config = (
        entry.get("config")
        or entry.get("head_config")
        or entry.get("classifier_config")
        or entry.get("best_classifier_config")
    )

    label = (
        entry.get("label")
        or entry.get("name")
        or entry.get("head")
        or entry.get("classifier")
    )

    if label is None:
        try:
            label = format_classifier_config(config)
        except Exception:
            label = str(config)

    family = (
        entry.get("family")
        or entry.get("type")
        or _infer_head_family(config or label)
    )

    n_aug = entry.get("n_aug", entry.get("N_Aug", entry.get("N Aug", entry.get("n_augmentations"))))
    valid_mcc = entry.get("valid_mcc", entry.get("Valid MCC", entry.get("mcc", entry.get("MCC"))))
    valid_auc = entry.get("valid_auc", entry.get("Valid AUC", entry.get("auc", entry.get("AUC"))))

    row = {
        **provenance,
        "Model ID": model_id,
        "Task": task,
        "Model": model_name,
        "Architecture": architecture,
        "Inference Train Samples": inference_train_samples,
        "Log Path": log_path,
        "train_datasets": train_datasets,
        "valid_dataset": valid_dataset,
        "test_dataset": test_dataset,
        "Train Datasets": train_datasets,
        "Valid Dataset": valid_dataset,
        "Test Dataset": test_dataset,
        "n_calibration": n_calibration,
        "N_Calibration": n_calibration,
        "N Aug": n_aug,
        "Family": family,
        "Classifier": _family_display_name(family),
        "Head": label,
        "Head Origin": entry.get("head_origin", entry.get("Head Origin", "Saved/recalculated head")),
        "Config": config,
        "Train MCC": entry.get("train_mcc", entry.get("Train MCC")),
        "Valid MCC": valid_mcc,
        "Test MCC": entry.get("test_mcc", entry.get("Test MCC")),
        "All MCC": entry.get("all_mcc", entry.get("All MCC")),
        "Valid Accuracy": entry.get("valid_accuracy", entry.get("Valid Accuracy", entry.get("accuracy", entry.get("acc", entry.get("Accuracy"))))),
        "Test Accuracy": entry.get("test_accuracy", entry.get("Test Accuracy")),
        "Valid Confusion Matrix": entry.get("valid_confusion_matrix", entry.get("Valid Confusion Matrix")),
        "Valid Confusion Labels": entry.get("valid_confusion_labels", entry.get("Valid Confusion Labels")),
        "Test Confusion Matrix": entry.get("test_confusion_matrix", entry.get("Test Confusion Matrix")),
        "Test Confusion Labels": entry.get("test_confusion_labels", entry.get("Test Confusion Labels")),
        "Valid ROC FPR": entry.get("valid_roc_fpr", entry.get("Valid ROC FPR")),
        "Valid ROC TPR": entry.get("valid_roc_tpr", entry.get("Valid ROC TPR")),
        "Test ROC FPR": entry.get("test_roc_fpr", entry.get("Test ROC FPR")),
        "Test ROC TPR": entry.get("test_roc_tpr", entry.get("Test ROC TPR")),
        "Train AUC": entry.get("train_auc", entry.get("Train AUC")),
        "Valid AUC": valid_auc,
        "Test AUC": entry.get("test_auc", entry.get("Test AUC")),
        "All AUC": entry.get("all_auc", entry.get("All AUC")),
        "Head Cache Version": entry.get("head_cache_version", entry.get("Head Cache Version")),
        "Model Train MCC": _safe_float(model_train_mcc),
        "Model Valid MCC": _safe_float(model_valid_mcc),
        "Model Test MCC": _safe_float(model_test_mcc),
        "Details": entry.get("details", entry.get("source", entry.get("path", ""))),
    }
    for key, value in entry.items():
        if (
            key in {"ece", "brier", "valid_ece", "valid_brier", "train_accuracy", "valid_accuracy", "test_accuracy", "all_mcc", "all_auc"}
            or str(key).endswith("_confusion_matrix")
            or str(key).endswith("_confusion_labels")
            or str(key).endswith("_roc_fpr")
            or str(key).endswith("_roc_tpr")
            or " F1 " in str(key)
            or " Recall " in str(key)
            or " Precision " in str(key)
            or " Support " in str(key)
        ):
            row[key] = value
    if row.get("ECE") is None and entry.get("ece") is not None:
        row["ECE"] = entry.get("ece")
    if row.get("Brier") is None and entry.get("brier") is not None:
        row["Brier"] = entry.get("brier")
    return row


def _original_model_head_row(model_row: Dict[str, Any], model_args=None) -> Dict[str, Any]:
    """Expose the model's original inference head alongside recalculated heads."""
    architecture = _architecture_from_model_row(model_row, model_args)
    if architecture == "CNN":
        label = "Original head: MLP"
        family = "mlp"
    else:
        explicit = _first_nonblank(
            model_row.get("Original Head"),
            model_row.get("original_head"),
            model_row.get("siamese_inference"),
            getattr(model_args, "siamese_inference", None),
        )
        if explicit:
            name = str(explicit).strip()
            aliases = {
                "knn": "KNN",
                "linearsvc": "Linear SVC",
                "linear_svc": "Linear SVC",
                "rbfsvc": "RBF SVC",
                "rbf_svc": "RBF SVC",
            }
            name = aliases.get(name.lower(), name)
        else:
            neighbors = _first_nonblank(
                model_row.get("N_Neighbors"),
                model_row.get("n_neighbors"),
                getattr(model_args, "n_neighbors", None),
            )
            name = f"KNN (k={neighbors})" if neighbors is not None else "inference head"
        label = f"Original head: {name}"
        family = "knn" if "knn" in name.lower() else "original_inference"

    entry = {
        "config": "original_model_head",
        "label": label,
        "family": family,
        "head_origin": "Original model head",
        "n_aug": 0,
        "train_mcc": _first_nonblank(model_row.get("Train MCC"), model_row.get("train_mcc")),
        "valid_mcc": _first_nonblank(
            model_row.get("Valid MCC"), model_row.get("valid_mcc"),
            model_row.get("MCC"), model_row.get("mcc"),
        ),
        "test_mcc": _first_nonblank(model_row.get("Test MCC"), model_row.get("test_mcc")),
        "all_mcc": _first_nonblank(model_row.get("All MCC"), model_row.get("all_mcc")),
        "valid_accuracy": _first_nonblank(
            model_row.get("Valid Accuracy"), model_row.get("valid_accuracy")
        ),
        "test_accuracy": _first_nonblank(
            model_row.get("Test Accuracy"), model_row.get("test_accuracy")
        ),
        "train_auc": _first_nonblank(model_row.get("Train AUC"), model_row.get("train_auc")),
        "valid_auc": _first_nonblank(model_row.get("Valid AUC"), model_row.get("valid_auc")),
        "test_auc": _first_nonblank(model_row.get("Test AUC"), model_row.get("test_auc")),
        "all_auc": _first_nonblank(model_row.get("All AUC"), model_row.get("all_auc")),
    }
    return _normalize_head_entry(entry, model_row, model_args=model_args)


def _best_display_heads(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return every available trained head, preferring current cache rows first."""
    if not rows:
        return []

    df = pd.DataFrame(rows)
    if "Valid MCC" not in df.columns:
        return rows

    df["Valid MCC"] = pd.to_numeric(df["Valid MCC"], errors="coerce")
    if "Head Cache Version" in df.columns:
        df["_current_head_cache"] = df["Head Cache Version"].eq(LEARNED_HEAD_CACHE_VERSION)
        sort_cols = ["_current_head_cache", "Valid MCC"]
        ascending = [False, False]
    else:
        sort_cols = ["Valid MCC"]
        ascending = [False]

    df = df.sort_values(sort_cols, ascending=ascending, na_position="last")
    df = df.drop(columns=["_current_head_cache"], errors="ignore")
    return df.to_dict("records")



def _raw_metrics_for_cached_head(cache_result, config):
    """Return the raw cache metrics dict for one classifier-head config."""
    if not isinstance(cache_result, dict):
        return {}

    config = str(config or "").strip()
    if not config:
        return {}

    try:
        k_target = int(float(config))
    except Exception:
        k_target = None

    if k_target is not None:
        knn_data = cache_result.get("knn") or {}
        if isinstance(knn_data, dict):
            for idx, item in enumerate(knn_data.get("mcc_per_k", []) or []):
                if not isinstance(item, dict):
                    continue
                try:
                    k_value = int(float(item.get("k", idx + 1)))
                except Exception:
                    continue
                if k_value == k_target:
                    return item
        return {}

    if config.startswith("baseline_"):
        baseline_name = config.replace("baseline_", "", 1)
        baselines = cache_result.get("baselines") or {}
        metrics = baselines.get(baseline_name) if isinstance(baselines, dict) else None
        return metrics if isinstance(metrics, dict) else {}

    if config.startswith("protot_"):
        parts = config.split("_")
        strategy = parts[1] if len(parts) > 1 else "mean"
        try:
            n_components = int(parts[2]) if len(parts) > 2 else None
        except Exception:
            n_components = None

        prototypes = cache_result.get("prototypes") or {}
        strategy_data = prototypes.get(strategy) if isinstance(prototypes, dict) else None
        if not isinstance(strategy_data, dict):
            return {}

        best_n = strategy_data.get("best_n_components")
        try:
            best_n = int(best_n) if best_n is not None else None
        except Exception:
            best_n = None

        if n_components is None or best_n is None or n_components == best_n:
            return strategy_data

        for item in strategy_data.get("per_components", []) or []:
            if not isinstance(item, dict):
                continue
            try:
                item_n = int(item.get("n_components"))
            except Exception:
                continue
            if item_n == n_components:
                return item
        return {}

    return {}


def _restore_roc_metrics_from_raw_cache(model_args, heads):
    """Restore ROC arrays omitted by utils.enumerate_classification_heads()."""
    if not heads:
        return heads

    try:
        cache = load_optimization_cache_dict(model_args) or {}
    except Exception:
        return heads

    roc_keys = (
        "valid_roc_fpr",
        "valid_roc_tpr",
        "test_roc_fpr",
        "test_roc_tpr",
    )

    for head in heads:
        if not isinstance(head, dict):
            continue

        n_aug = head.get("n_aug", head.get("N Aug", 0))
        result = None

        candidates = [n_aug, str(n_aug)]
        try:
            n_aug_int = int(float(n_aug))
            candidates.extend([n_aug_int, str(n_aug_int)])
        except Exception:
            pass

        for candidate in candidates:
            if candidate in cache:
                result = cache[candidate]
                break

        if not isinstance(result, dict):
            continue

        metrics = _raw_metrics_for_cached_head(result, head.get("config"))
        if not isinstance(metrics, dict):
            continue

        for key in roc_keys:
            value = metrics.get(key)
            if value is not None:
                head[key] = value

    return heads

def _get_heads_for_model_args(model_args, model_row):
    try:
        heads = list(enumerate_classification_heads(model_args, include_all_n_aug=True) or [])
        heads = _restore_roc_metrics_from_raw_cache(model_args, heads)
    except Exception as e:
        # Try loading from database as fallback
        try:
            model_id = model_row.get("Model ID") or model_row.get("id") or model_row.get("model_id")
            log_path = model_row.get("Log Path") or model_row.get("log_path")
            
            # Import here to avoid circular dependency
            from otitenet.app.database import load_learned_embedding_heads
            
            # Try to get cursor from global context if available
            cursor = None
            try:
                import streamlit as st
                if 'db_cursor' in st.session_state:
                    cursor = st.session_state.db_cursor
            except Exception:
                pass
            
            if cursor:
                db_heads = load_learned_embedding_heads(cursor, model_id=model_id, log_path=log_path)
                if db_heads:
                    heads = db_heads
                    print(f"[learned_embedding] Loaded {len(heads)} heads from database for model {model_id}")
                else:
                    return [], str(e)
            else:
                return [], str(e)
        except Exception as db_e:
            print(f"[learned_embedding] Database fallback failed: {db_e}")
            return [], str(e)

    rows = [_normalize_head_entry(h, model_row, model_args=model_args) for h in heads]
    rows = _best_display_heads(rows)
    return rows, None


def _get_heads_for_model(base_args, model_row):
    model_args = args_from_model_row(base_args, model_row)
    return _get_heads_for_model_args(model_args, model_row)


def _has_usable_model_log_paths(df: pd.DataFrame) -> bool:
    if df is None or df.empty or "Log Path" not in df.columns:
        return False
    log_paths = df["Log Path"].astype(str).str.strip().str.lower()
    return bool((df["Log Path"].notna() & ~log_paths.isin({"", "none", "nan", "null"})).any())


def _apply_sidebar_split_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Filter a models dataframe to only rows matching the active sidebar split combo."""
    if df is None or df.empty:
        return df
    selected_split_key = st.session_state.get("sidebar_split_combo_key")
    if not selected_split_key:
        return df
    filtered = df[df.apply(split_combo_key_from_row, axis=1) == str(selected_split_key)]
    return filtered.reset_index(drop=True)


def _load_top_models(ctx, top_n, aggregate_all: bool = False):
    active_task = st.session_state.get("production_task") or getattr(ctx.args, "task", None)
    table = st.session_state.get("best_models_table")

    if table is not None and not aggregate_all:
        try:
            df = attach_task_column(pd.DataFrame(table))
            df = filter_models_df_by_task(df, active_task)
            df = _apply_sidebar_split_filter(df)
            if len(df) > 0 and _has_usable_model_log_paths(df):
                if int(top_n) >= 99999:
                    return df
                return df.head(int(top_n))
        except Exception:
            pass

    try:
        from otitenet.app.pages.leaderboard import apply_active_top_models_selection, load_best_models_table

        df = load_best_models_table(
            ctx.cursor,
            task=active_task,
            include_sidebar_split=not aggregate_all,
            include_sidebar_dataset=not aggregate_all,
        )
        if not aggregate_all:
            df = apply_active_top_models_selection(df)
        df = attach_task_column(df)
        df = filter_models_df_by_task(df, active_task)
        if not aggregate_all:
            df = _apply_sidebar_split_filter(df)
        if int(top_n) >= 99999:
            return df
        return df.head(int(top_n))
    except Exception:
        fetch_limit = 100000 if st.session_state.get("sidebar_split_combo_key") else int(top_n)
        df = fetch_best_model_rows(ctx.cursor, limit=fetch_limit)
        df = attach_task_column(df)
        df = filter_models_df_by_task(df, active_task)
        df = _apply_sidebar_split_filter(df)
        if int(top_n) >= 99999:
            return df
        return df.head(int(top_n))


def _load_repeated_holdout_winners(ctx) -> pd.DataFrame:
    """Return one validation-MCC winner per architecture/repeat/support cell."""
    active_task = st.session_state.get("production_task") or getattr(ctx.args, "task", None)
    table = st.session_state.get("all_task_models_table")
    try:
        if table is None:
            from otitenet.app.pages.leaderboard import load_best_models_table

            df = load_best_models_table(
                ctx.cursor,
                task=active_task,
                include_sidebar_split=False,
                include_sidebar_dataset=False,
            )
        else:
            df = pd.DataFrame(table)
        df = attach_task_column(df)
        df = filter_models_df_by_task(df, active_task)
    except Exception:
        return pd.DataFrame()
    if df.empty or "Valid MCC" not in df.columns:
        return pd.DataFrame()

    def provenance(row) -> str:
        return " ".join(
            str(row.get(column, ""))
            for column in (
                "exp ID", "Dataset", "Log Path", "Artifact Log Path",
                "Best Model Dir", "Source Run Path",
            )
        )

    def repeat_fraction(row):
        text = provenance(row)
        tagged = re.search(r"_R(?P<repeat>\d+)_CV\d+_P(?P<fraction>0p\d+)_S\d+", text, re.I)
        if tagged:
            return int(tagged.group("repeat")), tagged.group("fraction").lower()
        pathed = re.search(
            r"_r(?P<repeat>\d+)_holdout\d+_train(?P<fraction>0(?:p\d+)?)_seed\d+",
            text,
            re.I,
        )
        if not pathed:
            return None, None
        fraction = pathed.group("fraction").lower()
        return int(pathed.group("repeat")), "0p0" if fraction == "0" else fraction

    parsed = df.apply(repeat_fraction, axis=1, result_type="expand")
    if parsed.empty:
        return pd.DataFrame()
    df = df.copy()
    df["Repeat"] = parsed[0]
    df["Support"] = parsed[1]
    df = df[df["Repeat"].notna() & df["Support"].notna()].copy()
    if df.empty:
        return df
    df["Architecture"] = df.apply(
        lambda row: _architecture_from_model_row(row.to_dict()), axis=1
    )
    df["_valid_mcc"] = pd.to_numeric(df["Valid MCC"], errors="coerce")
    df = df[df["_valid_mcc"].notna() & df["Log Path"].notna()].copy()
    if df.empty:
        return df
    winner_indices = df.groupby(
        ["Architecture", "Repeat", "Support"], sort=True
    )["_valid_mcc"].idxmax()
    return (
        df.loc[winner_indices]
        .sort_values(["Architecture", "Repeat", "Support"])
        .drop(columns=["_valid_mcc"])
        .reset_index(drop=True)
    )


def _load_existing_heads(ctx, top_n, aggregate_all: bool = False):
    models_df = _load_top_models(ctx, top_n=int(top_n), aggregate_all=aggregate_all)
    if models_df is None:
        models_df = pd.DataFrame()
    if not models_df.empty:
        if _has_usable_model_log_paths(models_df):
            log_paths = models_df["Log Path"].astype(str).str.strip().str.lower()
            models_df = models_df[
                models_df["Log Path"].notna()
                & ~log_paths.isin({"", "none", "nan", "null"})
            ].copy()
        else:
            models_df = pd.DataFrame()
    try:
        current_row = (
            {}
            if aggregate_all
            else _current_sidebar_model_row(ctx, int(getattr(ctx.args, "n_aug", 0) or 0))
        )
        current_key = (
            current_row.get("Model ID") or current_row.get("id") or current_row.get("model_id"),
            current_row.get("Log Path") or current_row.get("log_path"),
        )
        if not (_is_blank_value(current_key[0]) and _is_blank_value(current_key[1])):
            existing_keys = set()
            if models_df is not None and len(models_df) > 0:
                for _, existing_row in models_df.iterrows():
                    existing_keys.add(
                        (
                            existing_row.get("Model ID") or existing_row.get("id") or existing_row.get("model_id"),
                            existing_row.get("Log Path") or existing_row.get("log_path"),
                        )
                    )
            if current_key not in existing_keys:
                models_df = pd.concat([models_df, pd.DataFrame([current_row])], ignore_index=True)
    except Exception:
        pass

    all_rows = []
    errors = []

    for _, row in models_df.iterrows():
        model_row = row.to_dict()
        try:
            original_args = args_from_model_row(ctx.args, model_row)
        except Exception:
            original_args = ctx.args
        original_row = _original_model_head_row(model_row, model_args=original_args)
        if not (
            _is_blank_value(original_row.get("Valid MCC"))
            and _is_blank_value(original_row.get("Valid AUC"))
        ):
            all_rows.append(original_row)
        rows, err = _get_heads_for_model(ctx.args, model_row)

        all_rows.extend(rows)

        if err:
            errors.append(
                {
                    "Model ID": model_row.get("Model ID") or model_row.get("id"),
                    "Model": model_row.get("Model Name") or model_row.get("model_name"),
                    "Architecture": _architecture_from_model_row(model_row, ctx.args),
                    "Error": err,
                }
            )

    heads_df = pd.DataFrame(all_rows)
    errors_df = pd.DataFrame(errors)

    if "N Aug" in heads_df.columns:
        n_aug_text = heads_df["N Aug"].astype(str).str.strip().str.lower()
        heads_df = heads_df[
            heads_df["N Aug"].notna()
            & ~n_aug_text.isin({"", "none", "nan", "null"})
        ].copy()

    metric_cols = [
        "Train MCC", "Valid MCC", "Test MCC",
        "All MCC",
        "Valid Accuracy",
        "Test Accuracy",
        "Train AUC", "Valid AUC", "Test AUC", "All AUC",
        "Model Train MCC", "Model Valid MCC", "Model Test MCC",
    ]
    for col in metric_cols:
        if col in heads_df.columns:
            heads_df[col] = pd.to_numeric(heads_df[col], errors="coerce")

    return heads_df, errors_df


def _best_by_model(heads_df):
    if heads_df is None or len(heads_df) == 0:
        return pd.DataFrame()

    df = heads_df.copy()

    if "Valid MCC" not in df.columns:
        return pd.DataFrame()

    df["Valid MCC"] = pd.to_numeric(df["Valid MCC"], errors="coerce")

    if "Model ID" in df.columns:
        group_cols = ["Model ID"]
    elif "Model" in df.columns:
        group_cols = ["Model"]
    else:
        return df.sort_values("Valid MCC", ascending=False, na_position="last").head(1)

    return (
        df.sort_values("Valid MCC", ascending=False, na_position="last")
        .groupby(group_cols, as_index=False, dropna=False)
        .first()
    )


def _render_metric_row(heads_df):
    if heads_df is None or len(heads_df) == 0:
        return

    best = _best_by_model(heads_df)

    n_models = heads_df["Model ID"].nunique() if "Model ID" in heads_df.columns else 0
    n_heads = len(heads_df)

    best_valid_mcc = None
    if "Valid MCC" in heads_df.columns:
        best_valid_mcc = pd.to_numeric(heads_df["Valid MCC"], errors="coerce").max()

    best_family = "—"
    if len(best) > 0 and "Classifier" in best.columns:
        best_family = str(best.sort_values("Valid MCC", ascending=False).iloc[0]["Classifier"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models", n_models)
    c2.metric("Classifier heads", n_heads)
    c3.metric("Best Valid MCC", "—" if pd.isna(best_valid_mcc) else f"{best_valid_mcc:.4f}")
    c4.metric("Top head", best_family)


def _render_cross_validated_metric_row(heads_df: pd.DataFrame) -> None:
    """Render procedure-level metrics without treating folds as standalone models."""
    winners = _cross_validation_head_winners(heads_df, "Valid MCC")
    if winners.empty:
        c1, c2 = st.columns(2)
        c1.metric("Saved classifier heads", 0 if heads_df is None else len(heads_df))
        c2.metric("Complete fold evaluations", 0)
        return
    summary = _cross_validated_head_summary(winners)
    valid_means = pd.to_numeric(summary.get("Valid MCC mean"), errors="coerce")
    best_mean = valid_means.max() if valid_means is not None else np.nan
    top_head = "—"
    if "Head" in winners:
        counts = winners["Head"].dropna().astype(str).value_counts()
        if not counts.empty:
            top_head = counts.index[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Aggregate conditions", len(summary))
    c2.metric("Fold evaluations", len(winners))
    c3.metric("Best mean Valid MCC", "—" if pd.isna(best_mean) else f"{best_mean:.4f}")
    c4.metric("Most selected head", top_head)


def _render_cross_validated_charts(heads_df: pd.DataFrame) -> None:
    """Render the former visual summary at aggregate condition/fold level."""
    winners = _cross_validation_head_winners(heads_df, "Valid MCC")
    if winners.empty:
        st.info(
            "Saved heads are available, but their repeat/fold provenance could not yet be "
            "resolved. Reload after provenance recovery or use the recomputation controls below."
        )
        return
    summary = _cross_validated_head_summary(winners)
    st.subheader("Visual summaries")
    if "Valid MCC mean" in summary:
        plot_df = summary[["Condition", "Valid MCC mean"]].dropna().copy()
        if not plot_df.empty:
            st.markdown("#### Mean validation MCC by aggregate condition")
            st.bar_chart(plot_df.set_index("Condition"))

    if "Classifier" in winners and "Valid MCC" in winners:
        family_rows = []
        for classifier, frame in winners.groupby("Classifier", sort=True):
            values = pd.to_numeric(frame["Valid MCC"], errors="coerce").dropna().astype(float).tolist()
            family_rows.append(
                {
                    "Classifier": classifier,
                    "Fold evaluations": len(values),
                    "Valid MCC mean": float(np.mean(values)) if values else np.nan,
                    "Valid MCC sample SD": (
                        float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
                    ),
                    "Valid MCC array": values,
                }
            )
        family_df = pd.DataFrame(family_rows).sort_values(
            "Valid MCC mean", ascending=False, na_position="last"
        )
        if not family_df.empty:
            st.markdown("#### Classifier families across selected folds")
            st.bar_chart(family_df.set_index("Classifier")["Valid MCC mean"])
            st.dataframe(_arrow_safe_dataframe(family_df), use_container_width=True, hide_index=True)

    st.markdown("#### Aggregate condition comparison")
    st.dataframe(_arrow_safe_dataframe(summary), use_container_width=True, hide_index=True)


def _render_charts(heads_df):
    if heads_df is None or len(heads_df) == 0:
        return

    df = heads_df.copy()

    if "Valid MCC" not in df.columns:
        st.info("No Valid MCC column available for plots.")
        return

    df["Valid MCC"] = pd.to_numeric(df["Valid MCC"], errors="coerce")
    df = df.dropna(subset=["Valid MCC"])

    if len(df) == 0:
        st.info("No numeric Valid MCC values available for plots.")
        return

    st.subheader("Visual summaries")

    best = _best_by_model(df)

    if len(best) > 0:
        st.markdown("#### Best classifier head per model")
        plot_df = best[["Model ID", "Valid MCC"]].copy()
        plot_df["Model ID"] = plot_df["Model ID"].astype(str)
        st.bar_chart(plot_df.set_index("Model ID"))

    family_df = (
        df.groupby("Classifier", as_index=False)
        .agg(
            Best_Valid_MCC=("Valid MCC", "max"),
            Mean_Valid_MCC=("Valid MCC", "mean"),
            N=("Valid MCC", "count"),
        )
        .sort_values("Best_Valid_MCC", ascending=False)
    )

    if len(family_df) > 0:
        st.markdown("#### Best Valid MCC by classifier family")
        st.bar_chart(family_df.set_index("Classifier")["Best_Valid_MCC"])

        st.markdown("#### Mean Valid MCC by classifier family")
        st.bar_chart(family_df.set_index("Classifier")["Mean_Valid_MCC"])

    # Show only the best head per Model ID in the comparison table.
    if best is not None and len(best) > 0:
        comp_df = best.copy()
        comp_df = _dedupe_display_columns(comp_df)
        st.markdown("#### Classifier comparison across models (best head per model)")
        st.dataframe(comp_df, use_container_width=True)


def _columns_same_values(df, left, right) -> bool:
    if left not in df.columns or right not in df.columns:
        return False
    left_values = df[left].fillna("").astype(str).str.strip()
    right_values = df[right].fillna("").astype(str).str.strip()
    return bool(left_values.equals(right_values))


def _dedupe_display_columns(df):
    """Drop display aliases only when they contain identical values."""
    if df is None or df.empty:
        return df
    display_df = df.copy()
    preferred_aliases = {
        "Train Datasets": ["train_datasets", "Short Train Datasets"],
        "Valid Dataset": ["valid_dataset", "Short Valid Dataset"],
        "Test Dataset": ["test_dataset", "Short Test Dataset"],
        "Model": ["Model Name", "model_name"],
        "Model ID": ["model_id", "id"],
        "N Aug": ["n_aug", "N_Aug", "Head N Aug", "best_head_n_aug"],
        "Config": ["Head Config", "best_head_config"],
        "Head": ["Best Classification Head", "best_head_name"],
        "Valid MCC": ["valid_mcc", "Best Head MCC"],
        "Valid AUC": ["valid_auc", "Best Head AUC"],
    }
    drop_cols = set()
    for preferred, aliases in preferred_aliases.items():
        if preferred not in display_df.columns:
            continue
        for alias in aliases:
            if alias in display_df.columns and _columns_same_values(display_df, preferred, alias):
                drop_cols.add(alias)

    for col in list(display_df.columns):
        if str(col).startswith("_"):
            drop_cols.add(col)

    if drop_cols:
        display_df = display_df.drop(columns=[c for c in drop_cols if c in display_df.columns])
    return display_df



def _matrix_available(value) -> bool:
    try:
        arr = np.asarray(value)
        return arr.ndim == 2 and arr.size > 0
    except Exception:
        return False


def _metric_display(value) -> str:
    try:
        if value is None or pd.isna(value):
            return "—"
        return f"{float(value):.4f}"
    except Exception:
        return "—"


def _render_confusion_matrix_table(matrix, labels, title: str, accuracy=None, mcc=None) -> None:
    if not _matrix_available(matrix):
        st.info(f"{title} confusion matrix is not available yet. Retrain/recalculate the classifier head to populate it.")
        return

    arr = np.asarray(matrix, dtype=int)
    labels = list(labels or [])
    if len(labels) != arr.shape[0]:
        labels = [str(i) for i in range(arr.shape[0])]

    st.markdown(f"**{title}**  ")
    c1, c2 = st.columns(2)
    c1.metric(f"{title} ACC", _metric_display(accuracy))
    c2.metric(f"{title} MCC", _metric_display(mcc))

    cm_df = pd.DataFrame(
        arr,
        index=pd.Index(labels, name="True"),
        columns=pd.Index(labels, name="Predicted"),
    )
    st.dataframe(cm_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    row_sums = arr.sum(axis=1, keepdims=True)
    normalized = np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=float), where=row_sums != 0)
    im = ax.imshow(normalized, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    acc_text = _metric_display(accuracy)
    mcc_text = _metric_display(mcc)
    ax.set_title(
        f"{title} confusion matrix\n"
        f"ACC = {acc_text}   |   MCC = {mcc_text}"
    )
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if normalized[i, j] > 0.5 else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)



def _roc_available(fpr, tpr) -> bool:
    try:
        fpr_arr = np.asarray(fpr, dtype=float).reshape(-1)
        tpr_arr = np.asarray(tpr, dtype=float).reshape(-1)
        return (
            fpr_arr.size >= 2
            and fpr_arr.size == tpr_arr.size
            and np.isfinite(fpr_arr).all()
            and np.isfinite(tpr_arr).all()
        )
    except Exception:
        return False


def _render_roc_curve(fpr, tpr, title: str, auc_value=None) -> None:
    """Render a cached ROC curve and its AUC."""
    auc_numeric = _safe_float(auc_value)

    if not _roc_available(fpr, tpr):
        if auc_numeric is not None:
            st.metric(f"{title} AUC", f"{auc_numeric:.4f}")
        st.info(
            f"{title} ROC curve is not stored for this cache row. "
            "Retrain/recalculate this classifier head to populate it."
        )
        return

    fpr_arr = np.asarray(fpr, dtype=float).reshape(-1)
    tpr_arr = np.asarray(tpr, dtype=float).reshape(-1)

    # Compute the AUC of the curve actually being displayed. This is useful
    # for detecting stale/mismatched cached ROC coordinates.
    try:
        displayed_auc = float(np.trapz(tpr_arr, fpr_arr))
    except Exception:
        displayed_auc = None

    fig, ax = plt.subplots(figsize=(4.8, 4.0))

    # Draw chance first and behind the ROC curve so it can never hide it.
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
        color="orange",
        label="Chance",
        zorder=1,
    )

    if auc_numeric is not None and displayed_auc is not None:
        curve_label = f"ROC (stored AUC={auc_numeric:.4f}, curve AUC={displayed_auc:.4f})"
    elif auc_numeric is not None:
        curve_label = f"ROC (AUC={auc_numeric:.4f})"
    elif displayed_auc is not None:
        curve_label = f"ROC (AUC={displayed_auc:.4f})"
    else:
        curve_label = "ROC"

    ax.plot(
        fpr_arr,
        tpr_arr,
        linewidth=3.0,
        color="blue",
        label=curve_label,
        zorder=3,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    if auc_numeric is not None and displayed_auc is not None:
        ax.set_title(
            f"{title} ROC — stored AUC {auc_numeric:.4f} / curve AUC {displayed_auc:.4f}"
        )
    elif auc_numeric is not None:
        ax.set_title(f"{title} ROC — AUC {auc_numeric:.4f}")
    elif displayed_auc is not None:
        ax.set_title(f"{title} ROC — AUC {displayed_auc:.4f}")
    else:
        ax.set_title(f"{title} ROC")

    ax.legend(loc="lower right")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _render_prediction_file(split: str, log_path) -> None:
    split = str(split or "").strip().lower()
    label = split.title()

    if _is_blank_value(log_path):
        st.caption(f"{label}: no model log path available.")
        return

    log_path = str(log_path).strip()
    try:
        csv_path = _resolve_split_predictions_csv(log_path, split)
    except Exception:
        csv_path = None

    if not csv_path or not os.path.isfile(csv_path):
        st.caption(f"{label}: no saved {split}_predictions.csv found.")
        return

    abs_path = os.path.abspath(csv_path)
    st.markdown(f"**{label} predictions**")
    st.code(abs_path, language=None)

    try:
        csv_bytes = Path(csv_path).read_bytes()
        st.download_button(
            f"Download {label} predictions CSV",
            data=csv_bytes,
            file_name=os.path.basename(csv_path),
            mime="text/csv",
            key=f"learned_embedding_download_{split}_{abs(hash(abs_path))}",
            use_container_width=True,
        )
    except Exception as exc:
        st.caption(f"Could not prepare download: {exc}")

    try:
        preview = pd.read_csv(csv_path)
        wanted = [
            col for col in preview.columns
            if col in {"name", "sample", "sample_id", "path", "label", "pred"}
            or str(col).startswith("probs_")
        ]
        if wanted:
            preview = preview[wanted]
        with st.expander(f"Preview {label} predictions"):
            st.dataframe(preview.head(200), use_container_width=True)
            st.caption(f"{len(preview):,} rows • {len(preview.columns)} displayed columns")
    except Exception as exc:
        st.caption(f"Could not preview CSV: {exc}")


def _render_prediction_files_for_head(row) -> None:
    log_path = _first_nonblank(
        row.get("Artifact Log Path"),
        row.get("Best Model Dir"),
        row.get("Source Run Path"),
        row.get("Log Path"),
        row.get("log_path"),
    )

    st.subheader("Predictions & probabilities")
    st.caption(
        "Saved prediction artifacts for this model run. CSVs typically contain the "
        "true label, predicted label, and probs_<class> probability columns."
    )

    valid_col, test_col = st.columns(2)
    with valid_col:
        _render_prediction_file("valid", log_path)
    with test_col:
        _render_prediction_file("test", log_path)


def _confusion_matrix_head_rows(
    heads_df: pd.DataFrame,
    rank_metric: str = "Valid MCC",
) -> pd.DataFrame:
    """Return every scored head ordered by the requested validation metric."""
    if heads_df is None or heads_df.empty:
        return pd.DataFrame()

    view_df = heads_df.copy()
    if rank_metric in view_df.columns:
        view_df["_valid_metric_sort"] = pd.to_numeric(
            view_df[rank_metric], errors="coerce"
        )
        view_df = view_df.sort_values(
            "_valid_metric_sort",
            ascending=False,
            na_position="last",
            kind="stable",
        ).drop(columns=["_valid_metric_sort"])
    return view_df.reset_index(drop=True)


def _confusion_matrix_model_rows(
    heads_df: pd.DataFrame,
    rank_metric: str = "Valid MCC",
) -> pd.DataFrame:
    """Return one row per model, ranked by that model's best scored head."""
    ordered = _confusion_matrix_head_rows(heads_df, rank_metric)
    if ordered.empty:
        return ordered

    model_key = "Model ID" if "Model ID" in ordered.columns else "Model"
    return ordered.drop_duplicates(subset=[model_key], keep="first").reset_index(drop=True)


def _cross_validation_head_winners(
    heads_df: pd.DataFrame,
    rank_metric: str = "Valid MCC",
) -> pd.DataFrame:
    """Select one validation-best candidate inside every comparable fold."""
    ordered = _confusion_matrix_head_rows(heads_df, rank_metric)
    if ordered.empty:
        return ordered

    ordered = ordered.copy()
    ordered["_cv_repeat"] = ordered.apply(repeat_from_model_row, axis=1)
    ordered["_cv_fold"] = ordered.apply(fold_from_model_row, axis=1)
    ordered = ordered[
        pd.to_numeric(ordered["_cv_repeat"], errors="coerce").notna()
        & pd.to_numeric(ordered["_cv_fold"], errors="coerce").notna()
    ].copy()
    if ordered.empty:
        return ordered
    ordered["_cv_repeat"] = pd.to_numeric(ordered["_cv_repeat"], errors="coerce").astype(int)
    ordered["_cv_fold"] = pd.to_numeric(ordered["_cv_fold"], errors="coerce").astype(int)

    def _architecture(row) -> str:
        return str(_first_nonblank(row.get("Architecture"), row.get("Model"), "Unknown"))

    def _support(row) -> str:
        label = support_label_from_model_row(row)
        if label:
            return str(label)
        count = _first_nonblank(
            row.get("Inference Train Samples"), row.get("N_Calibration"), row.get("n_calibration")
        )
        return f"n={count}" if count is not None else "unspecified"

    ordered["_cv_architecture"] = ordered.apply(_architecture, axis=1)
    ordered["_cv_support"] = ordered.apply(_support, axis=1)
    ordered["_cv_task"] = ordered.get("Task", pd.Series("", index=ordered.index)).fillna("").astype(str)
    condition = ["_cv_task", "_cv_architecture", "_cv_support"]
    winners = ordered.drop_duplicates(
        subset=condition + ["_cv_repeat", "_cv_fold"], keep="first"
    ).copy()
    winners["_cv_condition"] = winners.apply(
        lambda row: " | ".join(
            part
            for part in (
                str(row["_cv_architecture"]),
                f"support {row['_cv_support']}",
                str(row["_cv_task"]),
            )
            if part.strip()
        ),
        axis=1,
    )
    return winners.reset_index(drop=True)


def _has_cross_validated_heads(heads_df: pd.DataFrame) -> bool:
    if heads_df is None or heads_df.empty:
        return False
    identities = set()
    for _, row in heads_df.iterrows():
        repeat = repeat_from_model_row(row)
        fold = fold_from_model_row(row)
        try:
            if not pd.isna(repeat) and not pd.isna(fold):
                identities.add((int(repeat), int(fold)))
        except Exception:
            continue
    return len(identities) > 1


def _aggregate_confusion_matrices(
    rows: pd.DataFrame,
    matrix_column: str,
    labels_column: str,
) -> Tuple[np.ndarray | None, List[str], int]:
    """Sum compatible held-out confusion matrices after fold-level selection."""
    total = None
    canonical_labels: List[str] = []
    used = 0
    for _, row in rows.iterrows():
        value = row.get(matrix_column)
        if not _matrix_available(value):
            continue
        matrix = np.asarray(value, dtype=int)
        labels_value = row.get(labels_column)
        labels = list(labels_value) if isinstance(labels_value, (list, tuple, np.ndarray)) else []
        if len(labels) != matrix.shape[0]:
            labels = [str(index) for index in range(matrix.shape[0])]
        labels = [str(label) for label in labels]
        if total is None:
            canonical_labels = labels
            total = np.zeros_like(matrix, dtype=int)
        if set(labels) != set(canonical_labels) or matrix.shape != total.shape:
            continue
        order = [labels.index(label) for label in canonical_labels]
        total += matrix[np.ix_(order, order)]
        used += 1
    return total, canonical_labels, used


def _metrics_from_confusion_matrix(matrix) -> Tuple[float | None, float | None]:
    if not _matrix_available(matrix):
        return None, None
    array = np.asarray(matrix, dtype=int)
    total = int(array.sum())
    if total <= 0:
        return None, None
    truth: List[int] = []
    predictions: List[int] = []
    for true_index in range(array.shape[0]):
        for predicted_index in range(array.shape[1]):
            count = int(array[true_index, predicted_index])
            truth.extend([true_index] * count)
            predictions.extend([predicted_index] * count)
    return float(np.trace(array) / total), float(matthews_corrcoef(truth, predictions))


def _cross_validated_head_summary(winners: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if winners is None or winners.empty:
        return pd.DataFrame()
    metric_columns = [
        "Valid MCC", "Test MCC", "Valid AUC", "Test AUC", "Valid Accuracy", "Test Accuracy"
    ]
    for condition, frame in winners.groupby("_cv_condition", sort=True):
        ordered = frame.sort_values(["_cv_repeat", "_cv_fold"])
        row: Dict[str, Any] = {
            "Condition": condition,
            "Fold evaluations": len(ordered),
            "Fold IDs": [
                f"R{int(repeat)}F{int(fold)}"
                for repeat, fold in ordered[["_cv_repeat", "_cv_fold"]].itertuples(
                    index=False, name=None
                )
            ],
        }
        heads = ordered.get("Head", pd.Series("Unknown", index=ordered.index)).fillna("Unknown").astype(str)
        origins = ordered.get(
            "Head Origin", pd.Series("Saved/recalculated head", index=ordered.index)
        ).fillna("Saved/recalculated head").astype(str)
        row["Selected head names"] = sorted(set(heads.tolist()))
        row["Head by fold"] = [
            f"R{int(repeat)}F{int(fold)}: {head} [{origin}]"
            for repeat, fold, head, origin in zip(
                ordered["_cv_repeat"], ordered["_cv_fold"], heads, origins
            )
        ]
        for column in metric_columns:
            if column not in ordered:
                continue
            values = pd.to_numeric(ordered[column], errors="coerce").dropna().astype(float).tolist()
            row[f"{column} mean"] = float(np.mean(values)) if values else np.nan
            row[f"{column} sample SD"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            )
            row[f"{column} array"] = values
        rows.append(row)
    return pd.DataFrame(rows)


def _render_cross_validated_head_results(heads_df: pd.DataFrame) -> None:
    st.subheader("Cross-validated classifier-head results")
    st.caption(
        "One candidate is selected independently inside each fold using validation only. "
        "Fold checkpoints are not presented as standalone models; arrays, mean, and sample "
        "SD summarize the complete training procedure. Confusion matrices sum all selected "
        "held-out fold predictions within the chosen comparable condition."
    )
    rank_metric = st.radio(
        "Select independently within each fold by",
        ["Valid MCC", "Valid AUC"],
        horizontal=True,
        key="learned_embedding_cv_rank_metric",
    )
    winners = _cross_validation_head_winners(heads_df, rank_metric)
    if winners.empty:
        st.warning(
            "No aggregate repeat/fold result can be formed from the currently loaded rows. "
            f"The {0 if heads_df is None else len(heads_df)} saved head rows have not been "
            "deleted: use Reload above to recover their provenance, adjust the filters, or "
            "use the unchanged recomputation controls below."
        )
        return
    summary = _cross_validated_head_summary(winners)
    st.dataframe(_arrow_safe_dataframe(summary), use_container_width=True, hide_index=True)

    conditions = summary["Condition"].astype(str).tolist()
    selected = st.selectbox(
        "Aggregate condition",
        conditions,
        key="learned_embedding_cv_condition",
    )
    selected_rows = winners[winners["_cv_condition"].eq(selected)]
    valid_matrix, valid_labels, valid_count = _aggregate_confusion_matrices(
        selected_rows, "Valid Confusion Matrix", "Valid Confusion Labels"
    )
    test_matrix, test_labels, test_count = _aggregate_confusion_matrices(
        selected_rows, "Test Confusion Matrix", "Test Confusion Labels"
    )
    valid_accuracy, valid_mcc = _metrics_from_confusion_matrix(valid_matrix)
    test_accuracy, test_mcc = _metrics_from_confusion_matrix(test_matrix)
    st.caption(
        f"Matrices aggregate {valid_count} validation-fold and {test_count} test-fold "
        "confusion matrices; cells are summed prediction counts, not averaged values."
    )
    valid_col, test_col = st.columns(2)
    with valid_col:
        _render_confusion_matrix_table(
            valid_matrix, valid_labels, "Aggregate valid", valid_accuracy, valid_mcc
        )
    with test_col:
        _render_confusion_matrix_table(
            test_matrix, test_labels, "Aggregate test", test_accuracy, test_mcc
        )


def _render_head_confusion_matrices(heads_df: pd.DataFrame) -> None:
    if heads_df is None or heads_df.empty:
        return
    has_matrix = False
    for col in ["Valid Confusion Matrix", "Test Confusion Matrix"]:
        if col in heads_df.columns and heads_df[col].apply(_matrix_available).any():
            has_matrix = True
            break
    if not has_matrix:
        return

    if _has_cross_validated_heads(heads_df):
        _render_cross_validated_head_results(heads_df)
        return

    st.subheader("Valid/Test confusion matrices")
    st.caption("Matrices are stored from classifier-head scoring; older cache rows may need retraining/recalculation before matrices appear.")

    rank_metric = st.radio(
        "Order models and heads by",
        ["Valid MCC", "Valid AUC"],
        horizontal=True,
        key="learned_embedding_confusion_rank_metric",
    )
    view_df = _confusion_matrix_head_rows(heads_df, rank_metric)
    model_df = _confusion_matrix_model_rows(view_df, rank_metric)
    model_key = "Model ID" if "Model ID" in view_df.columns else "Model"
    metric_label = "valid MCC" if rank_metric == "Valid MCC" else "valid AUC"

    def _model_label(row):
        bits = [
            f"Model {row.get(model_key, '—')}",
            str(row.get("Model", "")),
            f"best {metric_label}={_metric_display(row.get(rank_metric))}",
        ]
        return " | ".join([b for b in bits if str(b).strip()])

    model_options = model_df[model_key].tolist()
    model_labels = {
        row.get(model_key): _model_label(row) for _, row in model_df.iterrows()
    }
    selected_model = st.selectbox(
        "Model to inspect",
        model_options,
        index=0,
        format_func=lambda value: model_labels.get(value, str(value)),
        key="learned_embedding_confusion_model_select",
    )
    model_heads = view_df[view_df[model_key] == selected_model].reset_index(drop=True)

    def _head_label(row):
        bits = [
            str(row.get("Head", row.get("Config", ""))),
            f"n_aug={row.get('N Aug', '—')}",
            f"valid MCC={_metric_display(row.get('Valid MCC'))}",
            f"valid AUC={_metric_display(row.get('Valid AUC'))}",
            f"test MCC={_metric_display(row.get('Test MCC'))}",
            f"test AUC={_metric_display(row.get('Test AUC'))}",
        ]
        return " | ".join([b for b in bits if str(b).strip()])

    labels = [_head_label(row) for _, row in model_heads.iterrows()]
    selected_label = st.selectbox(
        "Head to inspect",
        labels,
        index=0,
        key="learned_embedding_confusion_head_select",
    )
    row = model_heads.iloc[labels.index(selected_label)]

    _render_prediction_files_for_head(row)

    valid_col, test_col = st.columns(2)
    with valid_col:
        _render_confusion_matrix_table(
            row.get("Valid Confusion Matrix"),
            row.get("Valid Confusion Labels"),
            "Valid",
            accuracy=row.get("Valid Accuracy"),
            mcc=row.get("Valid MCC"),
        )
    with test_col:
        _render_confusion_matrix_table(
            row.get("Test Confusion Matrix"),
            row.get("Test Confusion Labels"),
            "Test",
            accuracy=row.get("Test Accuracy"),
            mcc=row.get("Test MCC"),
        )

    st.subheader("Valid/Test ROC curves")
    st.caption(
        "ROC coordinates are stored from classifier-head scoring; older cache rows "
        "may need retraining/recalculation before curves appear."
    )

    valid_roc_col, test_roc_col = st.columns(2)
    with valid_roc_col:
        _render_roc_curve(
            row.get("Valid ROC FPR"),
            row.get("Valid ROC TPR"),
            "Valid",
            auc_value=row.get("Valid AUC"),
        )

    with test_roc_col:
        _render_roc_curve(
            row.get("Test ROC FPR"),
            row.get("Test ROC TPR"),
            "Test",
            auc_value=row.get("Test AUC"),
        )


def _render_head_tables(heads_df):
    if heads_df is None or len(heads_df) == 0:
        st.warning(
            "No existing learned classifier heads were found. "
            "This means enumerate_classification_heads() could not resolve the saved KNN, baseline, or prototype results."
        )
        return

    st.subheader("Existing classifier heads")

    display_df = heads_df.copy()
    if "Task" in display_df.columns:
        display_df["N Classes"] = display_df["Task"].apply(lambda task: len(labels_for_task(task)))
        display_df["Labels"] = display_df["Task"].apply(lambda task: ", ".join(labels_for_task(task)))

    if _has_cross_validated_heads(display_df):
        _render_cross_validated_head_results(display_df)
        return

    display_cols = [
        "Model ID",
        "Model",
        "Architecture",
        "Inference Train Samples",
        "Task",
        "N Classes",
        "Labels",
        "Train Datasets",
        "Valid Dataset",
        "Test Dataset",
        "n_calibration",
        "Log Path",
        "N Aug",
        "Classifier",
        "Head",
        "Train MCC",
        "Valid MCC",
        "Test MCC",
        "All MCC",
        "Valid Accuracy",
        "Train AUC",
        "Valid AUC",
        "Test AUC",
        "All AUC",
        "Config",
        "Details",
    ]
    display_cols = [c for c in display_cols if c in display_df.columns]

    # Add short name columns for datasets if present
    for col in ["train_datasets", "valid_dataset", "test_dataset", "Train Datasets", "Valid Dataset", "Test Dataset"]:
        if col in display_df.columns:
            short_col = f"Short {col.replace('_', ' ').title()}"
            display_df[short_col] = display_df[col].apply(get_short_dataset_names)

    if "Valid MCC" in display_df.columns:
        display_df = display_df.sort_values(
            by=["Model ID", "Valid MCC"],
            ascending=[True, False],
            na_position="last",
        )

    st.dataframe(display_df[display_cols], use_container_width=True)

    best = _best_by_model(display_df)

    if len(best) > 0:
        st.subheader("Best head by model")

        best_cols = [
            "Model ID",
            "Model",
            "Architecture",
            "Inference Train Samples",
            "Task",
            "N Classes",
            "Labels",
            "Train Datasets",
            "Valid Dataset",
            "Test Dataset",
            "n_calibration",
            "Log Path",
            "N Aug",
            "Classifier",
            "Head",
            "Train MCC",
            "Valid MCC",
            "Test MCC",
            "All MCC",
            "Valid Accuracy",
            "Test Accuracy",
            "Train AUC",
            "Valid AUC",
            "Test AUC",
            "All AUC",
            "Config",
        ]
        best_cols = [c for c in best_cols if c in best.columns]

        st.dataframe(best[best_cols], use_container_width=True)

    # Inspection must expose every scored head, not only the validation-best
    # head selected for each model in the summary table above.
    _render_head_confusion_matrices(display_df)


def _render_training_dataset_filter(df: pd.DataFrame) -> pd.DataFrame:
    # Always show the filter using sidebar split combo key, even if df is empty
    combo_keys = list(st.session_state.get("sidebar_split_combo_options") or [])
    labels = {}
    sidebar_labels = st.session_state.get("sidebar_split_combo_labels") or {}
    
    # If no combo keys in session state, try to build from dataframe
    if not combo_keys and df is not None and not df.empty and "train_datasets" in df.columns:
        for _, row in df.iterrows():
            combo_key = split_combo_key_from_row(row)
            if not combo_key.replace("|", "").strip():
                continue
            if combo_key not in combo_keys:
                combo_keys.append(combo_key)

    if not combo_keys:
        return df

    for combo_key in combo_keys:
        train_value, valid_value, test_value = split_combo_key_to_values(combo_key)
        valid_label = get_short_dataset_name(valid_value) if valid_value else "n/a"
        test_label = get_short_dataset_name(test_value) if test_value else "n/a"
        labels[combo_key] = sidebar_labels.get(
            combo_key,
            f"train: {get_short_dataset_names(train_value)} | valid: {valid_label} | test: {test_label}",
        )

    sidebar_split_key = st.session_state.get("sidebar_split_combo_key")
    default_value = str(sidebar_split_key) if sidebar_split_key in combo_keys else combo_keys[0]
    if st.session_state.get("learned_filter_train_dataset_combo") not in combo_keys:
        st.session_state["learned_filter_train_dataset_combo"] = default_value

    selected = st.selectbox(
        "Train / valid / test dataset combination",
        options=combo_keys,
        index=combo_keys.index(default_value),
        format_func=lambda x: labels.get(x, x),
        key="learned_filter_train_dataset_combo",
        help="Available train/valid/test combinations from the registry.",
    )
    if selected:
        if sidebar_split_key and selected != str(sidebar_split_key):
            st.session_state["pending_sidebar_split_combo_key"] = selected
            st.rerun()
        train_value, valid_value, test_value = split_combo_key_to_values(selected)
        st.session_state["selected_train_datasets"] = train_value
        st.session_state["selected_valid_dataset"] = valid_value
        st.session_state["selected_test_dataset"] = test_value
        df = df[df.apply(split_combo_key_from_row, axis=1) == selected]
    return df


def _render_filters(heads_df):
    if heads_df is None or len(heads_df) == 0:
        return heads_df

    df = heads_df.copy()

    st.subheader("Filters")
    df = _render_training_dataset_filter(df)

    c1, c2, c3 = st.columns(3)

    with c1:
        families = sorted([str(x) for x in df["Classifier"].dropna().unique()]) if "Classifier" in df.columns else []
        family_filter_key = "learned_filter_families"
        current_families = st.session_state.get(family_filter_key)
        if current_families is not None:
            current_families = [x for x in current_families if x in families]
            missing_families = [x for x in families if x not in current_families]
            if missing_families:
                st.session_state[family_filter_key] = current_families + missing_families
        selected_families = st.multiselect(
            "Classifier families",
            families,
            default=families,
            key=family_filter_key,
        )

    with c2:
        min_mcc = st.slider(
            "Minimum Valid MCC",
            min_value=-1.0,
            max_value=1.0,
            value=-1.0,
            step=0.01,
            key="learned_filter_min_valid_mcc",
        )

    with c3:
        search = st.text_input(
            "Search head/config",
            value="",
            key="learned_filter_search",
        )

    if selected_families and "Classifier" in df.columns:
        df = df[df["Classifier"].isin(selected_families)]

    if "Valid MCC" in df.columns:
        df["Valid MCC"] = pd.to_numeric(df["Valid MCC"], errors="coerce")
        df = df[df["Valid MCC"].isna() | (df["Valid MCC"] >= min_mcc)]

    if search.strip():
        s = search.strip().lower()
        mask = pd.Series(False, index=df.index)

        for col in ["Head", "Config", "Details", "Classifier", "Model"]:
            if col in df.columns:
                mask = mask | df[col].astype(str).str.lower().str.contains(s, na=False)

        df = df[mask]

    return df


# -------------------------------------------------
# Actual recompute/training of heads
# -------------------------------------------------

def _evaluate_mcc(y_true, y_pred) -> float:
    try:
        return float(MCC(y_true, y_pred))
    except Exception:
        try:
            return float(matthews_corrcoef(y_true, y_pred))
        except Exception:
            return np.nan


def _normalize_auc_scores(score_arr: np.ndarray) -> np.ndarray:
    row_sums = np.nansum(score_arr, axis=1)
    if np.any(score_arr < 0) or not np.allclose(row_sums, 1.0, atol=1e-4):
        shifted = score_arr - np.nanmax(score_arr, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        denom = np.nansum(exp_scores, axis=1, keepdims=True)
        return exp_scores / np.where(denom == 0, 1.0, denom)
    return score_arr / np.where(row_sums[:, None] == 0, 1.0, row_sums[:, None])


def _score_probabilities(scores) -> np.ndarray | None:
    if scores is None:
        return None
    try:
        score_arr = np.asarray(scores, dtype=float)
        if score_arr.size == 0:
            return None
        if score_arr.ndim == 1:
            prob_pos = 1.0 / (1.0 + np.exp(-score_arr.reshape(-1)))
            return np.vstack([1.0 - prob_pos, prob_pos]).T
        return _normalize_auc_scores(score_arr)
    except Exception:
        return None


def _calibration_metrics(y_true, y_pred, probabilities, classes=None) -> Dict[str, float]:
    try:
        prob_arr = np.asarray(probabilities, dtype=float)
        if prob_arr.ndim != 2 or prob_arr.shape[0] == 0:
            return {"ece": np.nan, "brier": np.nan}
        y_arr = np.asarray(y_true)
        pred_arr = np.asarray(y_pred)
        if classes is None or len(classes) != prob_arr.shape[1]:
            class_arr = np.arange(prob_arr.shape[1])
        else:
            class_arr = np.asarray(classes)

        confidence = np.nanmax(prob_arr, axis=1)
        correct = (pred_arr == y_arr).astype(float)
        ece = 0.0
        for lo, hi in zip(np.linspace(0.0, 1.0, 11)[:-1], np.linspace(0.0, 1.0, 11)[1:]):
            mask = (confidence >= lo) & (confidence < hi if hi < 1.0 else confidence <= hi)
            if np.any(mask):
                ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))

        one_hot = np.zeros_like(prob_arr, dtype=float)
        class_to_idx = {label: i for i, label in enumerate(class_arr.tolist())}
        for i, label in enumerate(y_arr):
            j = class_to_idx.get(label)
            if j is not None:
                one_hot[i, j] = 1.0
        brier = float(np.mean(np.sum((prob_arr - one_hot) ** 2, axis=1)))
        return {"ece": float(ece), "brier": brier}
    except Exception:
        return {"ece": np.nan, "brier": np.nan}


def _per_class_metrics(y_true, y_pred, class_names=None, prefix: str | None = None) -> Dict[str, float]:
    if not prefix:
        return {}
    try:
        y_arr = np.asarray(y_true)
        pred_arr = np.asarray(y_pred)
        labels = np.asarray(sorted(np.unique(np.concatenate([y_arr, pred_arr])).tolist()))
        precision, recall, f1, support = precision_recall_fscore_support(
            y_arr,
            pred_arr,
            labels=labels,
            zero_division=0,
        )
        out = {}
        title = str(prefix).title()
        for label, p_val, r_val, f_val, s_val in zip(labels, precision, recall, f1, support):
            if class_names is not None and int(label) < len(class_names):
                label_name = str(class_names[int(label)])
            else:
                label_name = str(label)
            out[f"{title} F1 {label_name}"] = float(f_val)
            out[f"{title} Precision {label_name}"] = float(p_val)
            out[f"{title} Recall {label_name}"] = float(r_val)
            out[f"{title} Support {label_name}"] = int(s_val)
        return out
    except Exception:
        return {}


def _label_name_for_value(label, class_names=None) -> str:
    try:
        idx = int(label)
        if class_names is not None and 0 <= idx < len(class_names):
            return str(class_names[idx])
    except Exception:
        pass
    return str(label)


def _confusion_matrix_metrics(y_true, y_pred, class_names=None, prefix: str | None = None) -> Dict[str, Any]:
    if not prefix:
        return {}
    try:
        y_arr = np.asarray(y_true)
        pred_arr = np.asarray(y_pred)
        labels = np.asarray(sorted(np.unique(np.concatenate([y_arr, pred_arr])).tolist()))
        if labels.size == 0:
            return {}
        cm = confusion_matrix(y_arr, pred_arr, labels=labels)
        prefix_key = str(prefix).strip().lower()
        return {
            f"{prefix_key}_confusion_matrix": cm.astype(int).tolist(),
            f"{prefix_key}_confusion_labels": [_label_name_for_value(label, class_names) for label in labels],
        }
    except Exception:
        return {}



def _roc_curve_metrics(
    y_true,
    scores,
    classes=None,
    prefix: str | None = None,
) -> Dict[str, Any]:
    """Return ROC coordinates for binary or macro-average multiclass scoring."""
    if not prefix or scores is None:
        return {}

    try:
        y_arr = np.asarray(y_true)
        score_arr = np.asarray(scores, dtype=float)
        if score_arr.size == 0:
            return {}

        unique_y = np.asarray(sorted(np.unique(y_arr).tolist()))
        if len(unique_y) < 2:
            return {}

        prefix_key = str(prefix).strip().lower()

        # Binary classifier exposing one decision score.
        if score_arr.ndim == 1:
            if len(unique_y) != 2:
                return {}
            positive = unique_y[1]
            y_binary = (y_arr == positive).astype(int)
            fpr, tpr, _ = roc_curve(y_binary, score_arr.reshape(-1))
            return {
                f"{prefix_key}_roc_fpr": fpr.tolist(),
                f"{prefix_key}_roc_tpr": tpr.tolist(),
            }

        if score_arr.ndim != 2:
            return {}

        if classes is None or len(classes) != score_arr.shape[1]:
            class_arr = np.arange(score_arr.shape[1])
        else:
            class_arr = np.asarray(classes)

        present_classes = np.asarray(
            [c for c in class_arr if c in set(unique_y.tolist())]
        )
        if len(present_classes) < 2:
            return {}

        keep_rows = np.isin(y_arr, present_classes)
        if keep_rows.sum() == 0:
            return {}

        y_subset = y_arr[keep_rows]
        col_idx = [
            int(np.where(class_arr == c)[0][0])
            for c in present_classes
        ]
        score_subset = score_arr[keep_rows][:, col_idx]

        # Binary two-column scores.
        if len(present_classes) == 2:
            positive = present_classes[1]
            y_binary = (y_subset == positive).astype(int)
            if len(np.unique(y_binary)) < 2:
                return {}
            fpr, tpr, _ = roc_curve(y_binary, score_subset[:, 1])
            return {
                f"{prefix_key}_roc_fpr": fpr.tolist(),
                f"{prefix_key}_roc_tpr": tpr.tolist(),
            }

        # Multiclass: macro-average one-vs-rest ROC.
        score_subset = _normalize_auc_scores(score_subset)
        curves = []
        all_fpr = []

        for class_idx, class_value in enumerate(present_classes):
            y_binary = (y_subset == class_value).astype(int)
            if len(np.unique(y_binary)) < 2:
                continue
            fpr, tpr, _ = roc_curve(
                y_binary,
                score_subset[:, class_idx],
            )
            curves.append((fpr, tpr))
            all_fpr.append(fpr)

        if not curves:
            return {}

        macro_fpr = np.unique(np.concatenate(all_fpr))
        macro_tpr = np.zeros_like(macro_fpr, dtype=float)
        for fpr, tpr in curves:
            macro_tpr += np.interp(macro_fpr, fpr, tpr)
        macro_tpr /= len(curves)

        return {
            f"{prefix_key}_roc_fpr": macro_fpr.tolist(),
            f"{prefix_key}_roc_tpr": macro_tpr.tolist(),
        }
    except Exception:
        return {}

def _prediction_metrics(y_true, y_pred, scores=None, classes=None, class_names=None, prefix: str | None = None) -> Dict[str, float]:
    try:
        mcc = _evaluate_mcc(y_true, y_pred)
        accuracy = float(accuracy_score(y_true, y_pred))
    except Exception:
        mcc = np.nan
        accuracy = np.nan

    auc = _evaluate_auc_from_scores(y_true, scores, classes=classes) if scores is not None else np.nan
    probabilities = _score_probabilities(scores)
    cal = _calibration_metrics(y_true, y_pred, probabilities, classes=classes) if probabilities is not None else {"ece": np.nan, "brier": np.nan}
    out = {
        "mcc": float(mcc) if not pd.isna(mcc) else np.nan,
        "accuracy": float(accuracy) if not pd.isna(accuracy) else np.nan,
        "auc": float(auc) if not pd.isna(auc) else np.nan,
        "ece": cal.get("ece", np.nan),
        "brier": cal.get("brier", np.nan),
    }
    out.update(_per_class_metrics(y_true, y_pred, class_names=class_names, prefix=prefix))
    out.update(_confusion_matrix_metrics(y_true, y_pred, class_names=class_names, prefix=prefix))
    out.update(_roc_curve_metrics(y_true, scores, classes=classes, prefix=prefix))
    return out


def _evaluate_auc_from_scores(y_true, scores, classes=None) -> float:
    try:
        y_arr = np.asarray(y_true)
        score_arr = np.asarray(scores, dtype=float)
        unique_y = np.asarray(sorted(np.unique(y_arr).tolist()))
        if len(unique_y) < 2 or score_arr.size == 0:
            return np.nan

        if score_arr.ndim == 1:
            return float(roc_auc_score(y_arr, score_arr.reshape(-1)))

        if score_arr.ndim == 2 and score_arr.shape[1] > 2:
            if classes is None:
                class_arr = np.arange(score_arr.shape[1])
            else:
                class_arr = np.asarray(classes)
                if len(class_arr) != score_arr.shape[1]:
                    class_arr = np.arange(score_arr.shape[1])

            present_classes = np.asarray([c for c in class_arr if c in set(unique_y.tolist())])
            if len(present_classes) < 2:
                return np.nan

            keep_rows = np.isin(y_arr, present_classes)
            if keep_rows.sum() == 0 or len(np.unique(y_arr[keep_rows])) < 2:
                return np.nan

            col_idx = [int(np.where(class_arr == c)[0][0]) for c in present_classes]
            score_subset = score_arr[keep_rows][:, col_idx]
            y_subset = y_arr[keep_rows]

            if len(present_classes) == 2:
                positive = present_classes[1]
                return float(roc_auc_score((y_subset == positive).astype(int), score_subset[:, 1]))

            score_subset = _normalize_auc_scores(score_subset)
            y_encoded = np.asarray([
                int(np.where(present_classes == label)[0][0])
                for label in y_subset
            ])
            return float(
                roc_auc_score(
                    y_encoded,
                    score_subset,
                    labels=np.arange(len(present_classes)),
                    multi_class="ovr",
                )
            )
        if score_arr.ndim == 2 and score_arr.shape[1] == 2:
            return float(roc_auc_score(y_arr, score_arr[:, 1]))
        return float(roc_auc_score(y_arr, score_arr.reshape(-1)))
    except Exception:
        return np.nan


def _evaluate_classifier_metrics(clf, X, y, class_names=None, prefix: str | None = None) -> Dict[str, float]:
    try:
        pred = clf.predict(X)
    except Exception:
        return {"mcc": np.nan, "accuracy": np.nan, "auc": np.nan, "ece": np.nan, "brier": np.nan}

    scores = None
    try:
        if hasattr(clf, "predict_proba"):
            scores = clf.predict_proba(X)
        elif hasattr(clf, "decision_function"):
            scores = clf.decision_function(X)
    except Exception:
        scores = None

    return _prediction_metrics(y, pred, scores=scores, classes=getattr(clf, "classes_", None), class_names=class_names, prefix=prefix)


def _prototype_metrics(proto_vecs, proto_labels, X, y, class_names=None, prefix: str | None = None) -> Dict[str, float]:
    try:
        from otitenet.app.inference import prototype_distance_probabilities_from_distances

        dists = np.linalg.norm(X[:, None, :] - proto_vecs[None, :, :], axis=2)
        labels = np.unique(proto_labels)
        scores = np.zeros((X.shape[0], len(labels)), dtype=float)
        for label in labels:
            mask = proto_labels == label
            label_dist = np.min(dists[:, mask], axis=1) if np.any(mask) else np.full(X.shape[0], np.inf)
            for row_idx, dist in enumerate(label_dist):
                scores[row_idx, np.where(labels == label)[0][0]] = float(dist)
        prob_rows = []
        for row_distances in scores:
            prob_map = prototype_distance_probabilities_from_distances(
                {label: row_distances[idx] for idx, label in enumerate(labels)}
            )
            prob_rows.append([prob_map.get(label, 0.0) for label in labels])
        score_arr = np.asarray(prob_rows, dtype=float)
        pred = labels[np.argmax(score_arr, axis=1)] if score_arr.size else np.asarray([])
        return _prediction_metrics(y, pred, scores=score_arr, classes=labels, class_names=class_names, prefix=prefix)
    except Exception:
        return {"mcc": np.nan, "accuracy": np.nan, "auc": np.nan, "ece": np.nan, "brier": np.nan}


def _baseline_models(random_state: int = 1):
    return {
        "logreg": LogisticRegression(max_iter=1000, C=1.0, random_state=random_state),
        "ridge": RidgeClassifier(alpha=1.0),
        "naive_bayes": GaussianNB(),
        "linear_svc": LinearSVC(max_iter=5000, random_state=random_state),
        "rbf_svc": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
        "decision_tree": DecisionTreeClassifier(random_state=random_state),
        "lda": LinearDiscriminantAnalysis(),
        "qda": QuadraticDiscriminantAnalysis(),
    }


def _ensure_training_args(_args):
    """Patch missing args fields expected by TrainAE."""
    if not hasattr(_args, "bs"):
        _args.bs = 32
    if not hasattr(_args, "groupkfold"):
        _args.groupkfold = 1
    if not hasattr(_args, "random_recs"):
        _args.random_recs = 0
    if not hasattr(_args, "device"):
        _args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not hasattr(_args, "valid_dataset"):
        _args.valid_dataset = ""
    if not hasattr(_args, "prototypes_to_use"):
        _args.prototypes_to_use = "class"
    if not hasattr(_args, "normalize"):
        _args.normalize = "no"
    if not hasattr(_args, "classif_loss"):
        _args.classif_loss = ""
    return _args


def _encode_splits_for_args(_args):
    """Encode train/valid/test embeddings for one trained model."""
    from otitenet.train.train_triplet_new import TrainAE

    _args = _ensure_training_args(_args)

    model, _, prototypes, _, _, data, unique_labels, unique_batches, _ = load_model_and_prototypes(_args)

    train = TrainAE(
        _args,
        _args.path,
        load_tb=False,
        log_metrics=False,
        keep_models=True,
        log_inputs=False,
        log_plots=False,
        log_tb=False,
        log_tracking=False,
        log_mlflow=False,
        groupkfold=getattr(_args, "groupkfold", 1),
    )

    train.n_batches = len(unique_batches)
    train.n_cats = len(unique_labels)
    train.unique_batches = unique_batches
    train.unique_labels = unique_labels
    train.epoch = 1
    train.model = model
    train.params = {
        "n_neighbors": int(getattr(_args, "n_neighbors", 1)),
        "lr": 0,
        "wd": 0,
        "smoothing": 0,
        "is_transform": 0,
        "valid_dataset": getattr(_args, "valid_dataset", ""),
        "n_aug": int(getattr(_args, "n_aug", 0) or 0),
    }
    train.set_arcloss()

    unique_labels_arr = np.asarray(unique_labels)
    groups = []
    for split in ["train", "valid", "test"]:
        split_inputs = data.get("inputs", {}).get(split)
        if split_inputs is None or len(split_inputs) == 0:
            continue

        split_labels = np.asarray(data.get("labels", {}).get(split))
        split_cats = np.array([
            int(np.argwhere(label == unique_labels_arr).flatten()[0])
            for label in split_labels
        ])

        train.all_samples["inputs"][split] = split_inputs
        train.all_samples["labels"][split] = split_labels
        train.all_samples["old_labels"][split] = np.asarray(data.get("old_labels", {}).get(split, split_labels))
        train.all_samples["names"][split] = np.asarray(data.get("names", {}).get(split, np.arange(len(split_labels))))
        train.all_samples["cats"][split] = split_cats
        train.all_samples["batches"][split] = np.asarray(data.get("batches", {}).get(split, np.zeros(len(split_labels))))
        groups.append(split)

    model.eval()
    with torch.no_grad():
        train.make_encoded_values(groups=groups)

    encoded = {}
    for split in groups:
        X = train.all_samples["encoded_values"].get(split)
        y = train.all_samples["cats"].get(split)
        if X is not None and y is not None and len(X) > 0:
            encoded[split] = {"X": np.asarray(X), "y": np.asarray(y)}
    encoded["_class_names"] = [str(label) for label in unique_labels]

    if "train" not in encoded or "valid" not in encoded:
        raise RuntimeError("Could not encode train/valid embeddings.")

    return encoded


def _save_encoded_splits_for_inference(_args, encoded: Dict[str, Any]) -> list[str]:
    """Persist learned-head embeddings so inference never has to re-encode training data."""
    if not isinstance(encoded, dict):
        return []

    destinations = []
    for attr in ("log_path", "source_run_log_path", "Source Run Path"):
        value = str(getattr(_args, attr, "") or "").strip()
        if value:
            destinations.append(value)
    cache_path = get_optimization_cache_file_path(_args)
    cache_dir = os.path.dirname(cache_path)
    if cache_dir:
        destinations.append(cache_dir)

    try:
        params = get_model_params_path(_args)
        full_dir = os.path.join(f"logs/best_models/{_args.task}/{_args.model_name}", params)
        destinations.append(full_dir)
    except Exception:
        pass

    written = []
    seen = set()
    for dest_dir in destinations:
        if not dest_dir or dest_dir in seen:
            continue
        seen.add(dest_dir)
        os.makedirs(dest_dir, exist_ok=True)
        for split in ["train", "valid", "test"]:
            split_payload = encoded.get(split)
            if not isinstance(split_payload, dict):
                continue
            embeddings = split_payload.get("X")
            cats = split_payload.get("y")
            if embeddings is None or cats is None or len(embeddings) == 0:
                continue
            npz_path = os.path.join(dest_dir, f"{split}_encodings.npz")
            np.savez(
                npz_path,
                embeddings=np.asarray(embeddings),
                cats=np.asarray(cats),
                labels=np.asarray([str(label) for label in encoded.get("_class_names", [])]),
            )
            written.append(npz_path)

    return written


def _split_metric_fields(train_metrics, valid_metrics, test_metrics=None, all_metrics=None) -> Dict[str, Any]:
    test_metrics = test_metrics or {}
    all_metrics = all_metrics or {}
    out = {
        "train_mcc": train_metrics.get("mcc"),
        "valid_mcc": valid_metrics.get("mcc"),
        "test_mcc": test_metrics.get("mcc"),
        "all_mcc": all_metrics.get("mcc"),
        "train_accuracy": train_metrics.get("accuracy"),
        "valid_accuracy": valid_metrics.get("accuracy"),
        "test_accuracy": test_metrics.get("accuracy"),
        "train_auc": train_metrics.get("auc"),
        "valid_auc": valid_metrics.get("auc"),
        "test_auc": test_metrics.get("auc"),
        "all_auc": all_metrics.get("auc"),
        "ece": valid_metrics.get("ece"),
        "brier": valid_metrics.get("brier"),
        "valid_ece": valid_metrics.get("ece"),
        "valid_brier": valid_metrics.get("brier"),
        "train_confusion_matrix": train_metrics.get("train_confusion_matrix"),
        "train_confusion_labels": train_metrics.get("train_confusion_labels"),
        "valid_confusion_matrix": valid_metrics.get("valid_confusion_matrix"),
        "valid_confusion_labels": valid_metrics.get("valid_confusion_labels"),
        "test_confusion_matrix": test_metrics.get("test_confusion_matrix"),
        "test_confusion_labels": test_metrics.get("test_confusion_labels"),
        "valid_roc_fpr": valid_metrics.get("valid_roc_fpr"),
        "valid_roc_tpr": valid_metrics.get("valid_roc_tpr"),
        "test_roc_fpr": test_metrics.get("test_roc_fpr"),
        "test_roc_tpr": test_metrics.get("test_roc_tpr"),
    }
    for source in (valid_metrics, test_metrics):
        for key, value in source.items():
            if " F1 " in key or " Recall " in key or " Precision " in key or " Support " in key:
                out[key] = value
    return out


def _combine_splits(*splits):
    xs = [split[0] for split in splits if split[0] is not None and split[1] is not None]
    ys = [split[1] for split in splits if split[0] is not None and split[1] is not None]
    if not xs or not ys:
        return None, None
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _compute_knn_heads(X_train, y_train, X_valid, y_valid, k_values, X_test=None, y_test=None, on_head_start=None, class_names=None):
    mcc_per_k = []
    best_k = None
    best_mcc = -1.0

    for k in k_values:
        k_eff = max(1, min(int(k), len(X_train)))
        if on_head_start:
            on_head_start(f"KNN k={k_eff}")
        try:
            clf = KNeighborsClassifier(n_neighbors=k_eff, metric="minkowski")
            clf.fit(X_train, y_train)
            train_metrics = _evaluate_classifier_metrics(clf, X_train, y_train, class_names=class_names, prefix="train")
            valid_metrics = _evaluate_classifier_metrics(clf, X_valid, y_valid, class_names=class_names, prefix="valid")
            test_metrics = _evaluate_classifier_metrics(clf, X_test, y_test, class_names=class_names, prefix="test") if X_test is not None and y_test is not None else {}
            X_all, y_all = _combine_splits((X_train, y_train), (X_valid, y_valid), (X_test, y_test))
            all_metrics = _evaluate_classifier_metrics(clf, X_all, y_all, class_names=class_names) if X_all is not None else {}
            mcc = valid_metrics["mcc"]

            mcc_per_k.append({
                "k": int(k_eff),
                "mcc": float(mcc),
                **_split_metric_fields(train_metrics, valid_metrics, test_metrics, all_metrics),
            })

            if not pd.isna(mcc) and float(mcc) > best_mcc:
                best_mcc = float(mcc)
                best_k = int(k_eff)
        except Exception as e:
            mcc_per_k.append({"k": int(k_eff), "valid_mcc": np.nan, "mcc": np.nan, "error": str(e)})

    return {
        "best_k": best_k,
        "best_mcc": best_mcc,
        "mcc_per_k": mcc_per_k,
    }


def _compute_prototype_heads(X_train, y_train, X_valid, y_valid, strategies, components, X_test=None, y_test=None, on_head_start=None, class_names=None):
    out = {}

    for strategy in strategies:
        best_mcc = -1.0
        best_n_components = None
        best_n_prototypes = 0
        best_metrics = {}
        per_components = []

        for n_comp in components:
            n_comp = int(n_comp)
            if on_head_start:
                on_head_start(f"Prototype {str(strategy).upper()} n_comp={n_comp}")
            try:
                proto_dict = compute_prototypes_by_strategy(
                    X_train,
                    y_train,
                    strategy,
                    n_comp,
                    random_state=1,
                )
                proto_vecs, proto_labels = flatten_prototype_dict(proto_dict)

                if len(proto_vecs) == 0:
                    continue

                train_metrics = _prototype_metrics(proto_vecs, proto_labels, X_train, y_train, class_names=class_names, prefix="train")
                valid_metrics = _prototype_metrics(proto_vecs, proto_labels, X_valid, y_valid, class_names=class_names, prefix="valid")
                test_metrics = _prototype_metrics(proto_vecs, proto_labels, X_test, y_test, class_names=class_names, prefix="test") if X_test is not None and y_test is not None else {}
                X_all, y_all = _combine_splits((X_train, y_train), (X_valid, y_valid), (X_test, y_test))
                all_metrics = _prototype_metrics(proto_vecs, proto_labels, X_all, y_all, class_names=class_names) if X_all is not None else {}
                mcc = valid_metrics["mcc"]

                per_components.append(
                    {
                        "n_components": n_comp,
                        "mcc": float(mcc),
                        "n_prototypes": int(len(proto_vecs)),
                        **_split_metric_fields(train_metrics, valid_metrics, test_metrics, all_metrics),
                    }
                )

                if not pd.isna(mcc) and float(mcc) > best_mcc:
                    best_mcc = float(mcc)
                    best_n_components = n_comp
                    best_n_prototypes = int(len(proto_vecs))
                    best_metrics = _split_metric_fields(train_metrics, valid_metrics, test_metrics, all_metrics)

            except Exception as e:
                per_components.append(
                    {
                        "n_components": n_comp,
                        "mcc": np.nan,
                        "n_prototypes": 0,
                        "error": str(e),
                    }
                )

        out[strategy] = {
            "best_mcc": best_mcc if best_n_components is not None else None,
            "best_n_components": best_n_components,
            "n_prototypes": best_n_prototypes,
            "per_components": per_components,
        }
        if best_n_components is not None:
            out[strategy].update(best_metrics)

    return out


def _compute_baseline_heads(
    X_train,
    y_train,
    X_valid,
    y_valid,
    X_test=None,
    y_test=None,
    on_head_start=None,
    class_names=None,
    baseline_names=None,
):
    out = {}

    all_models = _baseline_models()
    selected_names = list(baseline_names or all_models.keys())
    for name in selected_names:
        clf = all_models.get(name)
        if clf is None:
            continue
        if on_head_start:
            on_head_start(format_classifier_config(f"baseline_{name}"))
        try:
            clf.fit(X_train, y_train)
            train_metrics = _evaluate_classifier_metrics(clf, X_train, y_train, class_names=class_names, prefix="train")
            valid_metrics = _evaluate_classifier_metrics(clf, X_valid, y_valid, class_names=class_names, prefix="valid")
            test_metrics = _evaluate_classifier_metrics(clf, X_test, y_test, class_names=class_names, prefix="test") if X_test is not None and y_test is not None else {}
            X_all, y_all = _combine_splits((X_train, y_train), (X_valid, y_valid), (X_test, y_test))
            all_metrics = _evaluate_classifier_metrics(clf, X_all, y_all, class_names=class_names) if X_all is not None else {}
            out[name] = {
                "mcc": valid_metrics.get("mcc"),
                **_split_metric_fields(train_metrics, valid_metrics, test_metrics, all_metrics),
            }
        except Exception as e:
            out[name] = {"mcc": None, "error": str(e)}

    return out


def _choose_best_config(result):
    best_config = None
    best_mcc = -1.0

    knn = result.get("knn", {}) or {}
    if knn.get("best_k") is not None and knn.get("best_mcc") is not None:
        best_config = str(knn["best_k"])
        best_mcc = float(knn["best_mcc"])

    for strategy, strat_data in (result.get("prototypes", {}) or {}).items():
        mcc = strat_data.get("best_mcc")
        n_comp = strat_data.get("best_n_components")
        if mcc is not None and n_comp is not None and float(mcc) > best_mcc:
            best_mcc = float(mcc)
            best_config = f"protot_{strategy}_{int(n_comp)}"

    for baseline_name, b_data in (result.get("baselines", {}) or {}).items():
        if not isinstance(b_data, dict):
            continue
        mcc = b_data.get("mcc")
        if mcc is not None and float(mcc) > best_mcc:
            best_mcc = float(mcc)
            best_config = f"baseline_{baseline_name}"

    return best_config, best_mcc


def _metrics_for_config(result, config):
    if config is None:
        return {}
    config = str(config)

    if config.isdigit():
        for item in (result.get("knn", {}) or {}).get("mcc_per_k", []) or []:
            if isinstance(item, dict) and str(item.get("k")) == config:
                return item
        return {}

    if config.startswith("protot_"):
        parts = config.split("_")
        if len(parts) >= 3:
            strategy = parts[1]
            data = (result.get("prototypes", {}) or {}).get(strategy, {}) or {}
            return data

    if config.startswith("baseline_"):
        baseline_name = config[len("baseline_"):]
        data = (result.get("baselines", {}) or {}).get(baseline_name, {}) or {}
        return data if isinstance(data, dict) else {}

    return {}


def train_heads_for_args(
    _args,
    k_values,
    prototype_strategies,
    prototype_components,
    baseline_names=None,
    include_knn=True,
    include_prototypes=True,
    include_baselines=True,
    overwrite_current_n_aug=True,
    progress_callback=None,
):
    """Compute learned-embedding classifier heads and write the optimization cache."""
    encoded = _encode_splits_for_args(_args)
    encoded_artifact_paths = _save_encoded_splits_for_inference(_args, encoded)

    X_train = encoded["train"]["X"]
    y_train = encoded["train"]["y"]
    X_valid = encoded["valid"]["X"]
    y_valid = encoded["valid"]["y"]
    X_test = encoded.get("test", {}).get("X")
    y_test = encoded.get("test", {}).get("y")
    class_names = encoded.get("_class_names")

    result = {
        "knn": {},
        "prototypes": {},
        "baselines": {},
        "best_k": None,
        "best_config": None,
        "best_mcc": -1.0,
        "best_valid_mcc": -1.0,
        "head_cache_version": LEARNED_HEAD_CACHE_VERSION,
        "n_train": int(len(y_train)),
        "n_valid": int(len(y_valid)),
        "n_test": int(len(y_test)) if y_test is not None else 0,
        "train_datasets": getattr(_args, "train_datasets", ""),
        "valid_dataset": getattr(_args, "valid_dataset", ""),
        "test_dataset": getattr(_args, "test_dataset", ""),
        "encoded_artifact_paths": encoded_artifact_paths,
        "train_encodings_path": next((p for p in encoded_artifact_paths if os.path.basename(p) == "train_encodings.npz"), None),
    }

    total_heads = 0
    if include_knn:
        total_heads += len(k_values)
    if include_prototypes:
        total_heads += len(prototype_strategies) * len(prototype_components)
    if include_baselines:
        total_heads += len(baseline_names or _baseline_models())
    head_index = 0

    def on_head_start(head_label: str):
        nonlocal head_index
        head_index += 1
        if progress_callback:
            progress_callback(
                {
                    "head": head_label,
                    "head_index": head_index,
                    "total_heads": max(total_heads, 1),
                    "heads_left": max(total_heads - head_index, 0),
                    "n_aug": int(getattr(_args, "n_aug", 0) or 0),
                }
            )

    if include_knn:
        result["knn"] = _compute_knn_heads(
            X_train,
            y_train,
            X_valid,
            y_valid,
            k_values,
            X_test=X_test,
            y_test=y_test,
            on_head_start=on_head_start,
            class_names=class_names,
        )

    if include_prototypes:
        result["prototypes"] = _compute_prototype_heads(
            X_train,
            y_train,
            X_valid,
            y_valid,
            strategies=prototype_strategies,
            components=prototype_components,
            X_test=X_test,
            y_test=y_test,
            on_head_start=on_head_start,
            class_names=class_names,
        )

    if include_baselines:
        result["baselines"] = _compute_baseline_heads(
            X_train,
            y_train,
            X_valid,
            y_valid,
            X_test=X_test,
            y_test=y_test,
            on_head_start=on_head_start,
            class_names=class_names,
            baseline_names=baseline_names,
        )

    best_config, best_mcc = _choose_best_config(result)
    result["best_k"] = best_config
    result["best_config"] = best_config
    result["best_mcc"] = float(best_mcc) if best_config is not None else -1.0
    result["best_valid_mcc"] = result["best_mcc"]
    result["best_head_metrics"] = _metrics_for_config(result, best_config)

    n_aug = int(getattr(_args, "n_aug", 0) or 0)
    cache_path = get_optimization_cache_file_path(_args)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                old_cache = pickle.load(f)
            if isinstance(old_cache, dict):
                cache.update(old_cache)
        except Exception:
            pass

    if overwrite_current_n_aug or n_aug not in cache:
        cache[n_aug] = result
    else:
        # Preserve old entry and put this one under a new numeric key.
        new_key = max([int(k) for k in cache.keys() if str(k).isdigit()] + [n_aug]) + 1
        cache[new_key] = result

    with open(cache_path, "wb") as f:
        pickle.dump(cache, f)

    return result, cache_path


def _clear_existing_heads_cache():
    for key in list(st.session_state.keys()):
        if key.startswith("learned_existing_heads_df") or key.startswith("learned_existing_errors"):
            st.session_state.pop(key, None)


def _refresh_leaderboard_state_after_head_training(ctx) -> None:
    try:
        from otitenet.app.pages.leaderboard import (
            _update_model_number_map,
            apply_active_top_models_selection,
            clear_leaderboard_data_caches,
            load_best_models_table,
        )

        active_task = st.session_state.get("production_task") or getattr(ctx.args, "task", None)
        # Head training updates the DB and CSV registries during the current
        # Streamlit session.  Invalidate manifest discovery before rebuilding;
        # otherwise the fraction summary may retain pre-training metrics for up
        # to the cache TTL (five minutes).
        clear_leaderboard_data_caches()
        leaderboard_df = load_best_models_table(ctx.cursor, task=active_task)
        leaderboard_df = apply_active_top_models_selection(leaderboard_df)
        _update_model_number_map(leaderboard_df)
        st.session_state["best_models_table"] = leaderboard_df
    except Exception as e:
        st.warning(f"Could not refresh leaderboard table after training heads: {e}")


def _sync_sidebar_context_to_trained_head(model_args, result: Dict[str, Any] | None) -> None:
    task = getattr(model_args, "task", None)
    if not _is_blank_value(task):
        st.session_state["production_task"] = str(task)

    result = result or {}
    train_datasets = result.get("train_datasets") or getattr(model_args, "train_datasets", "")
    valid_dataset = result.get("valid_dataset") or getattr(model_args, "valid_dataset", "")
    test_dataset = result.get("test_dataset") or getattr(model_args, "test_dataset", "")
    split_key = split_config_key(train_datasets, valid_dataset, test_dataset)
    if split_key.replace("|", "").strip():
        st.session_state["learned_last_trained_split_combo_key"] = split_key
        split_options = list(st.session_state.get("sidebar_split_combo_options") or [])
        if split_key not in split_options:
            st.session_state["sidebar_split_combo_options"] = split_options + [split_key]
        st.session_state["selected_train_datasets"] = str(train_datasets or "")
        st.session_state["selected_valid_dataset"] = str(valid_dataset or "")
        st.session_state["selected_test_dataset"] = str(test_dataset or "")


def _head_metrics_payload(model_row, model_args, result) -> Dict[str, Any] | None:
    if not isinstance(result, dict):
        return None

    model_id = model_row.get("Model ID") or model_row.get("id") or model_row.get("model_id") if isinstance(model_row, dict) else None
    log_path = model_row.get("Log Path") or model_row.get("log_path") if isinstance(model_row, dict) else getattr(model_args, "log_path", None)
    if _is_blank_value(model_id) and _is_blank_value(log_path):
        return None

    best_config = result.get("best_config") or result.get("best_k")
    metrics = result.get("best_head_metrics") or _metrics_for_config(result, best_config)
    valid_mcc = metrics.get("valid_mcc", result.get("best_valid_mcc", result.get("best_mcc")))
    if _is_blank_value(valid_mcc):
        return None

    def _metric(name):
        value = metrics.get(name)
        if _is_blank_value(value):
            return None
        try:
            return float(value)
        except Exception:
            return None

    train_datasets = result.get("train_datasets") or getattr(model_args, "train_datasets", "")
    valid_dataset = result.get("valid_dataset") or getattr(model_args, "valid_dataset", "")
    test_dataset = result.get("test_dataset") or getattr(model_args, "test_dataset", "")
    split_key = split_config_key(train_datasets, valid_dataset, test_dataset)
    model_dict = model_row if isinstance(model_row, dict) else {}

    return {
        "model_id": model_id,
        "model_name": model_dict.get("Model Name") or model_dict.get("model_name") or getattr(model_args, "model_name", None),
        "task": model_dict.get("Task") or model_dict.get("task") or getattr(model_args, "task", None),
        "log_path": log_path,
        "best_model_dir": model_dict.get("Best Model Dir") or model_dict.get("best_model_dir"),
        "source_run_log_path": model_dict.get("Source Run Path") or model_dict.get("source_run_log_path"),
        "artifact_log_path": model_dict.get("Artifact Log Path") or model_dict.get("artifact_log_path"),
        "best_config": str(best_config) if best_config is not None else None,
        "best_head_name": format_classifier_config(best_config),
        "best_head_family": _infer_head_family(best_config),
        "best_head_n_aug": int(getattr(model_args, "n_aug", 0) or 0),
        "train_mcc": _metric("train_mcc"),
        "valid_mcc": float(valid_mcc),
        "test_mcc": _metric("test_mcc"),
        "all_mcc": _metric("all_mcc"),
        "valid_accuracy": _metric("valid_accuracy"),
        "train_auc": _metric("train_auc"),
        "valid_auc": _metric("valid_auc"),
        "test_auc": _metric("test_auc"),
        "all_auc": _metric("all_auc"),
        "ece": _metric("ece"),
        "brier": _metric("brier"),
        "train_datasets": str(train_datasets or ""),
        "valid_dataset": str(valid_dataset or ""),
        "test_dataset": str(test_dataset or ""),
        "split_config_key": split_key,
    }


def _update_csv_rows(path: str, match_func, values: Dict[str, Any], append_row: Dict[str, Any] | None = None) -> int:
    if not path or not os.path.exists(path):
        return 0
    try:
        df = pd.read_csv(path, dtype=str).fillna("")
    except Exception:
        return 0

    if df.empty and append_row is None:
        return 0

    df = df.copy()
    for col in values:
        if col not in df.columns:
            df[col] = ""

    mask = df.apply(match_func, axis=1) if not df.empty else pd.Series([], dtype=bool)
    count = int(mask.sum()) if len(mask) else 0

    if count == 0 and append_row is not None:
        for col in append_row:
            if col not in df.columns:
                df[col] = ""
        for col in values:
            if col not in df.columns:
                df[col] = ""
        row = {col: "" for col in df.columns}
        row.update({k: "" if v is None else v for k, v in append_row.items() if k in row})
        row.update({k: "" if v is None else v for k, v in values.items() if k in row})
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True, sort=False)
        count = 1
    elif count:
        for col, value in values.items():
            df.loc[mask, col] = "" if value is None else value

    if count:
        df.to_csv(path, index=False)
    return count


def _persist_best_head_metrics_to_csv_registries(payload: Dict[str, Any]) -> None:
    path_candidates = {
        str(payload.get("log_path") or "").strip(),
        str(payload.get("best_model_dir") or "").strip(),
        str(payload.get("source_run_log_path") or "").strip(),
        str(payload.get("artifact_log_path") or "").strip(),
    }
    path_candidates = {p for p in path_candidates if p}

    csv_values = {
        "mcc": payload.get("valid_mcc"),
        "valid_mcc": payload.get("valid_mcc"),
        "train_mcc": payload.get("train_mcc"),
        "test_mcc": payload.get("test_mcc"),
        "all_mcc": payload.get("all_mcc"),
        "valid_accuracy": payload.get("valid_accuracy"),
        "train_auc": payload.get("train_auc"),
        "valid_auc": payload.get("valid_auc"),
        "test_auc": payload.get("test_auc"),
        "all_auc": payload.get("all_auc"),
        "ece": payload.get("ece"),
        "brier": payload.get("brier"),
        "best_head_config": payload.get("best_config"),
        "best_head_name": payload.get("best_head_name"),
        "best_head_family": payload.get("best_head_family"),
        "best_head_n_aug": payload.get("best_head_n_aug"),
        "head_config": payload.get("best_config"),
        "head_name": payload.get("best_head_name"),
        "head_family": payload.get("best_head_family"),
        "head_n_aug": payload.get("best_head_n_aug"),
        "train_datasets": payload.get("train_datasets"),
        "valid_dataset": payload.get("valid_dataset"),
        "test_dataset": payload.get("test_dataset"),
        "split_config_key": payload.get("split_config_key"),
    }

    run_ids = {
        os.path.basename(p.rstrip("/"))
        for p in path_candidates
        if os.path.basename(p.rstrip("/"))
    }

    def _path_match(row):
        row_paths = {
            str(row.get("model_dir", "") or "").strip(),
            str(row.get("run_log_path", "") or "").strip(),
            str(row.get("complete_log_path", "") or "").strip(),
            str(row.get("log_path", "") or "").strip(),
            str(row.get("source_run_log_path", "") or "").strip(),
            str(row.get("best_model_dir", "") or "").strip(),
        }
        row_ids = {os.path.basename(p.rstrip("/")) for p in row_paths if p}
        return bool(path_candidates.intersection({p for p in row_paths if p}) or run_ids.intersection(row_ids))

    best_models_path = "configs/best_models.csv"
    append_row = None
    if payload.get("best_model_dir"):
        append_row = {
            "task": payload.get("task"),
            "model_name": payload.get("model_name"),
            "model_dir": payload.get("best_model_dir"),
            "run_log_path": payload.get("source_run_log_path") or payload.get("log_path"),
            "is_best": "yes",
        }
    _update_csv_rows(best_models_path, _path_match, csv_values, append_row=append_row)

    task = str(payload.get("task") or "").strip()
    if task:
        models_csv_path = os.path.join("logs", "best_models", task, "models.csv")
        task_values = {
            **csv_values,
            "valid_mcc": payload.get("valid_mcc"),
            "train_datasets": str(payload.get("train_datasets") or "").replace(",", ";"),
            "split_config_key": str(payload.get("split_config_key") or "").replace(",", ";"),
        }
        _update_csv_rows(models_csv_path, _path_match, task_values)

    completed_values = {
        "valid_mcc": payload.get("valid_mcc"),
        "train_mcc": payload.get("train_mcc"),
        "test_mcc": payload.get("test_mcc"),
        "all_mcc": payload.get("all_mcc"),
        "valid_accuracy": payload.get("valid_accuracy"),
        "train_auc": payload.get("train_auc"),
        "valid_auc": payload.get("valid_auc"),
        "test_auc": payload.get("test_auc"),
        "all_auc": payload.get("all_auc"),
        "ece": payload.get("ece"),
        "brier": payload.get("brier"),
        "best_head_config": payload.get("best_config"),
        "best_head_name": payload.get("best_head_name"),
        "best_head_family": payload.get("best_head_family"),
        "best_head_n_aug": payload.get("best_head_n_aug"),
    }

    def _completed_match(row):
        return str(row.get("uuid", "") or "").strip() in run_ids

    _update_csv_rows("completed_runs_metrics.csv", _completed_match, completed_values)

    try:
        from otitenet.app.database import cleanup_duplicate_registry_csvs

        cleanup_duplicate_registry_csvs()
    except Exception:
        pass


def _persist_best_head_metrics_to_registry(ctx, model_row, model_args, result) -> None:
    payload = _head_metrics_payload(model_row, model_args, result)
    if not payload:
        return

    cursor = ctx.cursor
    conn = getattr(ctx, "conn", None)

    def _ensure_column(column_name: str, ddl: str) -> bool:
        try:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = DATABASE()
                  AND TABLE_NAME = 'best_models_registry'
                  AND COLUMN_NAME = %s
                """,
                (column_name,),
            )
            if cursor.fetchone()[0] == 0:
                cursor.execute(f"ALTER TABLE best_models_registry ADD COLUMN {ddl}")
                if conn:
                    conn.commit()
            return True
        except Exception:
            try:
                if conn:
                    conn.rollback()
            except Exception:
                pass
            return False

    optional_columns = {
        "valid_mcc": "valid_mcc FLOAT NULL",
        "test_mcc": "test_mcc FLOAT NULL",
        "valid_auc": "valid_auc FLOAT NULL",
        "test_auc": "test_auc FLOAT NULL",
        "train_mcc": "train_mcc FLOAT NULL",
        "train_auc": "train_auc FLOAT NULL",
        "all_mcc": "all_mcc FLOAT NULL",
        "all_auc": "all_auc FLOAT NULL",
        "valid_accuracy": "valid_accuracy FLOAT NULL",
        "ece": "ece FLOAT NULL",
        "brier": "brier FLOAT NULL",
        "best_head_config": "best_head_config VARCHAR(255) NULL",
        "best_head_name": "best_head_name VARCHAR(255) NULL",
        "best_head_family": "best_head_family VARCHAR(64) NULL",
        "best_head_n_aug": "best_head_n_aug INT NULL",
        "best_model_dir": "TEXT NULL",
        "source_run_log_path": "TEXT NULL",
    }
    available = {name for name, ddl in optional_columns.items() if _ensure_column(name, ddl)}

    assignments = [
        "mcc = %s",
    ]
    values = [
        payload.get("valid_mcc"),
    ]

    if "valid_mcc" in available:
        assignments.append("valid_mcc = %s")
        values.append(payload.get("valid_mcc"))
    if "test_mcc" in available:
        assignments.append("test_mcc = %s")
        values.append(payload.get("test_mcc"))
    if "valid_auc" in available:
        assignments.append("valid_auc = %s")
        values.append(payload.get("valid_auc"))
    if "test_auc" in available:
        assignments.append("test_auc = %s")
        values.append(payload.get("test_auc"))
    if "train_mcc" in available:
        assignments.append("train_mcc = %s")
        values.append(payload.get("train_mcc"))
    if "train_auc" in available:
        assignments.append("train_auc = %s")
        values.append(payload.get("train_auc"))
    if "all_mcc" in available:
        assignments.append("all_mcc = %s")
        values.append(payload.get("all_mcc"))
    if "all_auc" in available:
        assignments.append("all_auc = %s")
        values.append(payload.get("all_auc"))
    if "valid_accuracy" in available:
        assignments.append("valid_accuracy = %s")
        values.append(payload.get("valid_accuracy"))
    if "ece" in available:
        assignments.append("ece = %s")
        values.append(payload.get("ece"))
    if "brier" in available:
        assignments.append("brier = %s")
        values.append(payload.get("brier"))
    if "best_head_config" in available:
        assignments.append("best_head_config = %s")
        values.append(payload.get("best_config"))
    if "best_head_name" in available:
        assignments.append("best_head_name = %s")
        values.append(payload.get("best_head_name"))
    if "best_head_family" in available:
        assignments.append("best_head_family = %s")
        values.append(payload.get("best_head_family"))
    if "best_head_n_aug" in available:
        assignments.append("best_head_n_aug = %s")
        values.append(payload.get("best_head_n_aug"))

    where_parts = []
    where_values = []
    if _int_like_value(payload.get("model_id")):
        where_parts.append("id = %s")
        where_values.append(int(str(payload.get("model_id")).strip()))

    path_values = [
        payload.get("log_path"),
        payload.get("best_model_dir"),
        payload.get("source_run_log_path"),
        payload.get("artifact_log_path"),
    ]
    path_values = [str(v).strip() for v in path_values if not _is_blank_value(v)]
    if path_values:
        placeholders = ", ".join(["%s"] * len(path_values))
        where_parts.append(f"log_path IN ({placeholders})")
        where_values.extend(path_values)
        if "best_model_dir" in available:
            where_parts.append(f"best_model_dir IN ({placeholders})")
            where_values.extend(path_values)
        if "source_run_log_path" in available:
            where_parts.append(f"source_run_log_path IN ({placeholders})")
            where_values.extend(path_values)

    if not where_parts:
        _persist_best_head_metrics_to_csv_registries(payload)
        return

    where_clause = " OR ".join(f"({part})" for part in where_parts)
    values.extend(where_values)

    try:
        cursor.execute(f"UPDATE best_models_registry SET {', '.join(assignments)} WHERE {where_clause}", tuple(values))
        if conn:
            conn.commit()
    except Exception:
        try:
            if conn:
                conn.rollback()
        except Exception:
            pass

    _persist_best_head_metrics_to_csv_registries(payload)


def _result_summary_row(model_row, result, cache_path):
    model_id = None
    model_name = None

    if isinstance(model_row, dict):
        model_id = model_row.get("Model ID") or model_row.get("id") or model_row.get("model_id")
        model_name = model_row.get("Model Name") or model_row.get("model_name") or model_row.get("model")

    return {
        "Status": "trained",
        "Model ID": model_id,
        "Model": model_name,
        "Architecture": _architecture_from_model_row(model_row),
        "n_calibration": _first_nonblank(
            result.get("n_calibration"),
            model_row.get("n_calibration") if isinstance(model_row, dict) else None,
            model_row.get("N_Calibration") if isinstance(model_row, dict) else None,
        ),
        "N Aug": model_row.get("N_Aug", model_row.get("n_aug")) if isinstance(model_row, dict) else None,
        "Best Config": result.get("best_config"),
        "Best Head": format_classifier_config(result.get("best_config")),
        "Best Valid MCC": result.get("best_valid_mcc", result.get("best_mcc")),
        "Best Test MCC": (result.get("best_head_metrics") or {}).get("test_mcc"),
        "Best Valid AUC": (result.get("best_head_metrics") or {}).get("valid_auc"),
        "Best Test AUC": (result.get("best_head_metrics") or {}).get("test_auc"),
        "Train Datasets": result.get("train_datasets") or (model_row.get("train_datasets") if isinstance(model_row, dict) else None),
        "Valid Dataset": result.get("valid_dataset") or (model_row.get("valid_dataset") if isinstance(model_row, dict) else None),
        "Test Dataset": result.get("test_dataset") or (model_row.get("test_dataset") if isinstance(model_row, dict) else None),
        "N train": result.get("n_train"),
        "N valid": result.get("n_valid"),
        "N test": result.get("n_test"),
        "Cache Path": cache_path,
    }


def _metric_present(value) -> bool:
    if value is None:
        return False
    try:
        return not pd.isna(value)
    except Exception:
        return True


def _int_like_value(value) -> bool:
    if _is_blank_value(value):
        return False
    try:
        int(str(value).strip())
        return True
    except Exception:
        return False


def _load_n_aug_cache_entry(_args, n_aug: int) -> Tuple[Dict[str, Any] | None, str]:
    """Load an existing n_aug result from the same merged cache view used by the app."""
    cache_path = get_optimization_cache_file_path(_args)
    try:
        cache = load_optimization_cache_dict(_args) or {}
    except Exception:
        cache = {}

    if not isinstance(cache, dict):
        return None, cache_path

    n_aug_int = int(n_aug)
    candidates = [cache.get(n_aug_int), cache.get(str(n_aug_int))]
    entry = next((x for x in candidates if isinstance(x, dict)), None)
    return entry, cache_path


def _cache_summary_row(model_row, _args, n_aug: int, status: str) -> Dict[str, Any]:
    entry, cache_path = _load_n_aug_cache_entry(_args, n_aug)
    if not entry:
        return {
            "Status": "error_missing_cache_entry",
            "Model ID": model_row.get("Model ID") if isinstance(model_row, dict) else None,
            "Model": model_row.get("Model Name") if isinstance(model_row, dict) else getattr(_args, "model_name", None),
            "Architecture": _architecture_from_model_row(model_row, _args),
            "N Aug": int(n_aug),
            "Best Config": None,
            "Best Head": None,
            "Best Valid MCC": None,
            "N train": None,
            "N valid": None,
            "Cache Path": cache_path,
        }
    row = _result_summary_row(model_row, entry, cache_path)
    row["Status"] = status
    row["N Aug"] = int(n_aug)
    return row


def _cache_has_n_aug_entry(_args, n_aug: int) -> Tuple[bool, str]:
    """Return True when this model/split/n_aug already has usable trained heads.

    "Skip existing" should not depend on the current cache schema version or on
    optional metrics such as ROC/AUC.  If a head configuration and validation MCC
    were already computed, the expensive head-training job is considered done.
    """
    entry, cache_path = _load_n_aug_cache_entry(_args, n_aug)
    if not isinstance(entry, dict) or not entry:
        return False, cache_path

    best_config = entry.get("best_config")
    if best_config is None:
        best_config = entry.get("best_k")

    metrics = entry.get("best_head_metrics") or {}
    valid_mcc = None
    if isinstance(metrics, dict):
        valid_mcc = metrics.get("valid_mcc", metrics.get("mcc"))
    if not _metric_present(valid_mcc):
        valid_mcc = entry.get("best_valid_mcc", entry.get("best_mcc"))

    return bool(best_config is not None and _metric_present(valid_mcc)), cache_path


def _delete_n_aug_cache_entry(_args, n_aug: int) -> Tuple[bool, str]:
    cache_path = get_optimization_cache_file_path(_args)
    if not os.path.exists(cache_path):
        return False, cache_path
    try:
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
    except Exception:
        return False, cache_path
    if not isinstance(cache, dict):
        return False, cache_path

    n_aug_int = int(n_aug)
    removed = False
    for key in (n_aug_int, str(n_aug_int)):
        if key in cache:
            cache.pop(key, None)
            removed = True
    if removed:
        with open(cache_path, "wb") as f:
            pickle.dump(cache, f)
    return removed, cache_path


def _int_model_identifier(value):
    try:
        if value is None or pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return int(float(str(value).strip()))
    except Exception:
        return None


def _delete_db_heads_for_n_aug(ctx, model_row, _args, n_aug: int) -> int:
    cursor = getattr(ctx, "cursor", None)
    conn = getattr(ctx, "conn", None)
    if cursor is None or conn is None:
        return 0

    row = model_row if isinstance(model_row, dict) else {}
    model_id = _int_model_identifier(
        row.get("Registry ID")
        or row.get("DB Model ID")
        or getattr(_args, "model_id", None)
    )
    log_path = str(
        row.get("Log Path")
        or row.get("Best Model Dir")
        or getattr(_args, "log_path", "")
        or ""
    ).strip()

    clauses = []
    params = []
    if model_id is not None:
        clauses.append("model_id = %s")
        params.append(model_id)
    if log_path:
        clauses.append("log_path = %s")
        params.append(log_path)
    if not clauses:
        return 0

    try:
        cursor.execute(
            f"DELETE FROM learned_embedding_heads WHERE n_aug = %s AND ({' OR '.join(clauses)})",
            tuple([int(n_aug)] + params),
        )
        deleted = int(getattr(cursor, "rowcount", 0) or 0)
        conn.commit()
        return deleted
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        return 0


def _resolved_model_path_for_args(_args) -> str:
    params = get_model_params_path(_args)
    parts = params.split("/")
    base_params = "/".join(parts[:-3]) if len(parts) > 3 else params
    base_dir = f"logs/best_models/{_args.task}/{_args.model_name}/{base_params}"
    model_path, _proto_path, _resolved_k = resolve_model_paths(
        base_dir,
        str(getattr(_args, "normalize", "no")),
        str(getattr(_args, "dist_fct", "euclidean")),
        int(getattr(_args, "n_neighbors", 1) or 1),
    )
    if (
        not os.path.exists(model_path)
        and bool(getattr(_args, "split_config_in_path", False) or getattr(_args, "_split_config_in_path", False))
    ):
        old_split_flag = getattr(_args, "split_config_in_path", False)
        old_private_flag = getattr(_args, "_split_config_in_path", False)
        try:
            _args.split_config_in_path = False
            _args._split_config_in_path = False
            legacy_params = get_model_params_path(_args)
            legacy_parts = legacy_params.split("/")
            legacy_base_params = "/".join(legacy_parts[:-3]) if len(legacy_parts) > 3 else legacy_params
            legacy_base_dir = f"logs/best_models/{_args.task}/{_args.model_name}/{legacy_base_params}"
            legacy_model_path, _legacy_proto_path, _legacy_k = resolve_model_paths(
                legacy_base_dir,
                str(getattr(_args, "normalize", "no")),
                str(getattr(_args, "dist_fct", "euclidean")),
                int(getattr(_args, "n_neighbors", 1) or 1),
            )
            if os.path.exists(legacy_model_path):
                return legacy_model_path
        finally:
            _args.split_config_in_path = old_split_flag
            _args._split_config_in_path = old_private_flag
    return model_path


def _checkpoint_class_count(model_path: str) -> int | None:
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        return None

    normalized = {}
    for key, value in state.items():
        norm_key = str(key).replace("module.", "", 1)
        normalized[norm_key] = value

    for key in ("subcenters", "linear.weight", "linear.bias"):
        value = normalized.get(key)
        if value is not None and hasattr(value, "shape") and len(value.shape) > 0:
            return int(value.shape[0])
    return None


def _checkpoint_task_mismatch(_args) -> Tuple[bool, str, str | None]:
    try:
        expected_n_cats = len(labels_for_task(getattr(_args, "task", None)))
    except Exception:
        return False, "", None

    try:
        model_path = _resolved_model_path_for_args(_args)
    except Exception as e:
        return False, f"Could not resolve checkpoint path before training: {e}", None

    if not os.path.exists(model_path):
        return False, "", model_path

    try:
        checkpoint_n_cats = _checkpoint_class_count(model_path)
    except Exception as e:
        return False, f"Could not inspect checkpoint class count before training: {e}", model_path

    if checkpoint_n_cats is not None and checkpoint_n_cats != expected_n_cats:
        return (
            True,
            "Model/task class-count mismatch before classifier-head training. "
            f"checkpoint_n_cats={checkpoint_n_cats}, task_n_cats={expected_n_cats}, "
            f"task={getattr(_args, 'task', None)}, model_path={model_path}. "
            "Retrain this neural-network model for the active task before recalculating heads.",
            model_path,
        )
    return False, "", model_path


def _is_class_count_mismatch_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return (
        "model/task class-count mismatch" in message
        or ("checkpoint_n_cats" in message and "dataset_n_cats" in message)
        or "size mismatch for subcenters" in message
    )


def _extract_model_path_from_error(exc: Exception) -> str | None:
    match = re.search(r"model_path=([^\n]+?\.pth)", str(exc))
    if match:
        return match.group(1).strip()
    return None


def _training_status_row(
    model_row: Dict[str, Any],
    model_args,
    n_aug: int,
    status: str,
    message: str,
    cache_path: str | None = None,
) -> Dict[str, Any]:
    model_id = model_row.get("Model ID") if isinstance(model_row, dict) else getattr(model_args, "model_id", None)
    model_name = None
    if isinstance(model_row, dict):
        model_name = model_row.get("Model Name") or model_row.get("model_name") or model_row.get("Model")
    model_name = model_name or getattr(model_args, "model_name", None)

    return {
        "Status": status,
        "Model ID": model_id,
        "Model": model_name,
        "n_calibration": _first_nonblank(
            model_row.get("n_calibration") if isinstance(model_row, dict) else None,
            model_row.get("N_Calibration") if isinstance(model_row, dict) else None,
            getattr(model_args, "n_calibration", None),
        ),
        "N Aug": int(n_aug),
        "Best Config": None,
        "Best Head": None,
        "Best Valid MCC": None,
        "Best Test MCC": None,
        "Best Valid AUC": None,
        "Best Test AUC": None,
        "N train": None,
        "N valid": None,
        "N test": None,
        "Message": message,
        "Cache Path": cache_path or message,
    }


def _current_sidebar_model_row(ctx, n_aug: int) -> Dict[str, Any]:
    selected = dict(st.session_state.get("selected_model_params", {}) or {})
    selection_key = st.session_state.get("selected_model_selection_key")
    model_number = None
    if selection_key:
        model_number = st.session_state.get("model_number_map", {}).get(selection_key)

    model_id = _first_nonblank(
        selected.get("Model ID"),
        selected.get("model_id"),
        getattr(ctx.args, "model_id", None),
    )
    model_name = _first_nonblank(
        selected.get("Model Name"),
        selected.get("model_name"),
        getattr(ctx.args, "model_name", None),
    )
    log_path = _first_nonblank(
        selected.get("Log Path"),
        selected.get("log_path"),
        getattr(ctx.args, "log_path", None),
    )
    model_number = _first_nonblank(selected.get("#"), selected.get("model_number"), model_number)
    if _is_blank_value(model_number):
        try:
            table_obj = st.session_state.get("best_models_table")
            table = pd.DataFrame(table_obj) if table_obj is not None else pd.DataFrame()
            for _, row in table.iterrows():
                row_id = _first_nonblank(row.get("Model ID"), row.get("id"), row.get("model_id"))
                row_log_path = _first_nonblank(row.get("Log Path"), row.get("log_path"))
                if (not _is_blank_value(model_id) and str(row_id) == str(model_id)) or (
                    not _is_blank_value(log_path) and str(row_log_path) == str(log_path)
                ):
                    model_number = row.get("#")
                    break
        except Exception:
            pass

    return {
        **selected,
        "Model ID": model_id,
        "model_id": model_id,
        "Model Name": model_name,
        "model_name": model_name,
        "#": model_number,
        "Task": selected.get("Task") or selected.get("task") or getattr(ctx.args, "task", None),
        "Log Path": log_path,
        "train_datasets": selected.get("train_datasets") or getattr(ctx.args, "train_datasets", None),
        "valid_dataset": selected.get("valid_dataset") or getattr(ctx.args, "valid_dataset", None),
        "test_dataset": selected.get("test_dataset") or getattr(ctx.args, "test_dataset", None),
        "n_calibration": _first_nonblank(
            selected.get("n_calibration"),
            selected.get("N_Calibration"),
            getattr(ctx.args, "n_calibration", None),
        ),
        "N_Calibration": _first_nonblank(
            selected.get("n_calibration"),
            selected.get("N_Calibration"),
            getattr(ctx.args, "n_calibration", None),
        ),
        "N_Aug": int(n_aug),
    }


def _model_training_label(model_row, model_args, n_aug_label) -> str:
    model_id = None
    model_name = getattr(model_args, "model_name", None)
    model_number = None
    if isinstance(model_row, dict):
        model_id = _first_nonblank(model_row.get("Model ID"), model_row.get("id"), model_row.get("model_id"))
        model_name = _first_nonblank(model_row.get("Model Name"), model_row.get("model_name"), model_row.get("Model"), model_name)
        model_number = _first_nonblank(model_row.get("#"), model_row.get("model_number"))

    if not _is_blank_value(model_number) and not _is_blank_value(model_id):
        return f"model #{model_number} / ID {model_id} / n_aug={n_aug_label}"
    if not _is_blank_value(model_id):
        return f"model ID {model_id} ({model_name}) / n_aug={n_aug_label}"
    if not _is_blank_value(model_name):
        return f"{model_name} / n_aug={n_aug_label}"
    return f"current sidebar model / n_aug={n_aug_label}"



def _parse_int_list(text, default=None):
    if default is None:
        default = [0]

    if text is None:
        return default

    raw = str(text).strip()
    if not raw:
        return default

    vals = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            vals.append(int(float(part)))
        except Exception:
            pass

    return vals or default


def _display_training_results(payload: Dict[str, Any], replay: bool = False):
    if not payload:
        return

    summary_rows = payload.get("summary_rows") or []
    trained_head_rows = payload.get("trained_head_rows") or []
    trained_head_errors = payload.get("trained_head_errors") or []

    st.success("Last classifier-head training finished." if replay else "Finished classifier-head training.")
    if summary_rows:
        st.dataframe(_arrow_safe_dataframe(pd.DataFrame(summary_rows)), use_container_width=True)

    if trained_head_rows:
        st.subheader("Classifier heads now available for trained jobs")
        trained_heads_df = pd.DataFrame(trained_head_rows)
        if "Valid MCC" in trained_heads_df.columns:
            trained_heads_df["Valid MCC"] = pd.to_numeric(trained_heads_df["Valid MCC"], errors="coerce")
            trained_heads_df = trained_heads_df.sort_values(
                ["Model ID", "N Aug", "Valid MCC"],
                ascending=[True, True, False],
                na_position="last",
            )
        trained_cols = [
            "Model ID",
            "Model",
            "Architecture",
            "Inference Train Samples",
            "n_calibration",
            "N Aug",
            "Classifier",
            "Head",
            "Train MCC",
            "Valid MCC",
            "Test MCC",
            "Valid Accuracy",
            "Test Accuracy",
            "Train AUC",
            "Valid AUC",
            "Test AUC",
            "Config",
            "Details",
        ]
        trained_cols = [c for c in trained_cols if c in trained_heads_df.columns]
        st.dataframe(_arrow_safe_dataframe(trained_heads_df[trained_cols]), use_container_width=True)

    if trained_head_errors:
        with st.expander("Trained-job heads that could not be reloaded"):
            st.dataframe(_arrow_safe_dataframe(pd.DataFrame(trained_head_errors)), use_container_width=True)


def _merge_recent_training_heads(heads_df: pd.DataFrame) -> pd.DataFrame:
    payload = st.session_state.get("learned_last_training_payload") or {}
    recent_rows = payload.get("trained_head_rows") or []
    if not recent_rows:
        return heads_df

    recent_df = pd.DataFrame(recent_rows)
    if recent_df.empty:
        return heads_df

    base_df = heads_df if heads_df is not None else pd.DataFrame()
    combined = pd.concat([base_df, recent_df], ignore_index=True)
    if combined.empty:
        return combined

    dedupe_cols = [
        col
        for col in ["Model ID", "Log Path", "Model", "N Aug", "Family", "Classifier", "Config"]
        if col in combined.columns
    ]
    if dedupe_cols:
        combined = combined.drop_duplicates(subset=dedupe_cols, keep="last")
    return combined


def _render_training_controls(ctx):
    st.subheader("Train / recalculate classifier heads")

    st.caption(
        "This does not retrain the neural network. It freezes the selected embedding model, "
        "encodes train/valid samples, then fits KNN, prototype, and baseline classifier heads. "
        "Settings are batched: changing them does not rerun the page until you submit the form."
    )

    with st.form("learned_embedding_training_settings_form", clear_on_submit=False):
        with st.expander("Training settings", expanded=True):
            c1, c2, c3 = st.columns(3)

            with c1:
                train_target = st.radio(
                    "What to train",
                    [
                        "Current sidebar model",
                        "Repeated-holdout winners (all repeats)",
                        "Top N models in bulk",
                    ],
                    index=0,
                    key="learned_train_target",
                )
                bulk_all_models = st.checkbox(
                    "Bulk: all available models",
                    value=True,
                    key="learned_train_all_models",
                    disabled=(train_target != "Top N models in bulk"),
                )

                bulk_top_n = st.number_input(
                    "Bulk: top N models",
                    min_value=1,
                    max_value=200,
                    value=20,
                    step=1,
                    key="learned_train_bulk_top_n",
                    disabled=(train_target != "Top N models in bulk") or bulk_all_models,
                )

            with c2:
                k_max = st.number_input(
                    "Max K for KNN",
                    min_value=1,
                    max_value=100,
                    value=20,
                    step=1,
                    key="learned_train_k_max",
                )

                proto_max = st.number_input(
                    "Max prototype components",
                    min_value=1,
                    max_value=20,
                    value=5,
                    step=1,
                    key="learned_train_proto_max",
                )

            with c3:
                current_n_aug = int(getattr(ctx.args, "n_aug", 0) or 0)
                n_aug_text = st.text_input(
                    "n_aug value(s)",
                    value=str(current_n_aug),
                    key="learned_train_n_aug_values",
                    help=(
                        "One or more n_aug values, comma-separated. "
                        "Example: 0,1,2. Each value is saved as a separate key in knn_optimization_cache.pkl."
                    ),
                )
                include_knn = st.checkbox("KNN", value=True, key="learned_train_include_knn")
                include_prototypes = st.checkbox("Prototypes", value=True, key="learned_train_include_prototypes")
                include_baselines = st.checkbox("Baselines", value=True, key="learned_train_include_baselines")
                skip_existing = st.checkbox(
                    "Skip already computed models / n_aug",
                    value=True,
                    key="learned_train_skip_existing",
                    help=(
                        "Skip a model/split/n_aug whenever usable classifier heads already exist, "
                        "including entries from older compatible cache versions. Uncheck to recalculate them."
                    ),
                )

            prototype_strategies = st.multiselect(
                "Prototype strategies",
                ["mean", "kmeans", "gmm"],
                default=["mean", "kmeans", "gmm"],
                key="learned_train_proto_strategies",
                disabled=not include_prototypes,
            )
            baseline_options = list(BASELINE_DISPLAY_NAMES.keys())
            baseline_labels = {name: BASELINE_DISPLAY_NAMES.get(name, name) for name in baseline_options}
            selected_baselines = st.multiselect(
                "Baseline classifiers",
                baseline_options,
                default=baseline_options,
                format_func=lambda name: baseline_labels.get(name, name),
                key="learned_train_baseline_classifiers",
                disabled=not include_baselines,
            )

        run = st.form_submit_button(
            "🚀 Train / recalculate heads",
            type="primary",
        )

    if not run:
        _display_training_results(st.session_state.get("learned_last_training_payload"), replay=True)
        return

    clear_cached_model()
    skip_existing = bool(st.session_state.get("learned_train_skip_existing", skip_existing))
    force_retrain = not skip_existing
    overwrite = force_retrain
    if force_retrain:
        st.info("Force retrain enabled: existing n_aug cache entries will be deleted and recalculated.")

    k_values = list(range(1, int(k_max) + 1))
    proto_components = list(range(1, int(proto_max) + 1))
    prototype_strategies = prototype_strategies or ["mean"]
    selected_baselines = selected_baselines if include_baselines else []
    n_aug_values = _parse_int_list(n_aug_text, default=[int(getattr(ctx.args, "n_aug", 0) or 0)])
    if not include_knn and not include_prototypes and not selected_baselines:
        st.error("Select at least one head family or one baseline classifier to train.")
        return

    summary_rows = []

    if train_target == "Current sidebar model":
        jobs = []
        for n_aug in n_aug_values:
            row_with_aug = _current_sidebar_model_row(ctx, int(n_aug))
            try:
                model_args = args_from_model_row(ctx.args, row_with_aug)
                model_args.n_aug = int(n_aug)
                jobs.append((row_with_aug, model_args))
            except Exception as e:
                summary_rows.append(
                    {
                        "Status": "error_building_args",
                        "Model ID": row_with_aug.get("Model ID"),
                        "Model": row_with_aug.get("Model Name") or row_with_aug.get("model_name"),
                        "N Aug": int(n_aug),
                        "Best Config": None,
                        "Best Head": None,
                        "Best Valid MCC": None,
                        "N train": None,
                        "N valid": None,
                        "Cache Path": f"ERROR while building args: {e}",
                    }
                )
    elif train_target == "Repeated-holdout winners (all repeats)":
        top_models = _load_repeated_holdout_winners(ctx)
        st.caption(
            f"Selected {len(top_models)} validation-MCC winner(s): one model per "
            "architecture × repeat × support cell, across every dataset path in the active task."
        )
        jobs = []
        for _, row in top_models.iterrows():
            row_dict = row.to_dict()
            for n_aug in n_aug_values:
                try:
                    model_args = args_from_model_row(ctx.args, row_dict)
                    model_args.n_aug = int(n_aug)
                    row_with_aug = dict(row_dict)
                    row_with_aug["N_Aug"] = int(n_aug)
                    jobs.append((row_with_aug, model_args))
                except Exception as e:
                    summary_rows.append(
                        {
                            "Status": "error_building_args",
                            "Model ID": row_dict.get("Model ID") or row_dict.get("id"),
                            "Model": row_dict.get("Model Name") or row_dict.get("model_name"),
                            "N Aug": int(n_aug),
                            "Best Config": None,
                            "Best Head": None,
                            "Best Valid MCC": None,
                            "N train": None,
                            "N valid": None,
                            "Cache Path": f"ERROR while building args: {e}",
                        }
                    )
    else:
        bulk_model_limit = 99999 if bulk_all_models else int(bulk_top_n)
        top_models = _load_top_models(ctx, bulk_model_limit)
        st.caption(f"Bulk head training selected {len(top_models)} available model row(s).")
        jobs = []

        for _, row in top_models.iterrows():
            row_dict = row.to_dict()
            for n_aug in n_aug_values:
                try:
                    model_args = args_from_model_row(ctx.args, row_dict)
                    model_args.n_aug = int(n_aug)
                    row_with_aug = dict(row_dict)
                    row_with_aug["N_Aug"] = int(n_aug)
                    jobs.append((row_with_aug, model_args))
                except Exception as e:
                    summary_rows.append(
                        {
                            "Status": "error_building_args",
                            "Model ID": row_dict.get("Model ID") or row_dict.get("id"),
                            "Model": row_dict.get("Model Name") or row_dict.get("model_name"),
                            "N Aug": int(n_aug),
                            "Best Config": None,
                            "Best Head": None,
                            "Best Valid MCC": None,
                            "N train": None,
                            "N valid": None,
                            "Cache Path": f"ERROR while building args: {e}",
                        }
                    )

    def _stack_key(model_row, model_args):
        if isinstance(model_row, dict):
            return (
                model_row.get("Model ID")
                or model_row.get("id")
                or model_row.get("Log Path")
                or getattr(model_args, "model_name", "model")
            )
        return getattr(model_args, "model_id", None) or getattr(model_args, "model_name", "model")

    def _stack_meta(model_row, model_args):
        if isinstance(model_row, dict):
            return {
                "Model ID": model_row.get("Model ID") or model_row.get("id"),
                "Model": model_row.get("Model Name") or model_row.get("model_name") or getattr(model_args, "model_name", None),
            }
        return {"Model ID": getattr(model_args, "model_id", None), "Model": getattr(model_args, "model_name", None)}

    stack_totals: Dict[Any, int] = {}
    stack_done: Dict[Any, int] = {}
    stack_status: Dict[Any, str] = {}
    stack_rows: Dict[Any, Dict[str, Any]] = {}
    for model_row, model_args in jobs:
        key = _stack_key(model_row, model_args)
        stack_totals[key] = stack_totals.get(key, 0) + 1
        stack_done.setdefault(key, 0)
        stack_status.setdefault(key, "pending")
        stack_rows.setdefault(key, _stack_meta(model_row, model_args))

    progress = st.progress(0)
    status = st.empty()
    head_progress = st.progress(0)

    def _log_training_update(message: str, level: str = "info"):
        return None

    def _render_training_tracker(current_key=None):
        return None

    def _finish_job(key, state: str, idx: int):
        stack_done[key] = min(stack_done.get(key, 0) + 1, stack_totals.get(key, 1))
        stack_status[key] = state
        progress.progress((idx + 1) / max(len(jobs), 1))
        _render_training_tracker()

    for idx, (model_row, model_args) in enumerate(jobs):
        n_aug_label = getattr(model_args, "n_aug", model_row.get("N_Aug") if isinstance(model_row, dict) else "?")
        model_label = _model_training_label(model_row, model_args, n_aug_label)
        stack_key = _stack_key(model_row, model_args)
        stack_index = stack_done.get(stack_key, 0) + 1
        stack_total = max(stack_totals.get(stack_key, 1), 1)
        head_progress.progress(0)

        mismatch, mismatch_message, checkpoint_path = _checkpoint_task_mismatch(model_args)
        if mismatch:
            message = (
                f"Skipping classifier-head training for {model_label} "
                f"({idx + 1}/{len(jobs)}, model stack {stack_index}/{stack_total}): "
                f"{mismatch_message}"
            )
            status.warning(message)
            _log_training_update(message, "warning")
            summary_rows.append(
                _training_status_row(
                    model_row,
                    model_args,
                    int(n_aug_label),
                    "skipped_class_mismatch",
                    mismatch_message,
                    cache_path=checkpoint_path,
                )
            )
            _finish_job(stack_key, "skipped_class_mismatch", idx)
            continue

        if skip_existing and not force_retrain:
            has_cache_entry, cache_path = _cache_has_n_aug_entry(model_args, int(n_aug_label))
            if has_cache_entry:
                message = (
                    f"Skipping existing classifier heads for {model_label} "
                    f"({idx + 1}/{len(jobs)}, model stack {stack_index}/{stack_total})"
                )
                status.info(message)
                _log_training_update(message)
                cache_entry, _ = _load_n_aug_cache_entry(model_args, int(n_aug_label))
                _sync_sidebar_context_to_trained_head(model_args, cache_entry)
                _persist_best_head_metrics_to_registry(ctx, model_row, model_args, cache_entry)
                summary_rows.append(_cache_summary_row(model_row, model_args, int(n_aug_label), "skipped_existing"))
                _finish_job(stack_key, "skipped_existing", idx)
                continue

        if force_retrain:
            removed_cache_entry, cache_path = _delete_n_aug_cache_entry(model_args, int(n_aug_label))
            if removed_cache_entry:
                _log_training_update(
                    f"Deleted existing n_aug={int(n_aug_label)} cache entry for {model_label}: {cache_path}"
                )
            deleted_db_heads = _delete_db_heads_for_n_aug(ctx, model_row, model_args, int(n_aug_label))
            if deleted_db_heads:
                _log_training_update(
                    f"Deleted {deleted_db_heads} stored learned-head DB row(s) for n_aug={int(n_aug_label)} "
                    f"before force retrain."
                )

        message = (
            f"Encoding embeddings for {model_label} "
            f"({idx + 1}/{len(jobs)}, model/n_aug job {stack_index}/{stack_total})"
        )
        status.info(message)
        _log_training_update(message)
        job_state = "trained"

        def _head_progress_callback(info):
            head_index = int(info.get("head_index", 0) or 0)
            total_heads = max(int(info.get("total_heads", 1) or 1), 1)
            head_progress.progress(min(head_index / total_heads, 1.0))


        try:
            result, cache_path = train_heads_for_args(
                model_args,
                k_values=k_values,
                prototype_strategies=prototype_strategies,
                prototype_components=proto_components,
                baseline_names=selected_baselines,
                include_knn=include_knn,
                include_prototypes=include_prototypes,
                include_baselines=include_baselines,
                overwrite_current_n_aug=overwrite,
                progress_callback=_head_progress_callback,
            )
            _sync_sidebar_context_to_trained_head(model_args, result)
            _persist_best_head_metrics_to_registry(ctx, model_row, model_args, result)
            summary_rows.append(_result_summary_row(model_row, result, cache_path))
            _log_training_update(
                f"Finished classifier heads for {model_label}: "
                f"{format_classifier_config(result.get('best_config'))} "
                f"(Valid MCC={result.get('best_valid_mcc', result.get('best_mcc'))})",
                "success",
            )

            # Keep sidebar/current inference in sync when training the current model.
            if train_target == "Current sidebar model":
                st.session_state["sidebar_classification_head_config"] = str(result.get("best_config"))
                st.session_state["optimized_k_value"] = str(result.get("best_config"))
                st.session_state["learned_classifier_label"] = format_classifier_config(result.get("best_config"))
                st.session_state["k_opt_best_mcc"] = result.get("best_mcc")
                st.session_state["k_opt_curve"] = result.get("knn", {}).get("mcc_per_k", [])
                st.session_state["k_opt_proto_results"] = result.get("prototypes", {})
                st.session_state["current_n_aug"] = int(getattr(model_args, "n_aug", 0) or 0)

        except Exception as e:
            if _is_class_count_mismatch_error(e):
                # Only recalculate and overwrite classifier heads, do not retrain backbone
                job_state = "recalculated_heads_class_mismatch"
                message = str(e)
                checkpoint_path = _extract_model_path_from_error(e)
                status.warning(
                    f"Class-count mismatch detected for {model_label} (model stack {stack_index}/{stack_total}). "
                    f"The embedding model is unchanged. Old classifier heads are invalid and will be replaced. "
                    f"Recalculating and overwriting classifier heads for the current task/classes.\n\n"
                    f"Details: {message}"
                )
                _log_training_update(
                    f"Class-count mismatch for {model_label}; recalculating heads. Details: {message}",
                    "warning",
                )
                try:
                    # Try head training again, forcing overwrite
                    result, cache_path = train_heads_for_args(
                        model_args,
                        k_values=k_values,
                        prototype_strategies=prototype_strategies,
                        prototype_components=proto_components,
                        baseline_names=selected_baselines,
                        include_knn=include_knn,
                        include_prototypes=include_prototypes,
                        include_baselines=include_baselines,
                        overwrite_current_n_aug=True,
                        progress_callback=_head_progress_callback,
                    )
                    _sync_sidebar_context_to_trained_head(model_args, result)
                    _persist_best_head_metrics_to_registry(ctx, model_row, model_args, result)
                    summary_rows.append(_result_summary_row(model_row, result, cache_path))
                    _log_training_update(
                        f"Finished recalculated classifier heads for {model_label}: "
                        f"{format_classifier_config(result.get('best_config'))} "
                        f"(Valid MCC={result.get('best_valid_mcc', result.get('best_mcc'))})",
                        "success",
                    )
                    if train_target == "Current sidebar model":
                        st.session_state["sidebar_classification_head_config"] = str(result.get("best_config"))
                        st.session_state["optimized_k_value"] = str(result.get("best_config"))
                        st.session_state["learned_classifier_label"] = format_classifier_config(result.get("best_config"))
                        st.session_state["k_opt_best_mcc"] = result.get("best_mcc")
                        st.session_state["k_opt_curve"] = result.get("knn", {}).get("mcc_per_k", [])
                        st.session_state["k_opt_proto_results"] = result.get("prototypes", {})
                        st.session_state["current_n_aug"] = int(getattr(model_args, "n_aug", 0) or 0)
                except Exception as recalc_exc:
                    status.error(
                        f"Classifier head recalculation failed for {model_label}: {recalc_exc}\n\n"
                        f"Original error: {message}"
                    )
                    _log_training_update(
                        f"Classifier head recalculation failed for {model_label}: {recalc_exc}",
                        "error",
                    )
                    summary_rows.append(
                        _training_status_row(
                            model_row,
                            model_args,
                            int(n_aug_label),
                            "error_head_recalc_failed",
                            f"Head recalculation failed: {recalc_exc}",
                            cache_path=checkpoint_path,
                        )
                    )
            else:
                job_state = "error"
                _log_training_update(f"Classifier-head training failed for {model_label}: {e}", "error")
                summary_rows.append(
                    {
                        "Status": "error",
                        "Model ID": model_row.get("Model ID") if isinstance(model_row, dict) else None,
                        "Model": (
                            model_row.get("Model Name")
                            or model_row.get("model_name")
                            or getattr(model_args, "model_name", None)
                            if isinstance(model_row, dict)
                            else getattr(model_args, "model_name", None)
                        ),
                        "N Aug": getattr(model_args, "n_aug", None),
                        "Best Config": None,
                        "Best Head": None,
                        "Best Valid MCC": None,
                        "N train": None,
                        "N valid": None,
                        "Cache Path": f"ERROR: {e}",
                    }
                )
                with st.expander(f"Traceback for {model_label}"):
                    st.code(traceback.format_exc())

        _finish_job(stack_key, job_state, idx)

    _clear_existing_heads_cache()
    _refresh_leaderboard_state_after_head_training(ctx)

    trained_head_rows = []
    trained_head_errors = []
    seen_models = set()
    target_n_aug_values = {int(v) for v in n_aug_values}
    for model_row, _model_args in jobs:
        model_key = (
            model_row.get("Model ID") if isinstance(model_row, dict) else None,
            model_row.get("Log Path") if isinstance(model_row, dict) else None,
        )
        if model_key in seen_models:
            continue
        seen_models.add(model_key)
        rows, err = _get_heads_for_model_args(_model_args, model_row)
        if err:
            trained_head_errors.append(
                {
                    "Model ID": model_row.get("Model ID") if isinstance(model_row, dict) else None,
                    "Model": model_row.get("Model Name") if isinstance(model_row, dict) else None,
                    "Architecture": _architecture_from_model_row(model_row, _model_args),
                    "Error": err,
                }
            )
            continue
        for row in rows:
            try:
                row_n_aug = int(row.get("N Aug"))
            except Exception:
                continue
            if row_n_aug in target_n_aug_values:
                trained_head_rows.append(row)

    st.session_state["learned_last_training_payload"] = {
        "summary_rows": summary_rows,
        "trained_head_rows": trained_head_rows,
        "trained_head_errors": trained_head_errors,
    }
    st.rerun()


# -------------------------------------------------
# Public page render
# -------------------------------------------------

def render(ctx):
    st.header("🧠 Learned Embedding Classification")

    active_task = st.session_state.get("production_task") or getattr(ctx.args, "task", None)
    try:
        from otitenet.app.pages.leaderboard import _repeated_holdout_summary_for_task

        aggregate_summary, _ = _repeated_holdout_summary_for_task(active_task)
        aggregate_evaluation = not aggregate_summary.empty
    except Exception:
        aggregate_evaluation = False

    st.caption(
        "Existing learned-embedding classifier heads from saved results: KNN, baselines, "
        "and prototype heads such as mean, kmeans, and gmm."
    )

    c1, c2, c3 = st.columns([1, 1, 1])

    with c1:
        top_n = st.number_input(
            "Show top N models",
            min_value=1,
            max_value=200,
            value=20,
            step=1,
            key="learned_existing_top_n",
        )

    with c2:
        show_all_models = st.checkbox(
            "Show ALL available models",
            value=aggregate_evaluation,
            key="learned_show_all_models",
            help=(
                "Load all fold artifacts for aggregate reporting. Individual fold models "
                "are retained for provenance and recomputation, not reported separately."
                if aggregate_evaluation
                else "Show all models with trained heads, ignoring the top N filter."
            ),
        )

    with c3:
        reload_clicked = st.button(
            "Reload existing classifier heads",
            key="learned_reload_existing_heads",
        )
    
    # Add clear classifier heads button (admin only)
    if ctx.is_admin:
        with st.expander("⚠️ Danger Zone", expanded=False):
            st.warning("Clearing classifier heads will delete all optimization cache files. This action cannot be undone.")
            clear_clicked = st.button(
                "🗑️ Clear ALL classifier heads",
                key="learned_clear_all_heads",
                type="primary"
            )
    # Always update the production model message after any rerun
    if "production_model" in st.session_state:
        prod = st.session_state["production_model"]
        if prod is not None:
            prod_head = (
                prod.get("Head")
                or prod.get("head_name")
                or prod.get("learned_classifier_label")
                or format_classifier_config(
                    prod.get("Head Config")
                    or prod.get("head_config")
                    or prod.get("classification_head_config")
                    or prod.get("best_classifier_config")
                )
            )
            if not prod_head or str(prod_head) in {"None", "nan", "—"}:
                prod_head = "head not stored yet"
            st.info(f"🎯 **Current Production Model:** {prod.get('Model Name')} (#{prod.get('model_number', '?')}) - {prod_head}")

    if aggregate_evaluation:
        st.caption(
            "Aggregate reporting always loads every available fold artifact. The original "
            "controls remain available for browsing, reload, diagnostics, and recomputation."
        )
    load_top_n = 99999 if aggregate_evaluation or show_all_models else int(top_n)
    split_cache_segment = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(st.session_state.get("sidebar_split_combo_key") or "all"))
    cache_key = f"learned_existing_heads_df_v9_{active_task}_{split_cache_segment}_top_{load_top_n}"
    error_key = f"learned_existing_errors_v9_{active_task}_{split_cache_segment}_top_{load_top_n}"

    if reload_clicked:
        _clear_existing_heads_cache()
        try:
            from otitenet.app.pages.leaderboard import apply_active_top_models_selection, load_best_models_table, _update_model_number_map
            leaderboard_df = load_best_models_table(ctx.cursor, task=active_task)
            leaderboard_df = apply_active_top_models_selection(leaderboard_df)
            _update_model_number_map(leaderboard_df)
        except Exception as e:
            st.warning(f"Could not refresh leaderboard table after reload: {e}")

        try:
            spinner_text = (
                "Reloading all available classifier heads..."
                if show_all_models
                else "Reloading existing classifier heads..."
            )
            with st.spinner(spinner_text):
                heads_df, errors_df = _load_existing_heads(
                    ctx, top_n=load_top_n, aggregate_all=aggregate_evaluation
                )
            st.session_state[cache_key] = heads_df
            st.session_state[error_key] = errors_df
            st.success("Reloaded classifier heads with latest saved metrics.")
        except Exception as e:
            st.error(f"Reload failed: {e}")
    
    # Handle clear classifier heads button (admin only)
    if ctx.is_admin and clear_clicked:
        import glob
        import shutil
        from otitenet.app.utils import get_optimization_cache_file_path, _optimization_cache_file_paths
        
        st.warning("Deleting all optimization cache files...")
        deleted_count = 0
        errors = []
        
        try:
            # Get all optimization cache paths for the current task
            cache_base = f"logs/best_models/{active_task}"
            if os.path.exists(cache_base):
                # Find all knn_optimization_cache.pkl files
                for cache_file in glob.glob(os.path.join(cache_base, "**", "knn_optimization_cache.pkl"), recursive=True):
                    try:
                        os.remove(cache_file)
                        deleted_count += 1
                    except Exception as e:
                        errors.append(f"Failed to delete {cache_file}: {e}")
                
                # Also look for legacy cache files in dist_* directories
                for legacy_file in glob.glob(os.path.join(cache_base, "**", "dist_*", "knn*", "knn_optimization_cache.pkl"), recursive=True):
                    try:
                        os.remove(legacy_file)
                        deleted_count += 1
                    except Exception as e:
                        errors.append(f"Failed to delete {legacy_file}: {e}")
            
            # Clear session state cache
            _clear_existing_heads_cache()
            
            if deleted_count > 0:
                st.success(f"✅ Deleted {deleted_count} optimization cache file(s).")
            else:
                st.info("No optimization cache files found to delete.")
            
            if errors:
                st.error(f"Errors occurred:\n" + "\n".join(errors))
            
            # Force rerun to refresh the UI
            st.rerun()
            
        except Exception as e:
            st.error(f"Failed to clear classifier heads: {e}")

    if cache_key not in st.session_state:
        spinner_text = (
            "Loading all available classifier heads..."
            if show_all_models
            else "Loading existing classifier heads..."
        )
        with st.spinner(spinner_text):
            heads_df, errors_df = _load_existing_heads(
                ctx, top_n=load_top_n, aggregate_all=aggregate_evaluation
            )
            st.session_state[cache_key] = heads_df
            st.session_state[error_key] = errors_df

    heads_df = st.session_state.get(cache_key, pd.DataFrame())
    errors_df = st.session_state.get(error_key, pd.DataFrame())
    heads_df = _merge_recent_training_heads(heads_df)

    if aggregate_evaluation:
        _render_cross_validated_metric_row(heads_df)
    else:
        _render_metric_row(heads_df)

    filtered_df = _render_filters(heads_df)

    if aggregate_evaluation:
        _render_cross_validated_charts(filtered_df)
    else:
        _render_charts(filtered_df)

    try:
        from otitenet.app.pages.leaderboard import render_validation_threshold_heatmap

        heatmap_models_df = _load_top_models(
            ctx, top_n=load_top_n, aggregate_all=aggregate_evaluation
        )
        if aggregate_evaluation:
            with st.expander("Fold-level threshold diagnostic (not a reported aggregate)"):
                render_validation_threshold_heatmap(
                    heatmap_models_df, page_key="learned_embedding"
                )
        else:
            render_validation_threshold_heatmap(heatmap_models_df, page_key="learned_embedding")
    except Exception as e:
        st.warning(f"Could not render validation threshold heatmap: {e}")

    st.divider()

    if aggregate_evaluation:
        _render_cross_validated_head_results(filtered_df)
    else:
        _render_head_tables(filtered_df)

    if errors_df is not None and len(errors_df) > 0:
        with st.expander("Models where classifier heads could not be loaded"):
            st.dataframe(errors_df, use_container_width=True)

    st.divider()

    _render_training_controls(ctx)
