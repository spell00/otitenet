
# /home/simon/otitenet/otitenet/app/pages/learned_embedding.py

from __future__ import annotations

import os
import json
import pickle
import re
import traceback
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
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
from threadpoolctl import threadpool_limits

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
    split_embedding_view_config,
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

LEARNED_HEAD_CACHE_VERSION = 4
EMBEDDING_VIEW_LABELS = {
    "raw": "Raw embedding",
    "l2": "L2-normalized embedding",
}

# One GPU/model encoding section at a time. After a worker has its embeddings,
# it releases this lock and computes all of its classifier heads on CPU while
# the next repeat/model is being encoded.
_HEAD_ENCODING_LOCK = threading.Lock()

# Optimization caches are read-modify-written pickle files. Serialize this
# small critical section so concurrent n_aug jobs cannot clobber each other.
_HEAD_CACHE_WRITE_LOCK = threading.Lock()


class _CNNFeatureAdapter(torch.nn.Module):
    """Expose a supervised CNN's penultimate features as its encoding output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        logits, features = self.model(inputs)
        return features, logits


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
    if "::" in text:
        text = text.split("::", 1)[1]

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

    provenance = " ".join(
        first_architecture_value(row.get(key))
        for key in (
            "Kind", "kind", "Variant", "variant", "_experiment", "exp ID",
            "exp_id", "run_tag", "Log Path", "Artifact Log Path", "Source Run Path",
        )
    ).replace("\\", "/").lower()
    if "cnn_mlp" in provenance or any(
        f"/{variant}" in provenance
        for variant in ("cnn_transfer", "cnn_scratch", "mlp")
    ):
        return "CNN/MLP"
    if "siamese" in provenance:
        return "Siamese"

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
            "_trial_index", "_experiment", "Repeat Valid MCC mean",
            "Repeat Valid MCC array", "Repeat Valid MCC sample SD",
            # Legacy names remain readable for caches written when R=5 was fixed.
            "Five-repeat Valid MCC mean", "Five-repeat Valid MCC array",
            "Five-repeat Valid MCC sample SD",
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
    if architecture in {"CNN", "CNN/MLP"}:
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

    embedding_view, config = split_embedding_view_config(config)
    if not config:
        return {}
    views = cache_result.get("embedding_views") or {}
    if isinstance(views, dict) and isinstance(views.get(embedding_view), dict):
        cache_result = views[embedding_view]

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

def _hydrate_args_from_source_run(model_args, model_row):
    """Recover cache-key fields omitted by compact leaderboard rows."""
    source_paths = [
        model_row.get(column)
        for column in (
            "Log Path", "Artifact Log Path", "Best Model Dir", "Source Run Path"
        )
        if isinstance(model_row, dict) and not _is_blank_value(model_row.get(column))
    ]
    for source_path in source_paths:
        path = Path(str(source_path))
        for ancestor in [path, *list(path.parents)[:3]]:
            config_path = ancestor / "run_config.json"
            try:
                if not config_path.is_file():
                    continue
                payload = json.loads(config_path.read_text())
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(payload, dict):
                continue
            for key in (
                "path", "task", "model_name", "new_size", "fgsm",
                "n_calibration", "classif_loss", "dloss", "dist_fct",
                "normalize", "train_datasets", "valid_dataset", "test_dataset",
                "n_positives", "n_negatives", "prototypes_to_use",
                "prototype_strategy", "prototype_components",
            ):
                if not _is_blank_value(payload.get(key)):
                    setattr(model_args, key, payload[key])
            if any(
                not _is_blank_value(payload.get(key))
                for key in ("train_datasets", "valid_dataset", "test_dataset")
            ):
                model_args.split_config_in_path = True
                model_args._split_config_in_path = True
            return model_args
    return model_args


def _get_heads_for_model_args(model_args, model_row):
    model_args = _hydrate_args_from_source_run(model_args, model_row)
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


def _progress_repeated_holdout_winners(df: pd.DataFrame, active_task: str | None) -> pd.DataFrame:
    """Resolve mean-best complete trials using their recorded repeat run dirs."""
    if df is None or df.empty or not active_task or "Valid MCC" not in df.columns:
        return pd.DataFrame()
    root = Path("logs") / "progresses" / str(active_task) / "csv"
    frames = []
    if root.is_dir():
        for path in root.glob("*_repeat_progress.csv"):
            try:
                frame = pd.read_csv(path)
            except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
                continue
            if not frame.empty:
                frames.append(frame)
    if not frames:
        return pd.DataFrame()
    progress = pd.concat(frames, ignore_index=True, sort=False)
    required = {"run_tag", "event", "trial_index", "repeat_index", "run_dir"}
    if not required.issubset(progress.columns):
        return pd.DataFrame()
    progress = progress.copy()
    progress["trial_index"] = pd.to_numeric(progress["trial_index"], errors="coerce")
    progress["repeat_index"] = pd.to_numeric(progress["repeat_index"], errors="coerce")

    def parse_scores(value):
        try:
            scores = json.loads(value) if isinstance(value, str) else value
            return [float(score) for score in scores] if len(scores) > 1 else None
        except (TypeError, ValueError, json.JSONDecodeError):
            return None

    candidates = []
    aggregate = progress[progress["event"].astype(str).eq("trial_aggregate")].copy()
    aggregate = aggregate.sort_index().drop_duplicates(["run_tag", "trial_index"], keep="last")
    for _, agg in aggregate.iterrows():
        scores = parse_scores(agg.get("completed_scores"))
        if scores is None or pd.isna(agg.get("trial_index")):
            continue
        tag = str(agg.get("run_tag", ""))
        support_match = re.search(r"_P(0p\d+)", tag, re.I)
        architecture = "CNN/MLP" if "CNN_MLP" in tag.upper() else "Siamese" if "SIAMESE" in tag.upper() else None
        if architecture is None or support_match is None:
            continue
        trial = int(agg["trial_index"])
        repeat_rows = progress[
            progress["event"].astype(str).eq("repeat_completed")
            & progress["run_tag"].astype(str).eq(tag)
            & progress["trial_index"].eq(trial)
        ].sort_index().drop_duplicates("repeat_index", keep="last")
        repeat_ids = list(range(1, len(scores) + 1))
        repeat_rows = repeat_rows[repeat_rows["repeat_index"].isin(repeat_ids)]
        if sorted(repeat_rows["repeat_index"].astype(int).tolist()) != repeat_ids:
            continue
        mean = pd.to_numeric(pd.Series([agg.get("completed_mean")]), errors="coerce").iloc[0]
        if pd.isna(mean):
            mean = float(np.mean(scores))
        candidates.append({
            "Architecture": architecture,
            "Support": support_match.group(1).lower(),
            "run_tag": tag,
            "trial": trial,
            "mean": float(mean),
            "scores": scores,
            "repeats": repeat_rows,
        })
    if not candidates:
        return pd.DataFrame()

    path_columns = [column for column in (
        "Source Run Path", "Log Path", "Artifact Log Path", "Best Model Dir"
    ) if column in df.columns]
    if not path_columns:
        return pd.DataFrame()

    def norm_path(value) -> str:
        if _is_blank_value(value):
            return ""
        return str(value).replace("\\", "/").rstrip("/")

    selected = []
    cells = sorted({(item["Architecture"], item["Support"]) for item in candidates})
    for architecture, support in cells:
        winner = max(
            (item for item in candidates if (item["Architecture"], item["Support"]) == (architecture, support)),
            key=lambda item: item["mean"],
        )
        mapped = []
        for _, repeat_row in winner["repeats"].sort_values("repeat_index").iterrows():
            run_dir = norm_path(repeat_row.get("run_dir"))
            if not run_dir:
                mapped = []
                break
            mask = pd.Series(False, index=df.index)
            for column in path_columns:
                values = df[column].map(norm_path)
                mask |= values.eq(run_dir) | values.str.startswith(run_dir + "/", na=False)
            matches = df[mask].copy()
            matches["_valid_mcc"] = pd.to_numeric(matches["Valid MCC"], errors="coerce")
            matches = matches.dropna(subset=["_valid_mcc"])
            if matches.empty:
                mapped = []
                break
            row = matches.loc[matches["_valid_mcc"].idxmax()].copy()
            row["Architecture"] = architecture
            row["Support"] = support
            row["Repeat"] = int(repeat_row["repeat_index"])
            row["_trial_index"] = winner["trial"]
            row["_experiment"] = winner["run_tag"]
            row["Repeat Valid MCC mean"] = winner["mean"]
            row["Repeat Valid MCC array"] = winner["scores"]
            row["Repeat Valid MCC sample SD"] = float(np.std(winner["scores"], ddof=1))
            mapped.append(row)
        if len(mapped) == len(winner["scores"]):
            selected.extend(mapped)
    if not selected:
        return pd.DataFrame()
    return pd.DataFrame(selected).drop(columns=["_valid_mcc"], errors="ignore").reset_index(drop=True)


def _expand_selected_models_to_complete_repeats(
    selected_df: pd.DataFrame, all_df: pd.DataFrame, active_task: str | None
) -> pd.DataFrame:
    """Expand selected checkpoint rows to every repeat in their completed trial."""
    if selected_df is None or selected_df.empty or all_df is None or all_df.empty or not active_task:
        return pd.DataFrame()
    root = Path("logs") / "progresses" / str(active_task) / "csv"
    frames = []
    for path in root.glob("*_repeat_progress.csv") if root.is_dir() else []:
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    progress = pd.concat(frames, ignore_index=True, sort=False)
    needed = {"run_tag", "event", "trial_index", "repeat_index", "run_dir"}
    if not needed.issubset(progress.columns):
        return pd.DataFrame()
    progress["trial_index"] = pd.to_numeric(progress["trial_index"], errors="coerce")
    progress["repeat_index"] = pd.to_numeric(progress["repeat_index"], errors="coerce")
    completed_trials = {}
    aggregate = progress[progress["event"].astype(str).eq("trial_aggregate")]
    for _, row in aggregate.sort_index().drop_duplicates(["run_tag", "trial_index"], keep="last").iterrows():
        try:
            scores = json.loads(row.get("completed_scores"))
        except (TypeError, json.JSONDecodeError):
            scores = []
        if isinstance(scores, list) and len(scores) > 1 and not pd.isna(row.get("trial_index")):
            completed_trials[(str(row["run_tag"]), int(row["trial_index"]))] = len(scores)
    repeats = progress[progress["event"].astype(str).eq("repeat_completed")].copy()
    repeats = repeats.dropna(subset=["trial_index", "repeat_index", "run_dir"])
    repeats = repeats.sort_index().drop_duplicates(
        ["run_tag", "trial_index", "repeat_index"], keep="last"
    )

    path_columns = [column for column in (
        "Source Run Path", "Log Path", "Artifact Log Path", "Best Model Dir"
    ) if column in all_df.columns]
    selected_path_columns = [column for column in path_columns if column in selected_df.columns]
    selected_id_column = next((c for c in ("Model ID", "id", "model_id") if c in selected_df.columns), None)
    all_id_column = next((c for c in ("Model ID", "id", "model_id") if c in all_df.columns), None)
    if not path_columns or (not selected_path_columns and not (selected_id_column and all_id_column)):
        return pd.DataFrame()

    def norm(value):
        return "" if _is_blank_value(value) else str(value).replace("\\", "/").rstrip("/")

    selected_paths = {
        norm(value)
        for column in selected_path_columns
        for value in selected_df[column].tolist()
        if norm(value)
    }
    # Sidebar selections sometimes retain only the registry/canonical path.
    # Recover the original artifact provenance through the stable model ID.
    if selected_id_column and all_id_column:
        selected_ids = {str(value) for value in selected_df[selected_id_column].dropna().tolist()}
        id_matches = all_df[all_df[all_id_column].astype(str).isin(selected_ids)]
        selected_paths.update(
            norm(value)
            for column in path_columns
            for value in id_matches[column].tolist()
            if norm(value)
        )
    trial_keys = set()
    for _, row in repeats.iterrows():
        run_dir = norm(row.get("run_dir"))
        if any(path == run_dir or path.startswith(run_dir + "/") for path in selected_paths):
            trial_keys.add((str(row["run_tag"]), int(row["trial_index"])))

    expanded = []
    for run_tag, trial in sorted(trial_keys):
        expected_repeats = completed_trials.get((run_tag, trial))
        if not expected_repeats:
            continue
        group = repeats[
            repeats["run_tag"].astype(str).eq(run_tag)
            & repeats["trial_index"].eq(trial)
            & repeats["repeat_index"].isin(range(1, expected_repeats + 1))
        ].sort_values("repeat_index")
        if sorted(group["repeat_index"].astype(int).tolist()) != list(range(1, expected_repeats + 1)):
            continue
        mapped = []
        for _, repeat_row in group.iterrows():
            run_dir = norm(repeat_row["run_dir"])
            mask = pd.Series(False, index=all_df.index)
            for column in path_columns:
                values = all_df[column].map(norm)
                mask |= values.eq(run_dir) | values.str.startswith(run_dir + "/", na=False)
            matches = all_df[mask].copy()
            matches["_valid_mcc"] = pd.to_numeric(matches.get("Valid MCC"), errors="coerce")
            matches = matches.dropna(subset=["_valid_mcc"])
            if matches.empty:
                mapped = []
                break
            item = matches.loc[matches["_valid_mcc"].idxmax()].copy()
            item["Repeat"] = int(repeat_row["repeat_index"])
            item["_trial_index"] = trial
            item["_experiment"] = run_tag
            mapped.append(item)
        if len(mapped) == expected_repeats:
            scores = [float(item["_valid_mcc"]) for item in mapped]
            for item in mapped:
                item["Repeat Valid MCC array"] = scores
                item["Repeat Valid MCC mean"] = float(np.mean(scores))
                item["Repeat Valid MCC sample SD"] = float(np.std(scores, ddof=1))
            expanded.extend(mapped)
    if not expanded:
        return pd.DataFrame()
    return pd.DataFrame(expanded).drop(columns=["_valid_mcc"], errors="ignore").reset_index(drop=True)


def _load_repeated_holdout_winners(ctx) -> pd.DataFrame:
    """Return every checkpoint from each mean-best shared Optuna trial.

    A repeated-holdout Optuna trial uses one hyperparameter configuration on
    all configured repeats and ranks it by mean validation MCC. Selecting the best model
    independently inside each repeat would mix configurations and leak split
    luck into the result, so reconstruct complete trials before ranking them.
    """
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

    progress_winners = _progress_repeated_holdout_winners(df, active_task)
    if not progress_winners.empty:
        return progress_winners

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
    df["_valid_mcc"] = pd.to_numeric(df["Valid MCC"], errors="coerce")
    df = df[df["_valid_mcc"].notna() & df["Log Path"].notna()].copy()
    if df.empty:
        return df

    def run_config(row) -> Dict[str, Any]:
        source_paths = [
            row.get(column)
            for column in (
                "Log Path", "Artifact Log Path", "Best Model Dir", "Source Run Path"
            )
            if not _is_blank_value(row.get(column))
        ]
        candidates = []
        for source_path in source_paths:
            path = Path(str(source_path))
            # Variant paths store run_config.json in their UUID parent; source
            # paths may already be the UUID directory.  Walk a few ancestors
            # to support canonical mirrors and original run artifacts alike.
            for ancestor in [path, *list(path.parents)[:3]]:
                candidates.append(ancestor / "run_config.json")
        for candidate in candidates:
            try:
                if candidate.is_file():
                    payload = json.loads(candidate.read_text())
                    return payload if isinstance(payload, dict) else {}
            except (OSError, ValueError, TypeError):
                continue
        return {}

    configs = df.apply(run_config, axis=1)

    def config_value(index, *keys):
        payload = configs.loc[index]
        for key in keys:
            value = payload.get(key)
            if not _is_blank_value(value):
                return value
        return None

    df["_trial_index"] = [
        _first_nonblank(
            row.get("trial_index"), row.get("Trial Index"), row.get("Trial"),
            config_value(index, "trial_index"),
        )
        for index, row in df.iterrows()
    ]
    df["_trial_index"] = pd.to_numeric(df["_trial_index"], errors="coerce")
    df["_experiment"] = [
        str(_first_nonblank(
            row.get("exp ID"), row.get("exp_id"),
            config_value(index, "exp_id"), "unknown",
        ))
        for index, row in df.iterrows()
    ]

    def phase(row) -> str:
        text = " ".join(
            str(row.get(column, ""))
            for column in ("kind", "Kind", "exp ID", "exp_id", "Log Path")
        ).lower()
        if "cnn_mlp" in text or "cnn/mlp" in text:
            variant = _first_nonblank(row.get("Variant"), row.get("variant"))
            if not variant:
                variant = next((v for v in ("cnn_transfer", "cnn_scratch", "mlp") if f"/{v}" in text), "unresolved")
            return f"CNN/MLP/{variant}"
        if "siamese" in text:
            return "Siamese"
        return _architecture_from_model_row(row.to_dict())

    df["Architecture"] = df.apply(phase, axis=1)
    df = df[df["_trial_index"].notna()].copy()
    if df.empty:
        return df
    df["_trial_index"] = df["_trial_index"].astype(int)

    # Keep architectures separate: never form a repeat array from per-repeat
    # maxima over transfer, scratch and MLP variants.
    repeat_keys = ["Architecture", "Support", "_experiment", "_trial_index", "Repeat"]
    repeat_indices = df.groupby(repeat_keys, sort=True)["_valid_mcc"].idxmax()
    repeat_winners = df.loc[repeat_indices].copy()

    candidates = []
    trial_keys = ["Architecture", "Support", "_experiment", "_trial_index"]
    expected_by_experiment = (
        repeat_winners.groupby(["Architecture", "Support", "_experiment"], sort=False)["Repeat"]
        .max()
        .astype(int)
        .to_dict()
    )
    for key, frame in repeat_winners.groupby(trial_keys, sort=True):
        repeats = sorted(set(frame["Repeat"].astype(int)))
        expected = expected_by_experiment.get(key[:3], 0)
        if expected <= 1 or len(frame) != expected or repeats != list(range(1, expected + 1)):
            continue
        candidates.append((key, float(frame["_valid_mcc"].mean()), frame))
    if not candidates:
        return pd.DataFrame(columns=df.columns)

    selected_frames = []
    cells = sorted({(key[0], key[1]) for key, _, _ in candidates})
    for architecture, support in cells:
        eligible = [
            item for item in candidates
            if item[0][0] == architecture and item[0][1] == support
        ]
        _, mean_score, winner_frame = max(eligible, key=lambda item: item[1])
        winner_frame = winner_frame.copy()
        scores = winner_frame.sort_values("Repeat")["_valid_mcc"].astype(float).tolist()
        winner_frame["Repeat Valid MCC mean"] = mean_score
        winner_frame["Repeat Valid MCC array"] = [scores] * len(winner_frame)
        winner_frame["Repeat Valid MCC sample SD"] = float(np.std(scores, ddof=1))
        selected_frames.append(winner_frame)

    return (
        pd.concat(selected_frames, ignore_index=True)
        .sort_values(["Architecture", "Support", "Repeat"])
        .drop(columns=["_valid_mcc"], errors="ignore")
        .reset_index(drop=True)
    )


def _load_existing_heads(
    ctx,
    top_n,
    aggregate_all: bool = False,
    models_df: pd.DataFrame | None = None,
):
    supplied_models = models_df is not None
    if models_df is None:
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
            if aggregate_all or supplied_models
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
    expected_fold_ids=None,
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
    # A selected model is a complete repeat array, not one checkpoint. New
    # caches carry the array explicitly; legacy caches used a fixed R=5 name.
    complete_keys = []
    for key, frame in winners.groupby(condition, sort=False):
        repeats = sorted(set(frame["_cv_repeat"].astype(int)))
        fold_ids = list(zip(frame["_cv_repeat"].astype(int), frame["_cv_fold"].astype(int)))
        arrays = []
        for column in ("Repeat Valid MCC array", "Five-repeat Valid MCC array"):
            if column in frame.columns:
                arrays.extend(value for value in frame[column] if isinstance(value, (list, tuple)))
        declared = expected_fold_ids
        if declared is None and "Expected Fold IDs" in frame:
            declarations = [value for value in frame["Expected Fold IDs"] if isinstance(value, (list, tuple))]
            if declarations:
                layouts = {tuple(sorted(tuple(map(int, pair)) for pair in value)) for value in declarations}
                if len(layouts) != 1:
                    continue
                declared = next(iter(layouts))
        if declared is None:
            lengths = {len(value) for value in arrays}
            if len(lengths) > 1:
                continue
            expected = next(iter(lengths)) if lengths else 5
            declared = [(repeat, 1) for repeat in range(1, expected + 1)]
        expected_ids = {tuple(map(int, pair)) for pair in declared}
        if expected_ids and len(frame) == len(expected_ids) and set(fold_ids) == expected_ids:
            complete_keys.append(key)
    if not complete_keys:
        return pd.DataFrame()
    winners = winners[winners[condition].apply(tuple, axis=1).isin(complete_keys)].copy()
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
        "Valid MCC", "Test MCC", "Valid AUC", "Test AUC",
        "Valid Sensitivity", "Test Sensitivity",
        "Valid Specificity", "Test Specificity",
        "Valid Accuracy", "Test Accuracy",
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
            # Model/repeat jobs are already parallel. Letting every forest use
            # every core creates severe nested oversubscription.
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=random_state),
        "decision_tree": DecisionTreeClassifier(random_state=random_state),
        "lda": LinearDiscriminantAnalysis(),
        "qda": QuadraticDiscriminantAnalysis(),
    }


def _embedding_view(X, view: str):
    """Return a numerically safe raw or row-wise unit-norm embedding matrix."""
    arr = np.asarray(X)
    view = str(view or "raw").strip().lower()
    if view == "raw":
        return arr
    if view == "l2":
        arr = np.asarray(arr, dtype=np.float32)
        norms = np.linalg.norm(arr, ord=2, axis=1, keepdims=True)
        return arr / np.maximum(norms, np.finfo(np.float32).eps)
    raise ValueError(f"Unknown embedding view: {view}")


def _view_config(view: str, config):
    return f"{str(view).lower()}::{config}"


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
    source_log_path = str(getattr(_args, "log_path", "") or "").replace("\\", "/")
    is_cnn_head = "cnn_mlp_compare" in source_log_path.split("/")
    if is_cnn_head:
        # TrainAE expects the embedding in output position zero.  Supervised
        # CNNs return (class_logits, penultimate_features), so adapt the order;
        # otherwise the derived CNN/head would be fitted on class logits.
        model = _CNNFeatureAdapter(model)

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
    encoding_lock=None,
    embedding_views=("raw",),
):
    """Compute all heads for one model/repeat.

    Parallelism belongs *outside* this function: one worker owns one complete
    model/repeat job.  Only the embedding stage is serialized with
    ``encoding_lock`` so that several workers do not load/run CUDA models at
    the same time. Once embeddings are ready, the worker computes KNN,
    prototypes and baselines sequentially while the next worker encodes.
    """
    # Report the GPU/embedding stage without touching Streamlit from this worker.
    if progress_callback:
        progress_callback({
            "phase": "encoding",
            "head": "Encoding embeddings",
            "head_index": 0,
            "total_heads": 0,
            "heads_left": 0,
            "n_aug": int(getattr(_args, "n_aug", 0) or 0),
        })

    if encoding_lock is None:
        encoded = _encode_splits_for_args(_args)
    else:
        with encoding_lock:
            encoded = _encode_splits_for_args(_args)
    encoded_artifact_paths = _save_encoded_splits_for_inference(_args, encoded)

    X_train_raw = encoded["train"]["X"]
    y_train = encoded["train"]["y"]
    X_valid_raw = encoded["valid"]["X"]
    y_valid = encoded["valid"]["y"]
    X_test_raw = encoded.get("test", {}).get("X")
    y_test = encoded.get("test", {}).get("y")
    class_names = encoded.get("_class_names")

    result = {
        "knn": {},
        "prototypes": {},
        "baselines": {},
        "embedding_views": {},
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

    selected_views = []
    for view in embedding_views or ("raw",):
        view = str(view).strip().lower()
        if view in EMBEDDING_VIEW_LABELS and view not in selected_views:
            selected_views.append(view)
    if not selected_views:
        selected_views = ["raw"]

    heads_per_view = 0
    if include_knn:
        heads_per_view += len(k_values)
    if include_prototypes:
        heads_per_view += len(prototype_strategies) * len(prototype_components)
    if include_baselines:
        heads_per_view += len(baseline_names or _baseline_models())
    total_heads = heads_per_view * len(selected_views)
    head_index = 0
    active_view = "raw"

    def on_head_start(head_label: str):
        nonlocal head_index
        head_index += 1
        if progress_callback:
            progress_callback(
                {
                    "phase": "heads",
                    "head": f"{EMBEDDING_VIEW_LABELS.get(active_view, active_view)} · {head_label}",
                    "head_index": head_index,
                    "total_heads": max(total_heads, 1),
                    "heads_left": max(total_heads - head_index, 0),
                    "n_aug": int(getattr(_args, "n_aug", 0) or 0),
                }
            )

    winning_view = None
    winning_config = None
    winning_mcc = -1.0
    for active_view in selected_views:
        X_train = _embedding_view(X_train_raw, active_view)
        X_valid = _embedding_view(X_valid_raw, active_view)
        X_test = _embedding_view(X_test_raw, active_view) if X_test_raw is not None else None
        view_result = {"knn": {}, "prototypes": {}, "baselines": {}}

        if include_knn:
            view_result["knn"] = _compute_knn_heads(
                X_train, y_train, X_valid, y_valid, k_values,
                X_test=X_test, y_test=y_test, on_head_start=on_head_start,
                class_names=class_names,
            )
        if include_prototypes:
            view_result["prototypes"] = _compute_prototype_heads(
                X_train, y_train, X_valid, y_valid,
                strategies=prototype_strategies, components=prototype_components,
                X_test=X_test, y_test=y_test, on_head_start=on_head_start,
                class_names=class_names,
            )
        if include_baselines:
            view_result["baselines"] = _compute_baseline_heads(
                X_train, y_train, X_valid, y_valid,
                X_test=X_test, y_test=y_test, on_head_start=on_head_start,
                class_names=class_names, baseline_names=baseline_names,
            )

        view_best_config, view_best_mcc = _choose_best_config(view_result)
        view_result["best_config"] = view_best_config
        view_result["best_mcc"] = float(view_best_mcc) if view_best_config is not None else -1.0
        view_result["best_head_metrics"] = _metrics_for_config(view_result, view_best_config)
        result["embedding_views"][active_view] = view_result
        if view_best_config is not None and float(view_best_mcc) > winning_mcc:
            winning_view = active_view
            winning_config = view_best_config
            winning_mcc = float(view_best_mcc)

    winner = result["embedding_views"].get(winning_view, {})
    result["knn"] = winner.get("knn", {})
    result["prototypes"] = winner.get("prototypes", {})
    result["baselines"] = winner.get("baselines", {})
    result["embedding_view"] = winning_view
    best_config = _view_config(winning_view, winning_config) if winning_config is not None else None
    result["best_k"] = best_config
    result["best_config"] = best_config
    result["best_mcc"] = winning_mcc if best_config is not None else -1.0
    result["best_valid_mcc"] = result["best_mcc"]
    result["best_head_metrics"] = winner.get("best_head_metrics", {})

    n_aug = int(getattr(_args, "n_aug", 0) or 0)
    cache_path = get_optimization_cache_file_path(_args)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    with _HEAD_CACHE_WRITE_LOCK:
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
        "Repeat": model_row.get("Repeat") if isinstance(model_row, dict) else None,
        "Support": model_row.get("Support") if isinstance(model_row, dict) else None,
        "Trial": model_row.get("_trial_index") if isinstance(model_row, dict) else None,
        "Repeat Group": model_row.get("_experiment") if isinstance(model_row, dict) else None,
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
    """Load an n_aug result only from this checkpoint's primary cache.

    Parameter-derived legacy caches can alias several trials or CNN/MLP
    variants, so they must never make a distinct checkpoint look finished.
    """
    cache_path = get_optimization_cache_file_path(_args)
    try:
        with open(cache_path, "rb") as handle:
            cache = pickle.load(handle)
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


def _cache_has_n_aug_entry(
    _args,
    n_aug: int,
    *,
    k_values,
    prototype_strategies,
    prototype_components,
    baseline_names,
    include_knn: bool,
    include_prototypes: bool,
    include_baselines: bool,
    embedding_views=("raw",),
) -> Tuple[bool, str]:
    """Return True only when every currently requested head was attempted."""
    entry, cache_path = _load_n_aug_cache_entry(_args, n_aug)
    if not isinstance(entry, dict) or not entry:
        return False, cache_path

    try:
        if int(entry.get("head_cache_version", 0)) < LEARNED_HEAD_CACHE_VERSION:
            return False, cache_path
    except Exception:
        return False, cache_path

    stored_views = entry.get("embedding_views", {}) or {}
    for view in embedding_views or ("raw",):
        view_entry = stored_views.get(str(view))
        if not isinstance(view_entry, dict):
            return False, cache_path
        if include_knn:
            available_k = {
                int(item.get("k"))
                for item in (view_entry.get("knn", {}).get("mcc_per_k", []) or [])
                if isinstance(item, dict) and item.get("k") is not None
            }
            if not {int(value) for value in k_values}.issubset(available_k):
                return False, cache_path

        if include_prototypes:
            stored_prototypes = view_entry.get("prototypes", {}) or {}
            requested_components = {int(value) for value in prototype_components}
            for strategy in prototype_strategies:
                strategy_result = stored_prototypes.get(str(strategy), {}) or {}
                available_components = {
                    int(item.get("n_components"))
                    for item in (strategy_result.get("per_components", []) or [])
                    if isinstance(item, dict) and item.get("n_components") is not None
                }
                if not requested_components.issubset(available_components):
                    return False, cache_path

        if include_baselines:
            available_baselines = set((view_entry.get("baselines", {}) or {}).keys())
            if not {str(name) for name in baseline_names}.issubset(available_baselines):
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
        "Repeat": model_row.get("Repeat") if isinstance(model_row, dict) else None,
        "Support": model_row.get("Support") if isinstance(model_row, dict) else None,
        "Trial": model_row.get("_trial_index") if isinstance(model_row, dict) else None,
        "Repeat Group": model_row.get("_experiment") if isinstance(model_row, dict) else None,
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
            "_experiment",
            "_trial_index",
            "Support",
            "Repeat",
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
        st.markdown("**Per-repeat classifier-head results**")
        st.dataframe(_arrow_safe_dataframe(trained_heads_df[trained_cols]), use_container_width=True)

        # One aggregate row per trained head configuration. Keep the raw repeat
        # values visible so the mean cannot hide an unstable split.
        group_candidates = [
            "_experiment", "_trial_index", "Architecture", "Support",
            "N Aug", "Classifier", "Head", "Config",
        ]
        group_cols = [column for column in group_candidates if column in trained_heads_df.columns]
        metric_cols = [
            column for column in ("Train MCC", "Valid MCC", "Test MCC")
            if column in trained_heads_df.columns
        ]
        if "Repeat" in trained_heads_df.columns and group_cols and metric_cols:
            aggregate_rows = []
            excluded_partial = 0
            for keys, frame in trained_heads_df.groupby(group_cols, dropna=False, sort=True):
                keys = keys if isinstance(keys, tuple) else (keys,)
                row = dict(zip(group_cols, keys))
                repeats = pd.to_numeric(frame["Repeat"], errors="coerce").dropna().astype(int)
                repeat_ids = sorted(repeats.unique().tolist())
                arrays = []
                for column in ("Repeat Valid MCC array", "Five-repeat Valid MCC array"):
                    if column in frame.columns:
                        arrays.extend(
                            value for value in frame[column]
                            if isinstance(value, (list, tuple, np.ndarray))
                        )
                expected = len(arrays[0]) if arrays else 5
                expected_ids = list(range(1, expected + 1))
                if repeat_ids != expected_ids:
                    excluded_partial += 1
                    continue
                row["Repeat coverage"] = f"{expected}/{expected}"
                row["Repeat IDs"] = repeat_ids
                for metric in metric_cols:
                    values = pd.to_numeric(frame[metric], errors="coerce").dropna().astype(float).tolist()
                    row[f"{metric} mean"] = float(np.mean(values)) if values else np.nan
                    row[f"{metric} sample SD"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
                    row[f"{metric} array"] = values
                aggregate_rows.append(row)
            if aggregate_rows:
                st.markdown("**Classifier-head results aggregated across repeats**")
                st.dataframe(
                    _arrow_safe_dataframe(pd.DataFrame(aggregate_rows)),
                    use_container_width=True,
                    hide_index=True,
                )
            if excluded_partial:
                st.caption(
                    f"Excluded {excluded_partial} incomplete head configuration(s); "
                    "aggregate results show complete repeat arrays only."
                )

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
        "For a supervised CNN source, the derived model is CNN/head. "
        "Settings are batched: changing them does not rerun the page until you submit the form."
    )

    best_repeat_target = "Best averaged repeated-holdout model arrays (all repeats)"
    current_repeat_target = "Current sidebar model array (all repeats)"
    bulk_repeat_target = "Top N model arrays in bulk (all repeats)"
    target_migrations = {
        "Best averaged repeated-holdout models (all 5 repeats)": best_repeat_target,
        "Current sidebar model": current_repeat_target,
        "Top N models in bulk": bulk_repeat_target,
    }
    prior_target = st.session_state.get("learned_train_target_v2")
    if prior_target in target_migrations:
        st.session_state["learned_train_target_v2"] = target_migrations[prior_target]

    with st.form("learned_embedding_training_settings_form", clear_on_submit=False):
        with st.expander("Training settings", expanded=True):
            c1, c2, c3 = st.columns(3)

            with c1:
                train_target = st.radio(
                    "What to train",
                    [
                        best_repeat_target,
                        current_repeat_target,
                        bulk_repeat_target,
                    ],
                    index=0,
                    key="learned_train_target_v2",
                )
                st.caption(
                    "Every selected model is trained as its complete repeat array: "
                    "5 completed scores means R1–R5; 10 means R1–R10."
                )
                bulk_all_models = st.checkbox(
                    "Bulk: all available models",
                    value=True,
                    key="learned_train_all_models",
                    disabled=(train_target != bulk_repeat_target),
                )

                bulk_top_n = st.number_input(
                    "Bulk: top N models",
                    min_value=1,
                    max_value=200,
                    value=20,
                    step=1,
                    key="learned_train_bulk_top_n",
                    disabled=(train_target != bulk_repeat_target) or bulk_all_models,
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
            embedding_views = st.multiselect(
                "Embedding geometry",
                list(EMBEDDING_VIEW_LABELS),
                default=list(EMBEDDING_VIEW_LABELS),
                format_func=lambda view: EMBEDDING_VIEW_LABELS[view],
                key="learned_train_embedding_views",
                help=(
                    "Raw preserves embedding magnitude. L2 compares direction on the unit sphere, "
                    "which matches ArcFace and cosine-loss geometry. Both views reuse the same CUDA encoding."
                ),
            )

        parallel_jobs = st.number_input(
            "Parallel model/repeat jobs",
            min_value=1,
            max_value=32,
            value=10,
            step=1,
            key="learned_train_parallel_jobs",
            help=(
                "Parallelizes complete model/repeat jobs (R1, R2, ...), not individual heads. "
                "Embedding/CUDA is serialized; after encoding, each worker computes all heads for its job."
            ),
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
    embedding_views = embedding_views or ["raw"]
    n_aug_values = _parse_int_list(n_aug_text, default=[int(getattr(ctx.args, "n_aug", 0) or 0)])
    if not include_knn and not include_prototypes and not selected_baselines:
        st.error("Select at least one head family or one baseline classifier to train.")
        return

    summary_rows = []

    def expand_to_repeats(selected_models: pd.DataFrame, label: str) -> pd.DataFrame:
        all_models = _load_top_models(ctx, 99999, aggregate_all=True)
        expanded = _expand_selected_models_to_complete_repeats(
            selected_models, all_models,
            st.session_state.get("production_task") or getattr(ctx.args, "task", None),
        )
        if expanded.empty:
            st.error(
                f"{label} could not be resolved to a complete repeated-holdout trial. "
                "No partial/single-repeat training was started."
            )
        else:
            st.caption(
                f"{label}: expanded {len(selected_models)} selected row(s) to "
                f"{len(expanded)} repeat checkpoint(s)."
            )
        return expanded

    if train_target == current_repeat_target:
        current_row = _current_sidebar_model_row(ctx, int(n_aug_values[0]))
        repeat_models = expand_to_repeats(pd.DataFrame([current_row]), "Current sidebar model")
        jobs = []
        for _, repeated_row in repeat_models.iterrows():
            for n_aug in n_aug_values:
                row_with_aug = repeated_row.to_dict()
                row_with_aug["N_Aug"] = int(n_aug)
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
    elif train_target == best_repeat_target:
        top_models = _load_repeated_holdout_winners(ctx)
        st.caption(
            f"Selected {len(top_models)} repeat checkpoint(s). Complete shared Optuna trials "
            "are ranked by mean validation MCC across their full repeat arrays; every checkpoint from each "
            "winning architecture × support trial are trained as one stack."
        )
        if not top_models.empty:
            preview_rows = []
            for keys, frame in top_models.groupby(
                ["Architecture", "Support", "_experiment", "_trial_index"], sort=True
            ):
                ordered = frame.sort_values("Repeat")
                stored_scores = _first_nonblank(
                    ordered.iloc[0].get("Repeat Valid MCC array"),
                    ordered.iloc[0].get("Five-repeat Valid MCC array"),
                )
                scores = list(stored_scores) if isinstance(stored_scores, (list, tuple)) else (
                    pd.to_numeric(ordered["Valid MCC"], errors="coerce").dropna().astype(float).tolist()
                )
                stored_mean = pd.to_numeric(
                    pd.Series([_first_nonblank(
                        ordered.iloc[0].get("Repeat Valid MCC mean"),
                        ordered.iloc[0].get("Five-repeat Valid MCC mean"),
                    )]), errors="coerce"
                ).iloc[0]
                preview_rows.append({
                    "Architecture": keys[0],
                    "Support": keys[1],
                    "Trial": int(keys[3]),
                    "Repeat coverage": f"{len(ordered)}/{len(scores)}",
                    "Validation MCC mean": float(stored_mean) if not pd.isna(stored_mean) else (float(np.mean(scores)) if scores else np.nan),
                    "Validation MCC sample SD": float(np.std(scores, ddof=1)) if len(scores) > 1 else np.nan,
                    "Validation MCC array": scores,
                    "Repeat IDs": ordered["Repeat"].astype(int).tolist(),
                })
            st.markdown("**Averaged winners carried forward from Best Models**")
            st.dataframe(
                _arrow_safe_dataframe(pd.DataFrame(preview_rows)),
                use_container_width=True,
                hide_index=True,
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
        selected_count = len(top_models)
        top_models = expand_to_repeats(top_models, "Bulk selection")
        st.caption(
            f"Bulk head training selected {selected_count} ranked row(s), resolving to "
            f"{len(top_models)} complete repeat checkpoint row(s)."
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

    # -------------------------------------------------------------
    # Progress UI
    # -------------------------------------------------------------
    # A "learning" here means one classifier-head evaluation for one repeat.
    # Example: 10 heads x 5 repeats = 50 learning units for that model/trial.
    total_heads_per_job = 0
    if include_knn:
        total_heads_per_job += len(k_values)
    if include_prototypes:
        total_heads_per_job += len(prototype_strategies) * len(proto_components)
    if include_baselines:
        total_heads_per_job += len(selected_baselines or _baseline_models())
    total_heads_per_job *= len(embedding_views)
    total_heads_per_job = max(int(total_heads_per_job), 1)

    def _progress_group_key(model_row, model_args):
        """Group repeat checkpoints belonging to the same model/trial."""
        if isinstance(model_row, dict):
            experiment = _first_nonblank(model_row.get("_experiment"), model_row.get("exp ID"), model_row.get("exp_id"))
            trial = _first_nonblank(model_row.get("_trial_index"), model_row.get("trial_index"), model_row.get("Trial"))
            architecture = _first_nonblank(model_row.get("Architecture"), _architecture_from_model_row(model_row, model_args))
            support = _first_nonblank(model_row.get("Support"), support_label_from_model_row(model_row))
            n_aug = int(getattr(model_args, "n_aug", model_row.get("N_Aug", 0)) or 0)
            if not _is_blank_value(experiment) and not _is_blank_value(trial):
                return (str(experiment), str(trial), str(architecture), str(support), n_aug)
            model_name = _first_nonblank(model_row.get("Model Name"), model_row.get("model_name"), getattr(model_args, "model_name", None))
            return (str(model_name), str(architecture), str(support), n_aug)
        return (str(getattr(model_args, "model_name", "model")), int(getattr(model_args, "n_aug", 0) or 0))

    def _progress_group_label(model_row, model_args):
        if isinstance(model_row, dict):
            architecture = _first_nonblank(model_row.get("Architecture"), _architecture_from_model_row(model_row, model_args))
            support = _first_nonblank(model_row.get("Support"), support_label_from_model_row(model_row))
            trial = _first_nonblank(model_row.get("_trial_index"), model_row.get("trial_index"), model_row.get("Trial"))
            model_number = _first_nonblank(model_row.get("#"), model_row.get("model_number"))
            bits = []
            if not _is_blank_value(model_number):
                bits.append(f"Model #{model_number}")
            if not _is_blank_value(architecture):
                bits.append(str(architecture))
            if not _is_blank_value(support):
                bits.append(f"support={support}")
            if not _is_blank_value(trial):
                bits.append(f"trial={trial}")
            if bits:
                return " | ".join(bits)
        return str(getattr(model_args, "model_name", "model"))

    def _repeat_label(model_row):
        if isinstance(model_row, dict):
            repeat = _first_nonblank(model_row.get("Repeat"), model_row.get("repeat"))
            if not _is_blank_value(repeat):
                try:
                    return f"R{int(float(repeat))}"
                except Exception:
                    return f"R{repeat}"
        return "repeat"

    # Build group totals before preflight so the denominator is stable and visible.
    group_meta = {}
    for idx, (model_row, model_args) in enumerate(jobs):
        gkey = _progress_group_key(model_row, model_args)
        item = group_meta.setdefault(gkey, {
            "label": _progress_group_label(model_row, model_args),
            "job_indices": [],
            "total_units": 0,
        })
        item["job_indices"].append(idx)
        item["total_units"] += total_heads_per_job

    total_learning_units = sum(item["total_units"] for item in group_meta.values())
    overall_progress = st.progress(
        0.0,
        text=f"Overall head learning progress: 0/{max(total_learning_units, 1)}",
    )
    status = st.empty()
    st.markdown("#### Progress by model / trial")
    progress_container = st.container()
    group_bars = {}
    group_status_slots = {}
    with progress_container:
        for gkey, meta in group_meta.items():
            st.caption(meta["label"])
            group_bars[gkey] = st.progress(
                0.0,
                text=f"0/{meta['total_units']} head evaluations",
            )
            group_status_slots[gkey] = st.empty()

    def _log_training_update(message: str, level: str = "info"):
        return None

    # -------------------------------------------------------------
    # Parallelize at the MODEL/REPEAT job level.
    # Each worker: encode once -> compute ALL heads sequentially.
    # Encoding is serialized through _HEAD_ENCODING_LOCK, but CPU head
    # computation overlaps across up to N model/repeat jobs.
    # -------------------------------------------------------------
    max_parallel_jobs = max(1, int(parallel_jobs))
    runnable_jobs = []
    completed_jobs = 0
    job_completed_units = {idx: 0 for idx in range(len(jobs))}
    job_current_text = {idx: "Queued" for idx in range(len(jobs))}

    def _refresh_progress_ui():
        overall_done = int(sum(job_completed_units.values()))
        overall_total = max(total_learning_units, 1)
        overall_progress.progress(
            min(overall_done / overall_total, 1.0),
            text=f"Overall head learning progress: {overall_done}/{total_learning_units}",
        )
        for gkey, meta in group_meta.items():
            indices = meta["job_indices"]
            done = int(sum(job_completed_units.get(i, 0) for i in indices))
            total = max(int(meta["total_units"]), 1)
            active = [job_current_text.get(i, "Queued") for i in indices if job_current_text.get(i) not in {"Done", "Skipped", "Error"}]
            group_bars[gkey].progress(
                min(done / total, 1.0),
                text=f"{done}/{meta['total_units']} head evaluations",
            )
            if active:
                # Keep the model row compact even when it has many repeats.
                group_status_slots[gkey].caption(" | ".join(active[:4]) + (f" | +{len(active)-4} more" if len(active) > 4 else ""))
            elif done >= meta["total_units"]:
                group_status_slots[gkey].caption("Complete")

    for idx, (model_row, model_args) in enumerate(jobs):
        n_aug_label = getattr(
            model_args,
            "n_aug",
            model_row.get("N_Aug") if isinstance(model_row, dict) else "?",
        )
        model_label = _model_training_label(model_row, model_args, n_aug_label)
        stack_key = _stack_key(model_row, model_args)
        stack_index = stack_done.get(stack_key, 0) + 1
        stack_total = max(stack_totals.get(stack_key, 1), 1)
        repeat_label = _repeat_label(model_row)
        gkey = _progress_group_key(model_row, model_args)

        # Preflight remains on the Streamlit/main thread.
        mismatch, mismatch_message, checkpoint_path = _checkpoint_task_mismatch(model_args)
        if mismatch:
            message = (
                f"Skipping classifier-head training for {model_label} "
                f"({idx + 1}/{len(jobs)}, model stack {stack_index}/{stack_total}): "
                f"{mismatch_message}"
            )
            status.warning(message)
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
            stack_done[stack_key] = min(stack_done.get(stack_key, 0) + 1, stack_totals.get(stack_key, 1))
            stack_status[stack_key] = "skipped_class_mismatch"
            completed_jobs += 1
            job_completed_units[idx] = total_heads_per_job
            job_current_text[idx] = "Skipped"
            _refresh_progress_ui()
            continue

        if skip_existing and not force_retrain:
            has_cache_entry, cache_path = _cache_has_n_aug_entry(
                model_args,
                int(n_aug_label),
                k_values=k_values,
                prototype_strategies=prototype_strategies,
                prototype_components=proto_components,
                baseline_names=selected_baselines,
                include_knn=include_knn,
                include_prototypes=include_prototypes,
                include_baselines=include_baselines,
                embedding_views=embedding_views,
            )
            if has_cache_entry:
                cache_entry, _ = _load_n_aug_cache_entry(model_args, int(n_aug_label))
                _sync_sidebar_context_to_trained_head(model_args, cache_entry)
                _persist_best_head_metrics_to_registry(ctx, model_row, model_args, cache_entry)
                summary_rows.append(
                    _cache_summary_row(model_row, model_args, int(n_aug_label), "skipped_existing")
                )
                stack_done[stack_key] = min(stack_done.get(stack_key, 0) + 1, stack_totals.get(stack_key, 1))
                stack_status[stack_key] = "skipped_existing"
                completed_jobs += 1
                job_completed_units[idx] = total_heads_per_job
                job_current_text[idx] = "Skipped"
                _refresh_progress_ui()
                continue

        if force_retrain:
            _delete_n_aug_cache_entry(model_args, int(n_aug_label))
            _delete_db_heads_for_n_aug(ctx, model_row, model_args, int(n_aug_label))

        runnable_jobs.append(
            {
                "idx": idx,
                "model_row": model_row,
                "model_args": model_args,
                "n_aug_label": int(n_aug_label),
                "model_label": model_label,
                "repeat_label": repeat_label,
                "group_key": gkey,
                "stack_key": stack_key,
            }
        )
        job_current_text[idx] = f"{repeat_label}: queued"

    _refresh_progress_ui()
    status.info(
        f"Running {len(runnable_jobs)} model/repeat job(s) with up to "
        f"{min(max_parallel_jobs, max(len(runnable_jobs), 1))} parallel workers. "
        f"Each job has {total_heads_per_job} head evaluations; GPU embedding is serialized."
    )

    progress_events = queue.Queue()

    def _run_complete_model_job(job):
        """Worker body: one complete model/repeat, including every selected head."""
        def _worker_progress(info):
            progress_events.put((job["idx"], dict(info or {})))

        # One native BLAS/OpenMP thread per outer job prevents 10 workers from
        # each spawning 16 more threads while preserving full machine usage.
        with threadpool_limits(limits=1):
            result, cache_path = train_heads_for_args(
                job["model_args"],
                k_values=k_values,
                prototype_strategies=prototype_strategies,
                prototype_components=proto_components,
                baseline_names=selected_baselines,
                include_knn=include_knn,
                include_prototypes=include_prototypes,
                include_baselines=include_baselines,
                overwrite_current_n_aug=overwrite,
                progress_callback=_worker_progress,
                encoding_lock=_HEAD_ENCODING_LOCK,
                embedding_views=embedding_views,
            )
        return result, cache_path

    def _drain_progress_events():
        changed = False
        while True:
            try:
                job_idx, info = progress_events.get_nowait()
            except queue.Empty:
                break
            changed = True
            job = next((j for j in runnable_jobs if j["idx"] == job_idx), None)
            if job is None:
                continue
            phase = str(info.get("phase", "heads"))
            if phase == "encoding":
                job_current_text[job_idx] = f"{job['repeat_label']}: encoding embeddings"
                # Encoding is not counted as a head-learning unit.
                job_completed_units[job_idx] = max(job_completed_units.get(job_idx, 0), 0)
            else:
                head_index = max(int(info.get("head_index", 0) or 0), 0)
                total_heads = max(int(info.get("total_heads", total_heads_per_job) or total_heads_per_job), 1)
                # The callback fires when a head starts. Therefore head_index-1
                # heads are definitely complete; the current head is shown in text.
                completed = min(max(head_index - 1, 0), total_heads_per_job)
                job_completed_units[job_idx] = max(job_completed_units.get(job_idx, 0), completed)
                head_name = str(info.get("head", "head"))
                job_current_text[job_idx] = (
                    f"{job['repeat_label']}: {head_name} "
                    f"({head_index}/{total_heads})"
                )
        if changed:
            _refresh_progress_ui()

    if runnable_jobs:
        worker_count = min(max_parallel_jobs, len(runnable_jobs))
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="learned-head-job",
        ) as executor:
            future_to_job = {
                executor.submit(_run_complete_model_job, job): job
                for job in runnable_jobs
            }
            pending = set(future_to_job)

            # Poll so Streamlit can receive progress from workers while jobs run,
            # rather than only updating when a whole repeat finishes.
            while pending:
                done, pending = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                _drain_progress_events()

                for future in done:
                    job = future_to_job[future]
                    model_row = job["model_row"]
                    model_args = job["model_args"]
                    model_label = job["model_label"]
                    stack_key = job["stack_key"]
                    job_idx = job["idx"]
                    job_state = "trained"

                    try:
                        result, cache_path = future.result()
                        _sync_sidebar_context_to_trained_head(model_args, result)
                        _persist_best_head_metrics_to_registry(ctx, model_row, model_args, result)
                        summary_rows.append(_result_summary_row(model_row, result, cache_path))

                        status.success(
                            f"Finished {model_label}: "
                            f"{format_classifier_config(result.get('best_config'))} "
                            f"(Valid MCC={result.get('best_valid_mcc', result.get('best_mcc'))})"
                        )

                        if train_target == current_repeat_target:
                            st.session_state["sidebar_classification_head_config"] = str(result.get("best_config"))
                            st.session_state["optimized_k_value"] = str(result.get("best_config"))
                            st.session_state["learned_classifier_label"] = format_classifier_config(result.get("best_config"))
                            st.session_state["k_opt_best_mcc"] = result.get("best_mcc")
                            st.session_state["k_opt_curve"] = result.get("knn", {}).get("mcc_per_k", [])
                            st.session_state["k_opt_proto_results"] = result.get("prototypes", {})
                            st.session_state["current_n_aug"] = int(getattr(model_args, "n_aug", 0) or 0)

                        job_completed_units[job_idx] = total_heads_per_job
                        job_current_text[job_idx] = "Done"

                    except Exception as exc:
                        job_state = "error"
                        # Mark the failed job complete from a scheduling/progress perspective;
                        # the summary clearly records the error.
                        job_completed_units[job_idx] = total_heads_per_job
                        job_current_text[job_idx] = "Error"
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
                                "Cache Path": f"ERROR: {exc}",
                            }
                        )
                        status.error(f"Classifier-head job failed for {model_label}: {exc}")

                    stack_done[stack_key] = min(
                        stack_done.get(stack_key, 0) + 1,
                        stack_totals.get(stack_key, 1),
                    )
                    stack_status[stack_key] = job_state
                    completed_jobs += 1
                    _refresh_progress_ui()

            _drain_progress_events()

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
# Trial-level repeated-holdout progress
# -------------------------------------------------

def _render_repeated_trial_table(task: str | None) -> None:
    """Show one row per completed Optuna trial with its repeat-score array."""
    if not task:
        return
    root = Path("logs") / "progresses" / str(task) / "csv"
    if not root.is_dir():
        return
    frames = []
    for path in root.glob("*_repeat_progress.csv"):
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return
    progress = pd.concat(frames, ignore_index=True, sort=False)
    if "trial_index" not in progress or "event" not in progress:
        return
    progress = progress.copy()
    progress["event"] = progress["event"].astype(str)
    progress["trial_index"] = pd.to_numeric(progress["trial_index"], errors="coerce")
    progress = progress.dropna(subset=["trial_index"])
    if progress.empty:
        return

    aggregate = progress[progress["event"].eq("trial_aggregate")].copy()
    repeats = progress[progress["event"].eq("repeat_completed")].copy()
    rows = []
    complete_keys = set()
    for _, row in aggregate.sort_values(["run_tag", "trial_index"]).drop_duplicates(
        ["run_tag", "trial_index"], keep="last"
    ).iterrows():
        try:
            scores = json.loads(row.get("completed_scores", "[]"))
        except (TypeError, json.JSONDecodeError):
            scores = []
        if not isinstance(scores, list) or len(scores) <= 1:
            continue
        tag = str(row.get("run_tag", ""))
        complete_keys.add((tag, int(row["trial_index"])))
        fraction_match = re.search(r"_P(0p\d+)", tag)
        phase = "CNN/MLP" if "CNN_MLP" in tag else "Siamese" if "SIAMESE" in tag else "Unknown"
        rows.append({
            "Phase": phase,
            "Support": fraction_match.group(1) if fraction_match else "—",
            "Trial": int(row["trial_index"]),
            "Repeat coverage": f"{len(scores)}/{len(scores)}",
            "Validation MCC mean": row.get("completed_mean"),
            "Validation MCC sample SD": float(np.std(scores, ddof=1)),
            "Validation MCC array": scores,
            "Run tag": tag,
            "HParams": row.get("hparams", "{}"),
        })
    st.subheader("Repeated-holdout Optuna trials")
    st.caption(
        "One row per completed Optuna trial and support fraction. Each row is eligible only "
        "when its full configured repeat array completed; partial trials remain excluded."
    )
    if rows:
        st.dataframe(_arrow_safe_dataframe(pd.DataFrame(rows)), use_container_width=True, hide_index=True)
    repeat_keys = {
        (str(run_tag), int(trial))
        for run_tag, trial in repeats[["run_tag", "trial_index"]].dropna().itertuples(index=False, name=None)
    }
    partial_count = len(repeat_keys - complete_keys)
    if partial_count:
        st.caption(f"{partial_count} trial(s) currently partial and excluded from the table above.")


# -------------------------------------------------
# Public page render
# -------------------------------------------------

def render(ctx):
    st.header("🧠 Learned Embedding Classification")

    active_task = st.session_state.get("production_task") or getattr(ctx.args, "task", None)
    _render_repeated_trial_table(active_task)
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
            value=False,
            key="learned_show_all_models",
            help=(
                "Diagnostic mode: load every fold artifact. By default aggregate reporting "
                "loads every checkpoint from each mean-best shared Optuna trial."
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
            "Aggregate reporting loads only complete repeat arrays from mean-best shared "
            "Optuna trials. Enable Show ALL only for artifact-level diagnostics."
        )
    winner_scoped = bool(aggregate_evaluation and not show_all_models)
    load_top_n = 99999 if show_all_models else int(top_n)
    split_cache_segment = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(st.session_state.get("sidebar_split_combo_key") or "all"))
    load_scope = "mean_winners" if winner_scoped else ("all" if show_all_models else "top")
    cache_key = f"learned_existing_heads_df_v11_{active_task}_{split_cache_segment}_{load_scope}_{load_top_n}"
    error_key = f"learned_existing_errors_v11_{active_task}_{split_cache_segment}_{load_scope}_{load_top_n}"

    winner_models_df = _load_repeated_holdout_winners(ctx) if winner_scoped else None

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
                    ctx,
                    top_n=load_top_n,
                    aggregate_all=bool(show_all_models),
                    models_df=winner_models_df,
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
                ctx,
                top_n=load_top_n,
                aggregate_all=bool(show_all_models),
                models_df=winner_models_df,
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

        heatmap_models_df = (
            winner_models_df
            if winner_scoped
            else _load_top_models(
                ctx, top_n=load_top_n, aggregate_all=bool(show_all_models)
            )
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
