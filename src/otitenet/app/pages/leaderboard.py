import argparse
import csv
import glob
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, auc as sk_auc, matthews_corrcoef, roc_curve
from sklearn.preprocessing import LabelEncoder

from otitenet.app.display_metrics import (
    _arrow_safe_dataframe,
    _head_config_label_global,
)
from otitenet.app.model_loading import load_model_and_prototypes
from otitenet.app.artifact_registry import (
    allow_legacy_best_models_artifacts,
    clear_artifact_registry_caches,
    preferred_model_artifact_dir,
    scan_best_models_registry,
)
from otitenet.app.services.inference_results_service import labels_match
from otitenet.app.utils import (
    _make_model_selection_key,
    _unique_preserve_order,
    apply_selection_keys_to_models_df,
    assign_stable_model_ids,
    attach_inference_train_sample_count,
    attach_task_column,
    best_cached_head_metrics_for_model_row,
    canonical_dataset_path,
    ensure_int,
    ensure_calibration_alias_columns,
    extract_params_from_log_path,
    filter_models_df_by_task,
    fold_from_model_row,
    format_classifier_config,
    get_calibration_metrics,
    get_model_order_metric,
    get_model_split_config,
    get_split_mcc_metrics,
    metric_value_from_mapping,
    resolve_best_classifier_config,
    repeat_from_model_row,
    sort_dataframe_by_model_metric,
    split_combo_key_from_row,
    split_config_key,
    support_fraction_from_model_row,
)
from otitenet.app.utils_dataset_names import get_short_dataset_name, get_short_dataset_names
from otitenet.data.data_getters import get_images_loaders
from otitenet.data.labels import labels_for_task
from otitenet.logging.metrics import MCC
from otitenet.utils.encoding_utils import (
    compute_prototypes_by_strategy,
    flatten_prototype_dict,
)
from otitenet.utils.utils import get_empty_traces


# -------------------------------------------------
# Shared helpers
# -------------------------------------------------

_FRESH_FRACTIONS = ["0p0", "0p02", "0p05", "0p1", "0p25", "0p5"]
_FRESH_FRACTION_CALIBRATION = {
    "0p0": 0,
    "0p5": 122,
    "0p25": 61,
    "0p1": 24,
    "0p05": 12,
    "0p02": 5,
}

def _k(page_key: str, key: str) -> str:
    """Namespace Streamlit keys so this page can be rendered in multiple tabs."""
    return f"{page_key}_{key}"


def _safe_float(value, default=np.nan):
    try:
        if value is None:
            return default
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def _safe_metric(value, digits: int = 4) -> str:
    value = _safe_float(value)
    if pd.isna(value):
        return "—"
    return f"{value:.{digits}f}"


def _has_value(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value).strip() not in {"", "nan", "None", "<NA>"}


def _first_value(*values, default=None):
    for value in values:
        if _has_value(value):
            return value
    return default


def _clean_str(value, default: str = "") -> str:
    value = _first_value(value, default=default)
    return str(value).strip()


def _checkpoint_class_count_for_run_dir(run_dir: str) -> Optional[int]:
    run_dir = _clean_str(run_dir)
    if not run_dir:
        return None
    model_path = run_dir if run_dir.endswith(".pth") else os.path.join(run_dir, "model.pth")
    try:
        stat = os.stat(model_path)
    except OSError:
        return None
    return _checkpoint_class_count_cached(model_path, stat.st_mtime_ns, stat.st_size)


@st.cache_data(show_spinner=False, max_entries=20000)
def _checkpoint_class_count_cached(model_path: str, mtime_ns: int, size: int) -> Optional[int]:
    try:
        try:
            checkpoint = torch.load(model_path, map_location="cpu", mmap=True)
        except RuntimeError as exc:
            if "mmap" not in str(exc).lower():
                raise
            checkpoint = torch.load(model_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state, dict):
            return None
        for key, value in state.items():
            if str(key).endswith("subcenters") or str(key) == "subcenters":
                if value is not None and hasattr(value, "shape") and len(value.shape) > 0:
                    return int(value.shape[0])
    except Exception:
        return None
    return None


def _model_artifact_matches_task(run_dir: str, task: object) -> bool:
    checkpoint_n_cats = _checkpoint_class_count_for_run_dir(run_dir)
    if checkpoint_n_cats is None:
        return True
    try:
        return checkpoint_n_cats == len(labels_for_task(task))
    except Exception:
        return True


def _clone_args(args):
    """Copy argparse-like args safely."""
    try:
        return argparse.Namespace(**vars(args))
    except Exception:
        return argparse.Namespace()


def _apply_model_row_to_args(args, row_dict: Dict[str, Any]):
    """Return a local args object updated from a leaderboard/model row."""
    local_args = _clone_args(args)
    row = dict(row_dict or {})

    parsed = extract_params_from_log_path(
        _first_value(
            row.get("Best Model Dir"),
            row.get("best_model_dir"),
            row.get("Log Path"),
            row.get("log_path"),
            default="",
        )
    )
    row.update({k: v for k, v in parsed.items() if v is not None})

    mapping = {
        "Model Name": "model_name",
        "FGSM": "fgsm",
        "Normalize": "normalize",
        "N_Calibration": "n_calibration",
        "Classif_Loss": "classif_loss",
        "DLoss": "dloss",
        "Dist_Fct": "dist_fct",
        "Prototypes": "prototypes_to_use",
    }

    for row_key, arg_key in mapping.items():
        if _has_value(row.get(row_key)):
            setattr(local_args, arg_key, row.get(row_key))

    if _has_value(row.get("NSize")):
        local_args.new_size = ensure_int(row.get("NSize"))
    if _has_value(row.get("NPos")):
        local_args.n_positives = ensure_int(row.get("NPos"))
    if _has_value(row.get("NNeg")):
        local_args.n_negatives = ensure_int(row.get("NNeg"))
    if _has_value(row.get("N_Neighbors")):
        local_args.n_neighbors = ensure_int(row.get("N_Neighbors"))

    proto_strat = _first_value(row.get("Proto_Strat"), row.get("prototype_strategy"))
    proto_comp = _first_value(row.get("Proto_Comp"), row.get("prototype_components"))
    if _has_value(proto_strat):
        local_args.prototype_strategy = proto_strat
    if _has_value(proto_comp):
        local_args.prototype_components = ensure_int(proto_comp)

    for row_key, arg_key in {
        "train_datasets": "train_datasets",
        "Train Datasets": "train_datasets",
        "valid_dataset": "valid_dataset",
        "Valid Dataset": "valid_dataset",
        "test_dataset": "test_dataset",
        "Test Dataset": "test_dataset",
    }.items():
        if _has_value(row.get(row_key)):
            setattr(local_args, arg_key, row.get(row_key))

    if _first_value(row.get("_split_config_in_path"), row.get("Split Segment"), row.get("split_config_key")) is not None:
        local_args.split_config_in_path = True
        local_args._split_config_in_path = True

    dataset = _first_value(row.get("Dataset"), parsed.get("Dataset"))
    if _has_value(dataset):
        dataset = str(dataset)
        local_args.path = dataset if os.path.isabs(dataset) or dataset.startswith("data/") else os.path.join("data", dataset)

    return local_args


def top_models_head_label(row_dict, args):
    """Return the learned-embedding head currently/best applied for this model row."""
    try:
        local_args = _apply_model_row_to_args(args, row_dict)
        row = dict(row_dict or {})

        head_config = row.get("Head Config")
        if _has_value(head_config):
            stored_head = row.get("Head")
            if _has_value(stored_head) and str(stored_head).strip() != "—":
                return str(stored_head)
        if not _has_value(head_config) and st.session_state.get("leaderboard_enrich_all_metrics", False):
            head_config = resolve_best_classifier_config(local_args, use_optimized=True)

        metadata = _load_model_row_metadata(row)
        metadata_args = metadata.get("args", {}) if isinstance(metadata, dict) else {}
        kind = _clean_str(_first_value(metadata_args.get("kind"), metadata.get("kind", "") if isinstance(metadata, dict) else "")).lower()
        variant = _clean_str(_first_value(metadata_args.get("variant"), metadata.get("variant", "") if isinstance(metadata, dict) else "")).lower()
        exp_id = _clean_str(metadata_args.get("exp_id")).lower()
        complete_log_path = str(metadata.get("complete_log_path", "") if isinstance(metadata, dict) else "").strip().lower()
        siamese_inference = _clean_str(
            _first_value(metadata_args.get("siamese_inference"), getattr(local_args, "siamese_inference", "linearsvc"))
        ).lower()

        classif_loss = str(getattr(local_args, "classif_loss", "")).lower()
        is_cnn_mlp = (
            variant in {"cnn_transfer", "cnn_scratch", "mlp"}
            or "cnn_mlp_compare" in complete_log_path
            or ("_cnn_" in exp_id and "_siamese_" not in exp_id)
            or ("_mlp_" in exp_id and "_siamese_" not in exp_id)
        )
        if is_cnn_mlp:
            variant_label = {
                "cnn_transfer": "CNN transfer",
                "cnn_scratch": "CNN scratch",
                "mlp": "MLP",
            }.get(variant, "CNN/MLP")
            if "_cnn_" in exp_id:
                variant_label = "CNN transfer"
            elif "_mlp_" in exp_id:
                variant_label = "MLP"
            if classif_loss in {"ce", "cross_entropy", "cross-entropy"}:
                return f"{variant_label} CE head"
            if classif_loss == "hinge":
                return f"{variant_label} hinge head"
            return f"{variant_label} classifier head"

        if classif_loss in {"ce", "cross_entropy", "cross-entropy"} and str(head_config) in {"0", "0.0", "knn0", "None", ""}:
            if siamese_inference == "knn":
                return f"KNN (nn={ensure_int(row.get('N_Neighbors'))})"
            if siamese_inference == "logisticregression":
                return "Logistic Regression"
            return "Linear SVC"

        if not _has_value(head_config):
            if siamese_inference == "knn":
                return f"KNN (nn={ensure_int(row.get('N_Neighbors'))})"
            if siamese_inference == "logisticregression":
                return "Logistic Regression"
            if siamese_inference == "mlp_head":
                return "MLP Head"
            return "Linear SVC"

        label = format_classifier_config(head_config)
        if not label or str(label).strip() in {"", "—", "None", "nan"}:
            label = _head_config_label_global(head_config)
        label = label.replace("KNN (k=", "KNN (nn=")
        label = label.replace("KNN k=", "KNN (nn=")
        return label
    except Exception:
        try:
            nn = ensure_int(row_dict.get("N_Neighbors"))
            return f"KNN (nn={nn})"
        except Exception:
            return "—"


def _load_model_row_metadata(row: dict) -> dict:
    log_path = _first_value(row.get("Log Path"), row.get("log_path"))
    if not _has_value(log_path):
        return {}

    candidates = [
        os.path.join(str(log_path), "run_metadata.json"),
        os.path.join(str(log_path), "run_summary.json"),
    ]

    for path in candidates:
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                if isinstance(payload, dict):
                    return payload
        except Exception:
            continue

    return {}


def _leaderboard_project_root() -> Path:
    """Return the repository root for locating comparison CSV artifacts."""
    return Path(__file__).resolve().parents[4]


def _find_project_artifact(filename: str) -> Optional[Path]:
    """Return the first matching artifact path under the project root."""
    project_root = _leaderboard_project_root()
    direct = project_root / filename
    if direct.exists():
        return direct

    pattern = str(project_root / "**" / filename)
    matches = sorted(Path(match) for match in glob.glob(pattern, recursive=True))
    return matches[0] if matches else None


def _best_row_by_metric(df: pd.DataFrame, metric_col: str) -> Optional[pd.Series]:
    if df is None or df.empty or metric_col not in df.columns:
        return None
    metric = pd.to_numeric(df[metric_col], errors="coerce")
    if metric.notna().any():
        return df.loc[metric.idxmax()]
    return None


def _normalized_model_value(row: pd.Series, *columns: str) -> str:
    """Return the first populated model-table value as normalized lowercase text."""
    for column in columns:
        value = row.get(column)
        if _has_value(value):
            return str(value).strip().lower()
    return ""


def _inference_fraction_model_rows(models_df: pd.DataFrame, fraction: str) -> pd.DataFrame:
    """Select app model rows for one support fraction and the inference split.

    Historical runs used one fixed ``inference_fraction_hist_v2`` path and a
    globally fixed calibration count.  Repeated patient holdouts instead encode
    the support fraction in each scenario path; their exact image counts can
    differ by one across repeats.  The path token is therefore authoritative.
    """
    if models_df is None or models_df.empty:
        return pd.DataFrame()

    df = models_df.copy()
    valid = df.apply(
        lambda row: _normalized_model_value(row, "valid_dataset", "Valid Dataset") == "inference",
        axis=1,
    )
    test = df.apply(
        lambda row: _normalized_model_value(row, "test_dataset", "Test Dataset") == "inference",
        axis=1,
    )
    n_calibration = pd.to_numeric(
        df.get("N_Calibration", df.get("n_calibration")), errors="coerce"
    )
    expected_n = _FRESH_FRACTION_CALIBRATION[fraction]
    model_paths = df.apply(
        lambda row: " ".join(
            str(_first_value(row.get(column), default=""))
            for column in (
                "Dataset",
                "Log Path",
                "Artifact Log Path",
                "Best Model Dir",
                "Source Run Path",
            )
        ).lower(),
        axis=1,
    )
    # Accept both the legacy ``train0_seed42`` spelling and modern scenario
    # paths such as ``..._r4_holdout1_train0p25_seed277``.
    requested = "0p0" if fraction in {"0", "0p0"} else str(fraction)
    extracted = model_paths.str.extract(
        r"(?:^|[_/])train(?P<fraction>0(?:p\d+)?)(?:_seed|[_/]|$)",
        expand=True,
    )["fraction"].replace({"0": "0p0"})
    legacy_fraction = "0" if requested == "0p0" else requested
    legacy_token = f"inference_fraction_hist_v2_train{legacy_fraction}_seed42"
    fraction_match = extracted.eq(requested) | (
        model_paths.str.contains(legacy_token, regex=False)
        & n_calibration.eq(expected_n)
    )
    return df[valid & test & fraction_match].copy()


def _is_cnn_model_row(row: pd.Series) -> bool:
    """Apply the app convention: CE with no distance loss is a non-Siamese CNN."""
    classif_loss = _normalized_model_value(row, "Classif_Loss", "classif_loss", "loss")
    dist_fct = _normalized_model_value(row, "Dist_Fct", "dist_fct")
    return classif_loss == "ce" and dist_fct == "none"


def _is_mlp_head_row(row: pd.Series) -> bool:
    """Return whether the displayed app head is an MLP head."""
    head = _normalized_model_value(
        row,
        "Head",
        "Head Config",
        "best_head_name",
        "best_head_config",
    )
    return "mlp" in head


def _saved_head_model_rows(models_df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows whose validation score has complete saved-head provenance."""
    if models_df is None or models_df.empty or "Valid MCC" not in models_df.columns:
        return pd.DataFrame(columns=getattr(models_df, "columns", None))

    valid_mcc = pd.to_numeric(models_df["Valid MCC"], errors="coerce").notna()
    head_present = models_df.apply(
        lambda row: _has_value(
            _first_value(
                row.get("Head"),
                row.get("Head Config"),
                row.get("best_head_name"),
                row.get("best_head_config"),
            )
        ),
        axis=1,
    )
    retained = models_df[valid_mcc & head_present].copy()
    if retained.empty:
        return retained

    # Historical saved heads did not always persist n_aug.  By contract those
    # runs used no head augmentation, so expose the missing value as zero.
    if "Head N Aug" not in retained.columns:
        retained["Head N Aug"] = 0
    retained["Head N Aug"] = retained.apply(
        lambda row: _first_value(
            row.get("Head N Aug"),
            row.get("N Aug"),
            row.get("best_head_n_aug"),
            default=0,
        ),
        axis=1,
    )
    return retained


def _siamese_head_and_n_aug(row: pd.Series) -> Tuple[Any, Any]:
    """Return saved-head provenance or the original Siamese inference head."""
    head = _first_value(
        row.get("Head"),
        row.get("Head Config"),
        row.get("best_head_name"),
        row.get("best_head_config"),
    )
    if not _has_value(head):
        head = top_models_head_label(row.to_dict(), argparse.Namespace())

    n_aug = _first_value(
        row.get("Head N Aug"),
        row.get("N Aug"),
        row.get("best_head_n_aug"),
        default=0,
    )
    return head, n_aug


def _source_run_id(row: pd.Series) -> str:
    """Return a compact, searchable source-run identifier for provenance."""
    source = _first_value(
        row.get("Source Run Path"),
        row.get("Log Path"),
        row.get("Artifact ID"),
        default="",
    )
    source_id = Path(str(source).rstrip("/")).name
    return source_id[:12]


def _fresh_metric_comparison_table(
    models_df: pd.DataFrame,
    model_metric: str,
    cnn_mlp_metric: Optional[str],
    selection_metric: str = "Valid MCC",
    task: Optional[str] = None,
) -> pd.DataFrame:
    """Report one metric for models selected by a validation metric.

    Sensitivity and specificity are companion metrics of either the MCC- or
    AUC-selected winner; they are never used as selection criteria themselves.
    """
    # This project-level CSV predates task-scoped comparison artifacts and was
    # generated for four_classes_220818.  Never leak it into another selected
    # task; new tasks must remain blank until their own CNN/MLP runs exist.
    legacy_csv_tasks = {"four_classes_220818"}
    allow_legacy_csv = task is None or str(task) in legacy_csv_tasks
    base_path = (
        _find_project_artifact("inference_fraction_best_by_architecture.csv")
        if allow_legacy_csv
        else None
    )
    if base_path is None and (models_df is None or models_df.empty):
        return pd.DataFrame()

    base_df = pd.read_csv(base_path) if base_path is not None else pd.DataFrame()
    if not base_df.empty and "fraction" in base_df.columns:
        base_df["fraction"] = base_df["fraction"].astype(str)

    rows: List[Dict[str, Any]] = []
    for fraction in _FRESH_FRACTIONS:
        row: Dict[str, Any] = {
            "fraction": fraction,
            "inference train images": _FRESH_FRACTION_CALIBRATION[fraction],
            "Siamese": np.nan,
            "CNN/MLP": np.nan,
            "CNN/head": np.nan,
        }

        if cnn_mlp_metric and not base_df.empty and "fraction" in base_df.columns:
            base_match = base_df[base_df["fraction"] == fraction]
            if not base_match.empty:
                row["CNN/MLP"] = pd.to_numeric(
                    pd.Series([base_match.iloc[0].get(cnn_mlp_metric)]),
                    errors="coerce",
                ).iloc[0]

        fraction_models = _inference_fraction_model_rows(models_df, fraction)
        if not fraction_models.empty and selection_metric in fraction_models.columns:
            cnn_mask = fraction_models.apply(_is_cnn_model_row, axis=1)
            siamese_best = _best_row_by_metric(
                fraction_models[~cnn_mask], selection_metric
            )
            if siamese_best is not None:
                siamese_head, siamese_n_aug = _siamese_head_and_n_aug(siamese_best)
                row["Siamese"] = pd.to_numeric(
                    pd.Series([siamese_best.get(model_metric)]), errors="coerce"
                ).iloc[0]
                row["Siamese head"] = siamese_head
                row["Siamese n_aug"] = siamese_n_aug
                row["Siamese source"] = _source_run_id(siamese_best)

            saved_head_models = _saved_head_model_rows(fraction_models)
            saved_cnn_mask = saved_head_models.apply(_is_cnn_model_row, axis=1)
            custom_cnn = saved_head_models[
                saved_cnn_mask & ~saved_head_models.apply(_is_mlp_head_row, axis=1)
            ]
            cnn_best = _best_row_by_metric(custom_cnn, selection_metric)
            if cnn_best is not None:
                row["CNN/head"] = pd.to_numeric(
                    pd.Series([cnn_best.get(model_metric)]), errors="coerce"
                ).iloc[0]
                row["CNN/head classifier"] = _first_value(
                    cnn_best.get("Head"), cnn_best.get("Head Config")
                )
                row["CNN/head n_aug"] = _first_value(
                    cnn_best.get("Head N Aug"), cnn_best.get("N Aug"), default=0
                )
                row["CNN/head source"] = _source_run_id(cnn_best)

        rows.append(row)

    df = pd.DataFrame(rows)
    ordered_cols = [
        "fraction",
        "inference train images",
        "Siamese",
        "Siamese head",
        "Siamese n_aug",
        "Siamese source",
        "CNN/MLP",
        "CNN/head",
        "CNN/head classifier",
        "CNN/head n_aug",
        "CNN/head source",
    ]
    df = df[[column for column in ordered_cols if column in df.columns]]
    df["fraction"] = pd.Categorical(df["fraction"], categories=_FRESH_FRACTIONS, ordered=True)
    df = df.sort_values("fraction").reset_index(drop=True)
    df["fraction"] = df["fraction"].astype(str)
    return df


def _fresh_score_comparison_table(
    models_df: pd.DataFrame, task: Optional[str] = None
) -> pd.DataFrame:
    """Compare validation MCC for retrained heads and fresh CNN/MLP runs."""
    return _fresh_metric_comparison_table(
        models_df,
        model_metric="Valid MCC",
        cnn_mlp_metric="cnn_mlp_best_mcc",
        task=task,
    )


# -------------------------------------------------
# Data loading / dataframe construction
# -------------------------------------------------

def _query_best_models(cursor) -> Tuple[List[tuple], bool]:
    """Fetch model registry rows. Prefer model_rank when available."""
    try:
        cursor.execute(
            """
            SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg,
                   dloss, dist_fct, classif_loss, n_calibration,
                   accuracy, mcc,
                   train_mcc, valid_mcc, test_mcc, all_mcc,
                   valid_accuracy, train_auc, valid_auc, test_auc, all_auc,
                   ece, brier,
                   best_head_config, best_head_name, best_head_family, best_head_n_aug,
                   normalize, n_neighbors, log_path, model_rank,
                   prototype_strategy, prototype_components,
                   train_datasets, valid_dataset, test_dataset, split_config_key,
                   artifact_id, best_model_dir, source_run_log_path
            FROM best_models_registry
            ORDER BY (model_rank IS NULL) ASC, model_rank ASC,
                     COALESCE(valid_mcc, mcc) DESC
            """
        )
        return cursor.fetchall() or [], True
    except Exception:
        try:
            try:
                cursor.execute(
                    """
                    SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg,
                           dloss, dist_fct, classif_loss, n_calibration,
                           accuracy, mcc, normalize, n_neighbors, log_path,
                           prototype_strategy, prototype_components,
                           train_datasets, valid_dataset, test_dataset, split_config_key,
                           artifact_id, best_model_dir, source_run_log_path
                    FROM best_models_registry
                    ORDER BY COALESCE(valid_mcc, mcc) DESC
                    """
                )
                return cursor.fetchall() or [], False
            except Exception:
                cursor.execute(
                    """
                    SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg,
                           dloss, dist_fct, classif_loss, n_calibration,
                           accuracy, mcc, normalize, n_neighbors, log_path,
                           prototype_strategy, prototype_components,
                           train_datasets, valid_dataset, test_dataset, split_config_key
                    FROM best_models_registry
                    ORDER BY mcc DESC  -- legacy fallback, no valid_mcc column
                    """
                )
                rows = cursor.fetchall() or []
                return [tuple(list(row) + [None, None, None]) for row in rows], False
        except Exception:
            cursor.execute(
                """
                SELECT id, model_name, nsize, fgsm, prototypes, npos, nneg,
                       dloss, dist_fct, classif_loss, n_calibration,
                       accuracy, mcc, normalize, n_neighbors, log_path,
                       prototype_strategy, prototype_components
                FROM best_models_registry
                ORDER BY mcc DESC
                """
            )
            rows = cursor.fetchall() or []
            return [tuple(list(row) + [None, None, None, None, None, None, None]) for row in rows], False


def _models_dataframe_from_rows(rows: List[tuple], use_db_rank: bool) -> pd.DataFrame:
    if use_db_rank:
        columns = [
            "Registry ID", "Model Name", "NSize", "FGSM", "Prototypes", "NPos",
            "NNeg", "DLoss", "Dist_Fct", "Classif_Loss", "N_Calibration",
            "Accuracy", "MCC",
            "Train MCC", "Valid MCC", "Test MCC", "All MCC",
            "Valid Accuracy", "Train AUC", "Valid AUC", "Test AUC", "All AUC",
            "ECE", "Brier",
            "Head Config", "Head", "Head Family", "Head N Aug",
            "Normalize", "N_Neighbors", "Log Path", "#",
            "Proto_Strat", "Proto_Comp",
            "train_datasets", "valid_dataset", "test_dataset", "split_config_key",
            "Artifact ID", "Best Model Dir", "Source Run Path",
        ]
    else:
        columns = [
            "Registry ID", "Model Name", "NSize", "FGSM", "Prototypes", "NPos",
            "NNeg", "DLoss", "Dist_Fct", "Classif_Loss", "N_Calibration",
            "Accuracy", "MCC", "Normalize", "N_Neighbors", "Log Path",
            "Proto_Strat", "Proto_Comp",
            "train_datasets", "valid_dataset", "test_dataset", "split_config_key",
            "Artifact ID", "Best Model Dir", "Source Run Path",
        ]

    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows, columns=columns)
    if "exp ID" not in df.columns:
        df["exp ID"] = ""

    if df.empty:
        return df
    df = ensure_calibration_alias_columns(df)

    # Preserve task information from the original registry path before Log Path is
    # swapped to a source-run artifact path that no longer encodes best_models/<task>/.
    df = attach_task_column(df)

    if "Best Model Dir" not in df.columns:
        df["Best Model Dir"] = df.get("Log Path", "")
    if "Source Run Path" not in df.columns:
        df["Source Run Path"] = ""
    for idx, row in df.iterrows():
        preferred = preferred_model_artifact_dir(row.to_dict())
        if preferred:
            df.at[idx, "Artifact Log Path"] = preferred
            df.at[idx, "Log Path"] = preferred
        dataset = _first_value(row.get("Dataset"), row.get("Artifact Dataset"))
        if not _has_value(dataset):
            for path_key in ("Best Model Dir", "Artifact Log Path", "Log Path", "Source Run Path"):
                parsed_dataset = extract_params_from_log_path(df.at[idx, path_key] if path_key in df.columns else "").get("Dataset")
                if _has_value(parsed_dataset):
                    dataset = parsed_dataset
                    break
        if _has_value(dataset):
            df.at[idx, "Dataset"] = str(dataset).strip().replace("\\", "/")

    if "MCC" in df.columns or "Valid MCC" in df.columns:
        # Rank by valid_mcc (cv=3, same as Optuna sweep); fall back to mcc for legacy rows.
        df["_valid_mcc_sort"] = pd.to_numeric(df.get("Valid MCC"), errors="coerce").fillna(float("-inf"))
        df["_mcc_sort"] = pd.to_numeric(df.get("MCC"), errors="coerce").fillna(float("-inf"))
        df = df.sort_values(
            ["_valid_mcc_sort", "_mcc_sort"], ascending=[False, False]
        ).drop(columns=["_valid_mcc_sort", "_mcc_sort"])

    if "Log Path" in df.columns:
        df = df.dropna(subset=["Log Path"])
        df = df[df["Log Path"].astype(str) != ""]

    for idx, row in df.iterrows():
        split_config = get_model_split_config(row.get("Log Path"))
        for col in ["train_datasets", "valid_dataset", "test_dataset", "split_config_key"]:
            if col in df.columns and (pd.isna(row.get(col)) or str(row.get(col)).strip() in {"", "None", "nan"}):
                df.at[idx, col] = split_config.get(col)

    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _models_dataframe_from_log_tree() -> pd.DataFrame:
    """Scan logs/best_models so freshly mirrored artifacts can appear before DB sync."""
    if not allow_legacy_best_models_artifacts():
        return pd.DataFrame()
    try:
        artifacts = scan_best_models_registry("logs/best_models")
    except Exception:
        return pd.DataFrame()

    if artifacts is None or artifacts.empty:
        return pd.DataFrame()

    df = pd.DataFrame(
        {
            "Registry ID": pd.NA,
            "exp ID": "",
            "Model Name": artifacts.get("model_name", ""),
            "NSize": artifacts.get("nsize", ""),
            "FGSM": artifacts.get("fgsm", ""),
            "Prototypes": artifacts.get("prototypes", ""),
            "NPos": artifacts.get("npos", ""),
            "NNeg": artifacts.get("nneg", ""),
            "DLoss": artifacts.get("dloss", ""),
            "Dist_Fct": artifacts.get("dist_fct", ""),
            "Classif_Loss": artifacts.get("classif_loss", ""),
            "N_Calibration": artifacts.get("n_calibration", ""),
            "Accuracy": np.nan,
            "MCC": np.nan,
            "Normalize": artifacts.get("normalize", ""),
            "N_Neighbors": artifacts.get("n_neighbors", ""),
            "Log Path": artifacts.get("model_dir", ""),
            "Proto_Strat": artifacts.get("prototype_strategy", ""),
            "Proto_Comp": artifacts.get("prototype_components", ""),
            "train_datasets": "",
            "valid_dataset": "",
            "test_dataset": "",
            "split_config_key": "",
            "Artifact ID": artifacts.get("artifact_id", ""),
            "Best Model Dir": artifacts.get("model_dir", ""),
            "Source Run Path": artifacts.get("run_log_path", ""),
            "train_encodings_path": artifacts.get("train_encodings_path", ""),
            "valid_encodings_path": artifacts.get("valid_encodings_path", ""),
            "test_encodings_path": artifacts.get("test_encodings_path", ""),
            "Source": "logs/best_models",
            "Task": artifacts.get("task", ""),
        }
    )

    for idx, row in df.iterrows():
        split_config = get_model_split_config(row.get("Log Path"))
        for col in ["train_datasets", "valid_dataset", "test_dataset", "split_config_key"]:
            value = row.get(col)
            if pd.isna(value) or str(value).strip() in {"", "None", "nan"}:
                df.at[idx, col] = split_config.get(col, "")

    return df


def _dataset_path_from_manifest_value(value: Any) -> str:
    dataset = str(value or "").strip().replace("\\", "/")
    if dataset and "/" not in dataset and dataset.startswith("otite_ds_"):
        parts = dataset.split("_", 3)
        if len(parts) == 4:
            dataset = f"{parts[0]}_{parts[1]}_{parts[2]}/{parts[3]}"
    return dataset


def _dataset_path_from_run_metadata(run_path: str) -> str:
    """Return the trained dataset path segment from a run_metadata.json file."""
    if not run_path:
        return ""
    metadata_path = os.path.join(str(run_path), "run_metadata.json")
    try:
        with open(metadata_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception:
        return ""
    args_payload = payload.get("args") if isinstance(payload, dict) else None
    if not isinstance(args_payload, dict):
        return ""
    dataset = str(args_payload.get("path", "") or "").strip().replace("\\", "/")
    if dataset.startswith("data/"):
        dataset = dataset[len("data/") :]
    return dataset


def _progress_metrics_artifact_paths(
    row_task: str,
    row: pd.Series,
) -> Tuple[str, str, str]:
    """Resolve standard and CNN/MLP-comparison artifact layouts.

    CNN/MLP comparison trials store one UUID directory beneath the run tag and
    three independently selectable variant directories beneath that UUID.
    """
    uuid = _clean_str(row.get("uuid"))
    run_tag = _clean_str(row.get("run_tag"))
    variant = _clean_str(row.get("variant"))
    candidates = []
    if uuid:
        candidates.append(os.path.join("logs", row_task, uuid))
        if run_tag:
            candidates.append(
                os.path.join("logs", row_task, "cnn_mlp_compare", run_tag, uuid)
            )
    source_run_path = next((path for path in candidates if os.path.isdir(path)), "")
    best_model_dir = source_run_path
    if source_run_path and variant:
        variant_dir = os.path.join(source_run_path, variant)
        if os.path.isdir(variant_dir):
            best_model_dir = variant_dir
    artifact_id = f"{uuid}:{variant}" if uuid and variant else uuid
    return source_run_path, best_model_dir, artifact_id


@st.cache_data(show_spinner=False, persist="disk")  # Reuse inventory across app restarts; Refresh invalidates it.
def _progress_manifest_models_dataframe(task: Optional[str] = None) -> pd.DataFrame:
    task_text = str(task or "").strip()
    roots = []
    if task_text:
        roots.append(os.path.join("logs", "progresses", task_text))
    else:
        roots.append(os.path.join("logs", "progresses"))

    rows: List[Dict[str, Any]] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            manifest_names = [
                name for name in filenames
                if name.startswith("PROD_") and name.endswith("_job_manifest.csv")
            ]
            for manifest_name in manifest_names:
                manifest_path = os.path.join(dirpath, manifest_name)
                try:
                    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
                except Exception:
                    continue
                if "job_state" in manifest_df.columns:
                    manifest_df = manifest_df[manifest_df["job_state"].astype(str).str.lower() == "done"]
                if task_text and "task" in manifest_df.columns:
                    manifest_df = manifest_df[manifest_df["task"].astype(str) == task_text]
                for _, row in manifest_df.iterrows():
                    row_task = _clean_str(_first_value(row.get("task"), task_text))
                    if not row_task:
                        continue
                    uuid = _clean_str(row.get("uuid"))
                    source_run_path = os.path.join("logs", row_task, uuid) if uuid else ""
                    if source_run_path and not os.path.isdir(source_run_path):
                        source_run_path = ""
                    log_path = _clean_str(_first_value(source_run_path, row.get("stdout_file"), row.get("log_file"), default=""))
                    if not log_path:
                        continue
                    if source_run_path and not _model_artifact_matches_task(source_run_path, row_task):
                        continue
                    dataset = _dataset_path_from_manifest_value(_first_value(row.get("dataset_name"), row.get("dataset_key")))
                    if not dataset and os.path.basename(dirpath).startswith("otite_ds_"):
                        dataset = _dataset_path_from_manifest_value(os.path.basename(dirpath))
                    if not dataset:
                        dataset = _dataset_path_from_run_metadata(source_run_path)
                    classif_loss = _clean_str(_first_value(row.get("classif_loss"), row.get("loss")))
                    split_key = split_config_key(row.get("train_datasets"), row.get("valid_dataset"), row.get("test_dataset"))
                    rows.append(
                        {
                            "exp ID": _clean_str(_first_value(row.get("exp_id"), row.get("job_id"), uuid)),
                            "Model Name": _clean_str(row.get("model")),
                            "NSize": _clean_str(row.get("new_size")),
                            "FGSM": _clean_str(row.get("fgsm")),
                            "Prototypes": _clean_str(_first_value(row.get("prototype"), row.get("prototypes"))),
                            "NPos": _clean_str(row.get("n_positives")),
                            "NNeg": _clean_str(row.get("n_negatives")),
                            "DLoss": _clean_str(row.get("dloss")),
                            "Dist_Fct": _clean_str(row.get("dist_fct")),
                            "Classif_Loss": classif_loss,
                            "N_Calibration": _clean_str(row.get("n_calibration")),
                            "Accuracy": np.nan,
                            "MCC": np.nan,
                            "Normalize": _clean_str(row.get("normalize")),
                            "N_Neighbors": _clean_str(_first_value(row.get("knn"), row.get("n_neighbors"))),
                            "Log Path": log_path,
                            "Proto_Strat": _clean_str(row.get("prototype_strategy")),
                            "Proto_Comp": _clean_str(row.get("prototype_components")),
                            "train_datasets": _clean_str(row.get("train_datasets")),
                            "valid_dataset": _clean_str(row.get("valid_dataset")),
                            "test_dataset": _clean_str(row.get("test_dataset")),
                            "split_config_key": split_key,
                            "Artifact ID": uuid,
                            "Best Model Dir": source_run_path or log_path,
                            "Source Run Path": source_run_path,
                            "Dataset": dataset,
                            "Source": "progress manifest",
                            "Task": row_task,
                        }
                    )
            metrics_names = [
                name for name in filenames
                if name.endswith("_completed_runs_metrics.csv")
            ]
            for metrics_name in metrics_names:
                metrics_path = os.path.join(dirpath, metrics_name)
                try:
                    with open(metrics_path, newline="", encoding="utf-8") as handle:
                        metric_records = list(csv.DictReader(handle))
                except (OSError, csv.Error, UnicodeError):
                    continue
                for row in metric_records:
                    if row.get("status", "completed").lower() != "completed":
                        continue
                    if task_text and row.get("task", task_text) != task_text:
                        continue
                    row_task = _clean_str(_first_value(row.get("task"), task_text))
                    if not row_task:
                        continue
                    source_run_path, best_model_dir, artifact_id = (
                        _progress_metrics_artifact_paths(row_task, row)
                    )
                    log_path = _clean_str(
                        _first_value(
                            best_model_dir,
                            source_run_path,
                            row.get("stdout_file"),
                            row.get("log_file"),
                            metrics_path,
                            default="",
                        )
                    )
                    if not log_path:
                        continue
                    if source_run_path and not _model_artifact_matches_task(source_run_path, row_task):
                        continue
                    dataset = _dataset_path_from_manifest_value(_first_value(row.get("dataset_name"), row.get("dataset_key")))
                    if not dataset and os.path.basename(dirpath).startswith("otite_ds_"):
                        dataset = _dataset_path_from_manifest_value(os.path.basename(dirpath))
                    if not dataset:
                        dataset = _dataset_path_from_run_metadata(source_run_path)
                    classif_loss = _clean_str(_first_value(row.get("classif_loss"), row.get("loss")))
                    split_key = _clean_str(
                        _first_value(
                            row.get("split_config_key"),
                            split_config_key(row.get("train_datasets"), row.get("valid_dataset"), row.get("test_dataset")),
                        )
                    )
                    rows.append(
                        {
                            "exp ID": _clean_str(
                                _first_value(row.get("run_tag"), row.get("exp_id"), row.get("uuid"))
                            ),
                            "Trial": _clean_str(row.get("trial_index")),
                            "Variant": _clean_str(row.get("variant")),
                            "Model Name": _clean_str(_first_value(row.get("model_name"), row.get("model"))),
                            "NSize": _clean_str(row.get("new_size")),
                            "FGSM": _clean_str(row.get("fgsm")),
                            "Prototypes": _clean_str(_first_value(row.get("prototype"), row.get("prototypes"))),
                            "NPos": _clean_str(row.get("n_positives")),
                            "NNeg": _clean_str(row.get("n_negatives")),
                            "DLoss": _clean_str(row.get("dloss")),
                            "Dist_Fct": _clean_str(row.get("dist_fct")),
                            "Classif_Loss": classif_loss,
                            "N_Calibration": _clean_str(row.get("n_calibration")),
                            "Accuracy": _safe_float(row.get("valid_accuracy")),
                            "MCC": _safe_float(row.get("valid_mcc")),
                            "Train MCC": _safe_float(row.get("train_mcc")),
                            "Valid MCC": _safe_float(row.get("valid_mcc")),
                            "Test MCC": _safe_float(row.get("test_mcc")),
                            "Train AUC": _safe_float(row.get("train_auc")),
                            "Valid AUC": _safe_float(row.get("valid_auc")),
                            "Test AUC": _safe_float(row.get("test_auc")),
                            "Valid Accuracy": _safe_float(row.get("valid_accuracy")),
                            "Normalize": _clean_str(row.get("normalize")),
                            "N_Neighbors": _clean_str(_first_value(row.get("knn"), row.get("n_neighbors"))),
                            "Log Path": log_path,
                            "Proto_Strat": _clean_str(row.get("prototype_strategy")),
                            "Proto_Comp": _clean_str(row.get("prototype_components")),
                            "train_datasets": _clean_str(row.get("train_datasets")),
                            "valid_dataset": _clean_str(row.get("valid_dataset")),
                            "test_dataset": _clean_str(row.get("test_dataset")),
                            "split_config_key": split_key,
                            "Artifact ID": artifact_id,
                            "Best Model Dir": best_model_dir or source_run_path or log_path,
                            "Source Run Path": source_run_path,
                            "Dataset": dataset,
                            "Source": "progress metrics",
                            "Task": row_task,
                            "Timestamp": _clean_str(row.get("timestamp")),
                            "Batch Entropy": _safe_float(row.get("batch_entropy_norm")),
                            "Batch NMI": _safe_float(row.get("batch_nmi")),
                            "Batch ARI": _safe_float(row.get("batch_ari")),
                        }
                    )
    return pd.DataFrame(rows)


def clear_leaderboard_data_caches() -> None:
    """Invalidate expensive UI caches only when data really changed."""
    _checkpoint_class_count_cached.clear()
    _progress_manifest_models_dataframe.clear()
    _models_dataframe_from_log_tree.clear()
    clear_artifact_registry_caches()
    # Functions below are resolved when this function is called.
    _completed_runs_head_updates.clear()
    _load_best_models_table_unfiltered.clear()
    _repeated_holdout_summary_for_task.clear()
    _live_repeat_progress_for_task.clear()
    try:
        from otitenet.app.args import clear_sidebar_data_caches
        clear_sidebar_data_caches()
    except Exception:
        pass
    try:
        from otitenet.app.services.repeat_recommendations import clear_repeat_recommendation_cache
        clear_repeat_recommendation_cache()
    except Exception:
        pass
    for key in (
        "calibration_metrics_cache",
        "leaderboard_split_mcc_cache",
        "leaderboard_n_aug_cache",
        "leaderboard_split_config_cache",
    ):
        st.session_state.pop(key, None)


@st.cache_data(show_spinner=False)
def _completed_runs_head_updates(
    csv_path: str,
    _mtime_ns: int,
    _size: int,
    task: Optional[str],
) -> pd.DataFrame:
    """Load saved-head fields, keyed by selectable artifact.

    The file metadata arguments deliberately participate in Streamlit's cache
    key.  A head-training write therefore becomes visible on the next rerun
    without waiting for the five-minute manifest cache.
    """
    try:
        completed = pd.read_csv(csv_path, low_memory=False)
    except Exception:
        return pd.DataFrame()

    if task and "task" in completed.columns:
        completed = completed[completed["task"].astype(str) == str(task)]
    if completed.empty or "uuid" not in completed.columns:
        return pd.DataFrame()

    completed = completed.copy()
    variant = completed.get("variant", pd.Series("", index=completed.index)).fillna("").astype(str).str.strip()
    uuid = completed["uuid"].fillna("").astype(str).str.strip()
    completed["Artifact ID"] = uuid.where(variant.eq(""), uuid + ":" + variant)

    rename = {
        "train_mcc": "Train MCC",
        "valid_mcc": "Valid MCC",
        "test_mcc": "Test MCC",
        "all_mcc": "All MCC",
        "valid_accuracy": "Valid Accuracy",
        "train_auc": "Train AUC",
        "valid_auc": "Valid AUC",
        "test_auc": "Test AUC",
        "all_auc": "All AUC",
        "best_head_config": "Head Config",
        "best_head_name": "Head",
        "best_head_n_aug": "Head N Aug",
    }
    available = [source for source in rename if source in completed.columns]
    if not available:
        return pd.DataFrame()

    updates = completed[["Artifact ID", *available]].rename(columns=rename)
    updates = updates[updates["Artifact ID"].astype(str).str.strip().ne("")]
    # Later rows are the latest persistence event when a run appears more than
    # once in the append-oriented completed-runs log.
    return updates.drop_duplicates("Artifact ID", keep="last").reset_index(drop=True)


def _overlay_completed_head_metrics(models_df: pd.DataFrame, task: Optional[str]) -> pd.DataFrame:
    """Overlay newly trained head metrics onto rows loaded from progress CSVs."""
    if models_df is None or models_df.empty:
        return models_df

    csv_path = _leaderboard_project_root() / "completed_runs_metrics.csv"
    try:
        stat = csv_path.stat()
    except OSError:
        return models_df

    updates = _completed_runs_head_updates(
        str(csv_path), stat.st_mtime_ns, stat.st_size, task
    )
    if updates.empty:
        return models_df

    df = models_df.copy()
    if "Artifact ID" not in df.columns:
        return df

    updates_by_id = updates.set_index("Artifact ID")
    artifact_ids = df["Artifact ID"].fillna("").astype(str).str.strip()
    for column in updates_by_id.columns:
        mapped = artifact_ids.map(updates_by_id[column])
        populated = mapped.notna()
        if column in {"Head", "Head Config"}:
            populated &= mapped.astype(str).str.strip().ne("")
        if column not in df.columns:
            df[column] = np.nan
        df.loc[populated, column] = mapped[populated]
    return df


def _overlay_progress_scores(models_df: pd.DataFrame, progress_df: pd.DataFrame) -> pd.DataFrame:
    """Recover saved scores for exact artifacts already represented by DB rows.

    The registry can contain the artifact without its test/AUC scores. Do not
    discard its completed-run metrics merely because its path is already known.
    Parent source-run paths are not used: CNN variants share those directories.
    """
    if models_df is None or models_df.empty or progress_df.empty:
        return models_df
    saved = progress_df[progress_df["Source"].eq("progress metrics")]
    if saved.empty:
        return models_df
    saved = saved.drop_duplicates("Log Path", keep="last").set_index("Log Path")
    out = models_df.copy()
    paths = out["Log Path"].astype(str)
    columns = [c for c in saved.columns if c in {
        "Artifact ID", "Source", "Accuracy", "MCC", "Dataset",
        "Train MCC", "Valid MCC", "Test MCC", "Train AUC", "Valid AUC", "Test AUC",
        "Valid Accuracy", "Test Accuracy",
    } or " F1 " in c or " Recall " in c or " Precision " in c or " Support " in c]
    for column in columns:
        values = paths.map(saved[column])
        populated = values.notna()
        if column not in out.columns:
            out[column] = pd.Series(index=out.index, dtype=values.dtype)
        out.loc[populated, column] = values[populated]
    return out


def _merge_db_and_log_tree_models(db_df: pd.DataFrame, task: Optional[str] = None) -> pd.DataFrame:
    tree_df = _models_dataframe_from_log_tree()
    if tree_df.empty:
        out = db_df
    elif db_df is None or db_df.empty:
        out = tree_df
    else:
        db_df = db_df.copy()
        if "Source" not in db_df.columns:
            db_df["Source"] = "database"

        known_paths = set()
        for col in ["Log Path", "Best Model Dir", "Source Run Path"]:
            if col in db_df.columns:
                known_paths.update(
                    str(v).strip()
                    for v in db_df[col].dropna().astype(str)
                    if str(v).strip()
                )

        tree_df = tree_df[
            ~tree_df["Log Path"].astype(str).str.strip().isin(known_paths)
            & ~tree_df["Best Model Dir"].astype(str).str.strip().isin(known_paths)
        ]
        out = db_df if tree_df.empty else pd.concat([db_df, tree_df], ignore_index=True, sort=False)

    manifest_df = _progress_manifest_models_dataframe(task=task)
    if manifest_df.empty:
        return out
    if out is None or out.empty:
        return manifest_df
    out = _overlay_progress_scores(out, manifest_df)

    known_paths = set()
    for col in ["Log Path", "Best Model Dir", "Source Run Path"]:
        if col in out.columns:
            known_paths.update(
                str(v).strip()
                for v in out[col].dropna().astype(str)
                if str(v).strip()
            )
    manifest_df = manifest_df[
        ~manifest_df["Log Path"].astype(str).str.strip().isin(known_paths)
        & ~manifest_df["Best Model Dir"].astype(str).str.strip().isin(known_paths)
    ]
    if manifest_df.empty:
        return out
    return pd.concat([out, manifest_df], ignore_index=True, sort=False)


def _recent_trained_heads_for_model(row: pd.Series) -> List[Dict[str, Any]]:
    payload = st.session_state.get("learned_last_training_payload") or {}
    recent_rows = payload.get("trained_head_rows") or []
    if not recent_rows:
        return []

    model_id = _first_value(row.get("Model ID"), row.get("id"), row.get("model_id"))
    log_path = _clean_str(_first_value(row.get("Log Path"), row.get("log_path")))
    best_model_dir = _clean_str(_first_value(row.get("Best Model Dir"), row.get("best_model_dir")))
    candidates = []

    for recent in recent_rows:
        if not isinstance(recent, dict):
            continue
        recent_model_id = _first_value(recent.get("Model ID"), recent.get("id"), recent.get("model_id"))
        recent_log_path = _clean_str(_first_value(recent.get("Log Path"), recent.get("log_path")))
        model_matches = model_id is not None and recent_model_id is not None and str(model_id) == str(recent_model_id)
        path_matches = bool(recent_log_path and recent_log_path in {log_path, best_model_dir})
        if model_matches or path_matches:
            candidates.append(recent)

    return candidates


def _active_calibration_split(page_key: str | None = None) -> str:
    if page_key:
        return str(st.session_state.get(_k(page_key, "calibration_split"), "valid"))
    return str(st.session_state.get("leaderboard_calibration_split", "valid"))


def _attach_metrics(df: pd.DataFrame, calibration_split: str = "valid", enrich_metrics: bool = True) -> pd.DataFrame:
    df = df.copy()
    if "#" in df.columns:
        if "Registry Rank" not in df.columns:
            df["Registry Rank"] = df["#"].copy()

    metric_cols = [
        "Train MCC", "Valid MCC", "Test MCC",
        "Train AUC", "Valid AUC", "Test AUC",
        "ECE", "Brier",
    ]

    for col in metric_cols:
        if col not in df.columns:
            df[col] = np.nan

    # --- Prefer classifier head metrics from optimization cache if available ---
    _get_heads_for_model_args = None
    args_from_model_row = None
    if enrich_metrics:
        try:
            from otitenet.app.pages.learned_embedding import _get_heads_for_model_args, args_from_model_row
        except ImportError:
            pass

    # Presentation mode uses persisted scores. Recovering heads can reconstruct
    # predictions for every candidate and belongs to an explicit opt-in action.
    metric_rows = df if enrich_metrics else df.iloc[:0]
    for idx, row in metric_rows.iterrows():
        log_path = row.get("Log Path")
        best_model_dir = _first_value(row.get("Best Model Dir"), row.get("best_model_dir"), log_path)
        metrics_source = str(row.get("Source", "") or "").strip().lower()
        preserve_row_metrics = metrics_source == "progress metrics"
        row_provenance = " ".join(
            str(_first_value(row.get(column), default=""))
            for column in ("Dataset", "Log Path", "Best Model Dir", "Source Run Path")
        ).lower()
        repeated_holdout_progress = bool(
            preserve_row_metrics
            and re.search(r"_r\d+_holdout\d+_train0(?:p\d+)?_seed\d+", row_provenance)
        )
        head_metrics = None
        registry_head_metrics = None
        registry_head_config = _first_value(row.get("Head Config"), row.get("best_head_config"))
        registry_valid_mcc = pd.to_numeric(pd.Series([row.get("Valid MCC")]), errors="coerce").iloc[0]
        if registry_head_config is not None and str(registry_head_config).strip() not in {"", "nan", "None"} and pd.notna(registry_valid_mcc):
            registry_head_metrics = {
                "Config": registry_head_config,
                "Head": _first_value(row.get("Head"), row.get("best_head_name"), format_classifier_config(registry_head_config)),
                "N Aug": _first_value(row.get("Head N Aug"), row.get("best_head_n_aug")),
                "Train MCC": row.get("Train MCC"),
                "Valid MCC": registry_valid_mcc,
                "Test MCC": row.get("Test MCC"),
                "All MCC": row.get("All MCC"),
                "Valid Accuracy": row.get("Valid Accuracy"),
                "Train AUC": row.get("Train AUC"),
                "Valid AUC": row.get("Valid AUC"),
                "Test AUC": row.get("Test AUC"),
                "All AUC": row.get("All AUC"),
                "ECE": np.nan,
                "Brier": np.nan,
            }
        head_candidates = []
        # Repeated-holdout progress rows already carry their trial metrics and
        # can number in the hundreds.  Loading every optimization cache on each
        # Streamlit rerun made task/tab switches take minutes.  Their aggregate
        # table is built from prediction artifacts, so skip per-trial cache I/O.
        cached_head_metrics = (
            None
            if repeated_holdout_progress
            else best_cached_head_metrics_for_model_row(row.to_dict())
        )
        if cached_head_metrics:
            head_candidates.append(cached_head_metrics)
        if _get_heads_for_model_args and args_from_model_row and not repeated_holdout_progress:
            try:
                row_for_head_lookup = row.to_dict()
                row_for_head_lookup["Log Path"] = best_model_dir
                model_args = args_from_model_row(argparse.Namespace(), row_for_head_lookup)
                head_rows, _ = _get_heads_for_model_args(model_args, row_for_head_lookup)
                if head_rows:
                    head_candidates.extend(head_rows)
            except Exception:
                pass
        head_candidates.extend(_recent_trained_heads_for_model(row))
        # The optimization cache and just-trained rows are the source of truth
        # after Tab 2 retraining. Persisted registry values are only a fallback.
        if head_candidates and not preserve_row_metrics:
            head_metrics = max(
                head_candidates,
                key=lambda r: metric_value_from_mapping(r, default=float("-inf")),
            )
        if head_metrics is None and not preserve_row_metrics:
            head_metrics = registry_head_metrics
        if head_metrics:
            head_config = _first_value(head_metrics.get("Config"), head_metrics.get("config"))
            if head_config is not None:
                df.at[idx, "Head Config"] = str(head_config)
                df.at[idx, "Head"] = _first_value(head_metrics.get("Head"), format_classifier_config(head_config))
            head_n_aug = _first_value(
                head_metrics.get("N Aug"),
                head_metrics.get("Head N Aug"),
                head_metrics.get("n_aug"),
            )
            if head_n_aug is not None:
                df.at[idx, "Head N Aug"] = head_n_aug
            df.at[idx, "Train MCC"] = head_metrics.get("Train MCC", head_metrics.get("train_mcc", np.nan))
            df.at[idx, "Valid MCC"] = head_metrics.get("Valid MCC", head_metrics.get("Best Valid MCC", head_metrics.get("valid_mcc", np.nan)))
            df.at[idx, "Test MCC"] = head_metrics.get("Test MCC", head_metrics.get("Best Test MCC", head_metrics.get("test_mcc", np.nan)))
            df.at[idx, "All MCC"] = head_metrics.get("All MCC", head_metrics.get("all_mcc", np.nan))
            df.at[idx, "Valid Accuracy"] = head_metrics.get("Valid Accuracy", head_metrics.get("valid_accuracy", np.nan))
            df.at[idx, "Train AUC"] = head_metrics.get("Train AUC", head_metrics.get("train_auc", np.nan))
            df.at[idx, "Valid AUC"] = head_metrics.get("Valid AUC", head_metrics.get("Best Valid AUC", head_metrics.get("valid_auc", np.nan)))
            df.at[idx, "Test AUC"] = head_metrics.get("Test AUC", head_metrics.get("Best Test AUC", head_metrics.get("test_auc", np.nan)))
            df.at[idx, "All AUC"] = head_metrics.get("All AUC", head_metrics.get("all_auc", np.nan))
            df.at[idx, "ECE"] = np.nan
            df.at[idx, "Brier"] = np.nan
            # Add any extra metrics (F1, Recall, etc.)
            for metric_name, metric_value in head_metrics.items():
                if " F1 " in metric_name or " Recall " in metric_name or " Precision " in metric_name or " Support " in metric_name:
                    if metric_name not in df.columns:
                        df[metric_name] = np.nan
                    df.at[idx, metric_name] = metric_value
        elif preserve_row_metrics and cached_head_metrics:
            # Progress rows remain authoritative for model/head selection, but
            # the exact matching durable head cache may contain supplementary
            # class metrics that completed_runs_metrics.csv does not persist.
            row_mcc = pd.to_numeric(pd.Series([row.get("Valid MCC")]), errors="coerce").iloc[0]
            cache_mcc = pd.to_numeric(
                pd.Series([
                    cached_head_metrics.get(
                        "Valid MCC", cached_head_metrics.get("valid_mcc")
                    )
                ]),
                errors="coerce",
            ).iloc[0]
            same_winner = (
                pd.notna(row_mcc)
                and pd.notna(cache_mcc)
                and abs(float(row_mcc) - float(cache_mcc)) <= 1e-9
            )
            if same_winner:
                for metric_name, metric_value in cached_head_metrics.items():
                    if (
                        " F1 " in metric_name
                        or " Recall " in metric_name
                        or " Precision " in metric_name
                        or " Support " in metric_name
                    ):
                        if metric_name not in df.columns:
                            df[metric_name] = np.nan
                        df.at[idx, metric_name] = metric_value
        elif not preserve_row_metrics:
            # Fallback to log summary metrics
            split_metrics = get_split_mcc_metrics(log_path)
            if split_metrics:
                df.at[idx, "Train MCC"] = split_metrics.get("train_mcc", np.nan)
                df.at[idx, "Valid MCC"] = split_metrics.get("valid_mcc", np.nan)
                df.at[idx, "Test MCC"] = split_metrics.get("test_mcc", np.nan)
                df.at[idx, "Train AUC"] = split_metrics.get("train_auc", np.nan)
                df.at[idx, "Valid AUC"] = split_metrics.get("valid_auc", np.nan)
                df.at[idx, "Test AUC"] = split_metrics.get("test_auc", np.nan)
                for metric_name, metric_value in split_metrics.items():
                    if " F1 " in metric_name or " Recall " in metric_name or " Precision " in metric_name or " Support " in metric_name:
                        if metric_name not in df.columns:
                            df[metric_name] = np.nan
                        df.at[idx, metric_name] = metric_value

        calibration_metrics = get_calibration_metrics(log_path, split=calibration_split)
        if calibration_metrics and not calibration_metrics.get("error"):
            df.at[idx, "ECE"] = calibration_metrics.get("ece", np.nan)
            df.at[idx, "Brier"] = calibration_metrics.get("brier", np.nan)

    if "Valid MCC" in df.columns and "MCC" in df.columns:
        df["Valid MCC"] = pd.to_numeric(df["Valid MCC"], errors="coerce").fillna(
            pd.to_numeric(df["MCC"], errors="coerce")
        )

    valid_sort = pd.to_numeric(df.get("Valid MCC"), errors="coerce")
    mcc_sort = pd.to_numeric(df.get("MCC"), errors="coerce")

    df = df.assign(
        _valid_sort=valid_sort.fillna(float("-inf")),
        _mcc_sort=mcc_sort.fillna(float("-inf")),
    )

    df = df.sort_values(
        ["_valid_sort", "_mcc_sort"],
        ascending=[False, False],
    ).reset_index(drop=True)

    df = df.drop(columns=["_valid_sort", "_mcc_sort"], errors="ignore")
    if "Registry Rank" in df.columns and pd.to_numeric(df["Registry Rank"], errors="coerce").notna().any():
        df["#"] = df["Registry Rank"]
        missing_rank = pd.to_numeric(df["#"], errors="coerce").isna()
        if missing_rank.any():
            used_ranks = pd.to_numeric(df.loc[~missing_rank, "#"], errors="coerce").dropna()
            next_rank = int(used_ranks.max()) + 1 if not used_ranks.empty else 1
            fill_values = range(next_rank, next_rank + int(missing_rank.sum()))
            df.loc[missing_rank, "#"] = list(fill_values)
    else:
        df["#"] = range(1, len(df) + 1)
    df = assign_stable_model_ids(df)

    return df


def _order_model_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Valid MCC is the ranking criterion (cv=3, same as Optuna sweep).
    # Test MCC is displayed but never used for ranking.
    metric_cols = [
        "Accuracy", "MCC",
        "Train MCC", "Valid MCC", "Test MCC",
        "Train AUC", "Valid AUC", "Test AUC",
        "ECE", "Brier",
    ]
    per_class_cols = [
        c for c in df.columns
        if " F1 " in c or " Recall " in c or " Precision " in c or " Support " in c
    ]
    if "Task" in df.columns:
        df = df.copy()
        labels = df["Task"].apply(lambda task: ", ".join(labels_for_task(task)))
        df["N Classes"] = df["Task"].apply(lambda task: len(labels_for_task(task)))
        df["Labels"] = labels

    ordered_cols = []
    if "#" in df.columns:
        ordered_cols.append("#")

    df = ensure_calibration_alias_columns(df)

    preferred_non_metric = [
        "Model ID", "Registry ID", "Artifact ID", "exp ID", "Trial", "Variant", "Task", "N Classes", "Labels", "Model Name", "Support", "Repeat", "Inference Train Samples", "NSize", "FGSM", "Prototypes", "NPos", "NNeg",
        "DLoss", "Dist_Fct", "Classif_Loss", "N_Calibration", "Normalize",
        "N_Neighbors", "Proto_Strat", "Proto_Comp",
        "train_datasets", "valid_dataset", "test_dataset",
        "Source", "Log Path",
    ]

    ordered_cols += [c for c in preferred_non_metric if c in df.columns and c not in ordered_cols]
    ordered_cols += [c for c in metric_cols if c in df.columns and c not in ordered_cols]
    ordered_cols += [c for c in sorted(per_class_cols) if c not in ordered_cols]
    ordered_cols += [c for c in df.columns if c not in ordered_cols]

    return df[ordered_cols]


def _split_combo_key_from_row(row) -> str:
    return split_combo_key_from_row(row)


def _canonical_dataset_path(dataset_path: str) -> str:
    return canonical_dataset_path(dataset_path)


def _filter_models_df_by_sidebar_split(
    models_df: pd.DataFrame,
    *,
    include_split: bool = True,
    include_dataset: bool = True,
) -> pd.DataFrame:
    if models_df is None or models_df.empty:
        return models_df

    df = models_df.copy()
    
    # Filter by dataset path if selected in sidebar
    selected_dataset_segment = (
        st.session_state.get("sidebar_dataset_last_key") if include_dataset else None
    )
    if selected_dataset_segment and "Dataset" in df.columns:
        selected_dataset_key = _canonical_dataset_path(selected_dataset_segment)
        df = df[df["Dataset"].astype(str).map(_canonical_dataset_path) == selected_dataset_key]
    
    # Filter by data source if selected in sidebar
    use_log_tree = "Log Tree" in st.session_state.get("sidebar_data_source_toggle", "")
    if use_log_tree:
        # Include all sources (database, log tree, manifest)
        pass
    else:
        # Only include database and manifest (done jobs only)
        if "Source" in df.columns:
            df = df[df["Source"].astype(str) != "logs/best_models"]
    
    # Filter by split combo if selected in sidebar. Quick Model Selection can
    # disable this while rebuilding the list of available split choices.
    selected_split_key = st.session_state.get("sidebar_split_combo_key") if include_split else None
    if selected_split_key:
        df["_split_combo_key"] = df.apply(_split_combo_key_from_row, axis=1)
        df = df[df["_split_combo_key"] == str(selected_split_key)].drop(columns=["_split_combo_key"])
    
    return df.reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def _load_best_models_table_unfiltered(
    _cursor,
    task: Optional[str] = None,
    calibration_split: str = "valid",
    enrich_metrics: bool = False,
) -> pd.DataFrame:
    """Build the expensive task table once and reuse it across UI reruns.

    Streamlit ignores underscore-prefixed arguments when hashing, so the live
    database cursor can safely be used on cache misses.  Task and calibration
    split remain part of the cache key.  Mutating workflows explicitly clear
    this cache through ``clear_leaderboard_data_caches``.
    """
    rows, use_db_rank = _query_best_models(_cursor)
    df = _models_dataframe_from_rows(rows, use_db_rank)
    df = _merge_db_and_log_tree_models(df, task=task)
    if df.empty:
        return df

    df = attach_task_column(df)
    df = filter_models_df_by_task(df, task)
    if df.empty:
        return df
    df = _overlay_completed_head_metrics(df, task)
    if "Task" in df.columns:
        keep_mask = df.apply(
            lambda row: _model_artifact_matches_task(
                _first_value(row.get("Artifact Log Path"), row.get("Log Path"), row.get("Best Model Dir"), default=""),
                row.get("Task"),
            ),
            axis=1,
        )
        df = df[keep_mask].copy()
    if df.empty:
        return df

    df = _attach_metrics(df, calibration_split=calibration_split, enrich_metrics=enrich_metrics)
    df = attach_inference_train_sample_count(df)
    df = _order_model_columns(df)
    return df


def load_best_models_table(
    cursor,
    task: Optional[str] = None,
    calibration_split: str = "valid",
    include_sidebar_split: bool = True,
    include_sidebar_dataset: bool = True,
) -> pd.DataFrame:
    """Return the cached task table with inexpensive session filters applied."""
    df = _load_best_models_table_unfiltered(
        cursor,
        task=task,
        calibration_split=calibration_split,
        enrich_metrics=bool(st.session_state.get("leaderboard_enrich_all_metrics", False)),
    )
    if df is None or df.empty:
        return df
    return _filter_models_df_by_sidebar_split(
        df.copy(),
        include_split=include_sidebar_split,
        include_dataset=include_sidebar_dataset,
    )


def _update_model_number_map(df: pd.DataFrame) -> None:
    model_number_map = {}

    for _, row in df.iterrows():
        rd = row.to_dict()
        selection_key = _make_model_selection_key(rd)
        model_number_map[selection_key] = rd.get("#", "?")

    st.session_state["model_number_map"] = model_number_map
    st.session_state["best_models_table"] = df.copy()


# -------------------------------------------------
# Prototype/PCA computation
# -------------------------------------------------

def compute_best_proto_mcc_for_args(
    _args,
    strategy: str,
    min_components: int = 1,
    max_components: int = 5,
    random_state: int = 1,
):
    """Compute the best validation MCC for a prototype strategy."""
    model, _, prototypes, _, _, data, unique_labels, unique_batches, _ = load_model_and_prototypes(_args)

    from otitenet.train.train_triplet_new import TrainAE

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
    train._batch_encoder = LabelEncoder().fit(np.asarray(unique_batches))
    train.epoch = 1
    train.model = model
    train.params = {"n_neighbors": int(getattr(_args, "n_neighbors", 1))}
    train.set_arcloss()

    lists, traces = get_empty_traces()

    loaders = get_images_loaders(
        data=data,
        random_recs=getattr(_args, "random_recs", 0),
        weighted_sampler=0,
        is_transform=0,
        samples_weights=None,
        epoch=1,
        unique_labels=unique_labels,
        triplet_dloss=getattr(_args, "dloss", "triplet"),
        bs=getattr(_args, "bs", 32),
        prototypes_to_use=getattr(_args, "prototypes_to_use", "class"),
        prototypes=prototypes,
        size=getattr(_args, "new_size", 64),
        normalize=getattr(_args, "normalize", "no"),
        batch_encoder=train._batch_encoder,
    )

    with torch.no_grad():
        _, lists, _ = train.loop("train", None, 0, loaders["train"], lists, traces)
        _, lists, _ = train.loop("valid", None, 0, loaders["valid"], lists, traces)

    train_encs = np.concatenate(lists["train"]["encoded_values"])
    train_cats = np.concatenate(lists["train"]["cats"])
    valid_encs = np.concatenate(lists["valid"]["encoded_values"])
    valid_cats = np.concatenate(lists["valid"]["cats"])

    best_mcc = None
    best_n_components = None
    best_n_prototypes = 0
    per_components = []

    for n_components in range(min_components, max_components + 1):
        proto_dict = compute_prototypes_by_strategy(
            train_encs,
            train_cats,
            strategy,
            n_components,
            random_state,
        )
        proto_vecs, proto_labels = flatten_prototype_dict(proto_dict)

        if len(proto_vecs) == 0:
            continue

        dists = np.linalg.norm(valid_encs[:, None, :] - proto_vecs[None, :, :], axis=2)
        proto_preds = proto_labels[np.argmin(dists, axis=1)]
        proto_mcc = float(MCC(valid_cats, proto_preds))

        per_components.append(
            {
                "n_components": n_components,
                "mcc": proto_mcc,
                "n_prototypes": len(proto_vecs),
            }
        )

        if best_mcc is None or proto_mcc > best_mcc:
            best_mcc = proto_mcc
            best_n_components = n_components
            best_n_prototypes = len(proto_vecs)

    return {
        "best_mcc": best_mcc,
        "best_n_components": best_n_components,
        "n_prototypes": best_n_prototypes,
        "per_components": per_components,
    }


def compute_pca_for_args(_args, proto_strategies=None, proto_components=1):
    """Compute PCA with prototypes for one or multiple strategies."""
    if proto_strategies is None:
        proto_strategies = ["mean"]
    elif isinstance(proto_strategies, str):
        proto_strategies = [proto_strategies]

    model, _, prototypes, _, _, data, unique_labels, unique_batches, _ = load_model_and_prototypes(_args)

    from otitenet.train.train_triplet_new import TrainAE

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
    train._batch_encoder = LabelEncoder().fit(np.asarray(unique_batches))
    train.epoch = 1
    train.model = model
    train.params = {"n_neighbors": int(getattr(_args, "n_neighbors", 1))}
    train.set_arcloss()

    lists, traces = get_empty_traces()

    loaders = get_images_loaders(
        data=data,
        random_recs=getattr(_args, "random_recs", 0),
        weighted_sampler=0,
        is_transform=0,
        samples_weights=None,
        epoch=1,
        unique_labels=unique_labels,
        triplet_dloss=getattr(_args, "dloss", "triplet"),
        bs=getattr(_args, "bs", 32),
        prototypes_to_use=getattr(_args, "prototypes_to_use", "class"),
        prototypes=prototypes,
        size=getattr(_args, "new_size", 64),
        normalize=getattr(_args, "normalize", "no"),
        batch_encoder=train._batch_encoder,
    )

    with torch.no_grad():
        for group in ["train", "valid", "test", "calibration"]:
            if group not in loaders:
                continue
            try:
                _, lists, _ = train.loop(group, None, 0, loaders[group], lists, traces)
            except Exception:
                if group in {"train", "valid"}:
                    raise

    encs = []
    cats = []
    datasets = []
    splits = []

    for grp in ["train", "valid", "test", "calibration"]:
        if lists.get(grp, {}).get("encoded_values"):
            grp_encs = np.concatenate(lists[grp]["encoded_values"])
            grp_cats = np.concatenate(lists[grp]["cats"])
            encs.append(grp_encs)
            cats.append(grp_cats)

            try:
                grp_datasets = np.concatenate(lists[grp]["domains"]).astype(str)
            except Exception:
                grp_datasets = np.array([grp] * len(grp_cats), dtype=str)
            datasets.append(grp_datasets)
            splits.append(np.array([grp] * len(grp_cats), dtype=str))

    if not encs:
        raise RuntimeError("No embeddings available to plot.")

    all_encs = np.concatenate(encs)
    all_cats = np.concatenate(cats)
    all_datasets = np.concatenate(datasets) if datasets else np.array(["unknown"] * len(all_cats), dtype=str)
    all_splits = np.concatenate(splits) if splits else np.array(["unknown"] * len(all_cats), dtype=str)

    n_comp = min(3, all_encs.shape[1])
    pca = PCA(n_components=n_comp)
    encs_pca = pca.fit_transform(all_encs)
    explained = pca.explained_variance_ratio_ * 100.0

    n_strategies = len(proto_strategies)
    fig, axes = plt.subplots(1, n_strategies, figsize=(6 * n_strategies, 5))

    if n_strategies == 1:
        axes = [axes]

    strategy_markers = {"mean": "X", "kmeans": "*", "gmm": "P"}
    strategy_sizes = {"mean": 300, "kmeans": 500, "gmm": 400}
    split_markers = {
        "train": "o",
        "valid": "^",
        "test": "s",
        "calibration": "D",
    }
    split_sizes = {
        "train": 24,
        "valid": 32,
        "test": 32,
        "calibration": 58,
    }
    dataset_values = sorted(pd.unique(pd.Series(all_datasets).astype(str)))
    dataset_cmap = plt.get_cmap("tab20", max(1, len(dataset_values)))
    dataset_colors = {
        dataset: dataset_cmap(idx % dataset_cmap.N)
        for idx, dataset in enumerate(dataset_values)
    }

    for ax_idx, proto_strategy in enumerate(proto_strategies):
        ax = axes[ax_idx]

        proto_dict = compute_prototypes_by_strategy(
            all_encs,
            all_cats,
            proto_strategy,
            proto_components,
            random_state=1,
        )

        proto_arr = None
        proto_colors = None

        if proto_dict:
            proto_list = []
            proto_colors = []

            for cls_id in sorted(proto_dict.keys()):
                for proto_vec, _comp_idx in proto_dict[cls_id]:
                    proto_list.append(proto_vec)
                    proto_colors.append(cls_id)

            if proto_list:
                proto_arr = np.stack(proto_list)
                proto_colors = np.array(proto_colors)

        proto_pca = pca.transform(proto_arr) if proto_arr is not None else None

        for dataset in dataset_values:
            dataset_mask = all_datasets.astype(str) == str(dataset)
            for split, marker in split_markers.items():
                mask = dataset_mask & (all_splits == split)
                if not np.any(mask):
                    continue
                is_calibration = split == "calibration"
                ax.scatter(
                    encs_pca[mask, 0],
                    encs_pca[mask, 1],
                    marker=marker,
                    color=dataset_colors[dataset],
                    alpha=0.82 if is_calibration else 0.52,
                    s=split_sizes.get(split, 28),
                    edgecolors="black" if is_calibration else "none",
                    linewidths=1.1 if is_calibration else 0.0,
                    zorder=4 if is_calibration else 2,
                )

        if proto_pca is not None:
            marker = strategy_markers.get(proto_strategy, "*")
            marker_size = strategy_sizes.get(proto_strategy, 500)

            ax.scatter(
                proto_pca[:, 0],
                proto_pca[:, 1],
                marker=marker,
                c=proto_colors,
                cmap="tab20",
                s=marker_size,
                edgecolors="black",
                linewidths=1.5,
                zorder=5,
            )

            ax.set_title(
                f"{proto_strategy.upper()}\n"
                f"({len(proto_pca)} prototypes total, {proto_components} per class)"
            )
        else:
            ax.set_title(f"{proto_strategy.upper()}\n({proto_components} per class)")

        ax.set_xlabel(f"PC1 ({explained[0]:.1f}%)")
        if n_comp > 1:
            ax.set_ylabel(f"PC2 ({explained[1]:.1f}%)")
        ax.grid(True, alpha=0.3)

    dataset_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=dataset_colors[dataset],
            markeredgecolor="none",
            markersize=7,
            label=get_short_dataset_names(str(dataset)),
        )
        for dataset in dataset_values
    ]
    split_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="None",
            color="black",
            markerfacecolor="white",
            markeredgecolor="black" if split == "calibration" else "none",
            markersize=8 if split == "calibration" else 7,
            label=split,
        )
        for split, marker in split_markers.items()
        if np.any(all_splits == split)
    ]
    dataset_legend = None
    if dataset_handles:
        dataset_legend = axes[0].legend(handles=dataset_handles, title="Dataset", loc="upper left", fontsize=8, title_fontsize=9)
    if split_handles:
        if dataset_legend is not None and axes[0] is axes[-1]:
            axes[0].add_artist(dataset_legend)
        axes[-1].legend(handles=split_handles, title="Split", loc="upper right", fontsize=8, title_fontsize=9)

    fig.suptitle("PCA with Prototypes (dataset color, split shape, calibration outlined)", fontsize=14, y=1.02)
    plt.tight_layout()

    fig_bytes = io.BytesIO()
    fig.savefig(fig_bytes, format="png", dpi=100, bbox_inches="tight")
    fig_bytes.seek(0)
    plt.close(fig)

    return fig_bytes.getvalue()


# -------------------------------------------------
# Rendering sections
# -------------------------------------------------

def _normalized_variant_value(value: Any) -> str:
    """Normalize persisted scalar hyperparameters without dropping numeric zero."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower()


def _render_repeated_wide_comparison(summary: pd.DataFrame) -> None:
    """Render the familiar one-row-per-fraction comparison using repeat means."""
    rows = []
    mcc = summary[summary.get("selection_metric", "").astype(str).str.lower().eq("mcc")].copy()
    for fraction, frame in mcc.groupby("fraction", sort=True):
        row = {"fraction": fraction}
        for architecture, label in (("siamese", "Siamese"), ("cnn_mlp", "CNN/MLP"), ("cnn_mlp_vanilla", "CNN/MLP vanilla"), ("cnn_head", "CNN/head")):
            match = frame[frame["architecture"].eq(architecture)]
            if architecture == "cnn_mlp_vanilla":
                direct = frame[frame["architecture"].eq("cnn_mlp_vanilla")].copy()
                if not direct.empty:
                    # These rows were created from authoritative trial metadata
                    # in _merge_live_trial_aggregates and are already filtered.
                    match = direct
                else:
                    base = frame[frame["architecture"].eq("cnn_mlp")].copy()

                    def _vanilla(item):
                        try:
                            params = json.loads(item.get("hparams", "{}") or "{}")
                        except (TypeError, json.JSONDecodeError):
                            params = {}
                        dloss = _normalized_variant_value(
                            params.get("dloss", item.get("dloss", item.get("DLoss", "")))
                        )
                        fgsm = _normalized_variant_value(
                            params.get("fgsm", item.get("fgsm", item.get("FGSM", "")))
                        )
                        domain_display = _normalized_variant_value(
                            item.get("domain adaptation", item.get("CNN/MLP domain adaptation", ""))
                        )
                        if not dloss and domain_display in {"none", "no"}:
                            dloss = "no"
                        # Older aggregate CSVs omit FGSM. For an explicitly
                        # non-adapted CNN/MLP row, omitted FGSM means default 0.
                        return dloss in {"no", "none"} and fgsm in {"0", "0.0", "false", "no"}

                    match = base[base.apply(_vanilla, axis=1)]
            if match.empty:
                row[label] = np.nan
                row[f"{label} mean"] = np.nan
                row[f"{label} sample SD"] = np.nan
                row[f"{label} array"] = "[]"
                row[f"{label} head"] = ""
                continue
            item = match.sort_values("valid_mcc_mean", ascending=False).iloc[0]
            try:
                params = json.loads(item.get("hparams", "{}") or "{}")
            except (TypeError, json.JSONDecodeError):
                params = {}
            if not isinstance(params, dict):
                params = {}
            domain_loss = str(params.get("dloss", "") or "")
            domain_labels = {
                "no": "None",
                "dann": "DANN (gradient reversal)",
                "inversetriplet": "Inverse triplet",
            }
            row[f"{label} test mean"] = item.get("test_mcc_mean", np.nan)
            row[f"{label} test sample SD"] = item.get("test_mcc_std", np.nan)
            row[f"{label} test array"] = item.get("test_mcc_scores", "[]")
            row[label] = item.get("valid_mcc_mean")
            row[f"{label} mean"] = item.get("valid_mcc_mean")
            row[f"{label} sample SD"] = item.get("valid_mcc_std")
            row[f"{label} array"] = item.get("valid_mcc_scores", "[]")
            row[f"{label} head"] = item.get("head", "")
            row[f"{label} trial"] = item.get("trial_index", "")
            row[f"{label} backbone"] = params.get("model_name", "")
            row[f"{label} variant"] = params.get("variant", "")
            row[f"{label} domain adaptation"] = domain_labels.get(domain_loss.lower(), domain_loss)
            row[f"{label} domain weight"] = params.get("gamma", "") if domain_loss.lower() not in {"", "no"} else ""
            row[f"{label} classification loss"] = params.get("classif_loss", "")
            row[f"{label} normalization"] = params.get("normalize", "")
            row[f"{label} n_aug"] = params.get("n_aug", "")
        rows.append(row)
    if rows:
        st.markdown("#### Fresh models and retrained heads — five-repeat mean comparison")
        st.caption(
            "One row per calibration fraction. Every architecture cell comes from one shared "
            "Optuna trial evaluated on complete R1–R5 repeats; SD, arrays, domain adaptation, "
            "and training provenance are shown for auditability. Main scores are validation; test columns use the same selected trial."
        )
        st.dataframe(_arrow_safe_dataframe(pd.DataFrame(rows)), use_container_width=True, hide_index=True)


def _parse_hparams_dict(row: pd.Series | Dict[str, Any]) -> Dict[str, Any]:
    raw = row.get("hparams", "{}") if hasattr(row, "get") else "{}"
    if isinstance(raw, dict):
        return dict(raw)
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _is_plain_cnn_transfer_baseline(row: pd.Series | Dict[str, Any]) -> bool:
    """Strict baseline: transfer CNN + CE, with no FGSM/domain adaptation."""
    params = _parse_hparams_dict(row)
    architecture = _normalized_variant_value(row.get("architecture", ""))
    variant = _normalized_variant_value(params.get("variant", row.get("variant", "")))
    classif_loss = _normalized_variant_value(
        params.get("classif_loss", row.get("classif_loss", row.get("Classif_Loss", "")))
    )
    dloss = _normalized_variant_value(
        params.get("dloss", row.get("dloss", row.get("DLoss", "")))
    )
    fgsm = _normalized_variant_value(
        params.get("fgsm", row.get("fgsm", row.get("FGSM", "")))
    )
    return (
        architecture in {"cnn_mlp", "cnn_mlp_vanilla"}
        and variant in {"cnn_transfer", ""}
        and classif_loss in {"ce", "cross_entropy", "cross-entropy"}
        and dloss in {"", "no", "none"}
        and fgsm in {"", "0", "0.0", "false", "no"}
    )


def _comparison_method_label(row: pd.Series | Dict[str, Any]) -> str:
    params = _parse_hparams_dict(row)
    architecture = _normalized_variant_value(row.get("architecture", ""))
    variant = str(params.get("variant", "") or "").strip()
    loss = str(params.get("classif_loss", "") or "").strip()
    dloss = str(params.get("dloss", "") or "").strip()
    fgsm = _normalized_variant_value(params.get("fgsm", ""))
    bits = []
    if architecture:
        bits.append({"cnn_mlp": "CNN", "cnn_mlp_vanilla": "CNN", "siamese": "Siamese", "cnn_head": "CNN/head"}.get(architecture, architecture))
    if variant:
        bits.append(variant)
    if loss:
        bits.append(loss)
    if dloss and dloss.lower() not in {"no", "none"}:
        bits.append(dloss)
    if fgsm not in {"", "0", "0.0", "false", "no"}:
        bits.append("FGSM")
    return " · ".join(_unique_preserve_order(bits)) or "Other method"


def _render_cnn_transfer_vs_rest(summary: pd.DataFrame) -> None:
    """Compare the plain transfer-CNN baseline with the best alternative at each support fraction."""
    if summary is None or summary.empty:
        return
    work = summary.copy()
    selection = work.get("selection_metric", pd.Series("mcc", index=work.index)).astype(str).str.lower()
    work = work[selection.eq("mcc")].copy()
    if work.empty or "fraction" not in work.columns:
        return

    work["_valid"] = pd.to_numeric(work.get("valid_mcc_mean"), errors="coerce")
    work["_test"] = pd.to_numeric(
        work.get("test_mcc_mean", work.get("mcc_mean", pd.Series(np.nan, index=work.index))),
        errors="coerce",
    )
    work["_baseline"] = work.apply(_is_plain_cnn_transfer_baseline, axis=1)

    rows = []
    plot_rows = []
    fraction_order = {token: idx for idx, token in enumerate(_FRESH_FRACTIONS)}
    fractions = sorted(work["fraction"].dropna().astype(str).unique(), key=lambda x: fraction_order.get(x, 999))
    for fraction in fractions:
        frame = work[work["fraction"].astype(str).eq(fraction)].copy()
        baseline = frame[frame["_baseline"] & frame["_valid"].notna()].sort_values("_valid", ascending=False)
        others = frame[~frame["_baseline"] & frame["_valid"].notna()].sort_values("_valid", ascending=False)
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        other = others.iloc[0] if not others.empty else None
        support_label = (
            f"{float(fraction.replace('p', '.')) * 100:g}%"
            if re.fullmatch(r"0(?:p\d+)?", fraction) else fraction
        )
        other_valid = float(other["_valid"]) if other is not None and pd.notna(other["_valid"]) else np.nan
        other_test = float(other["_test"]) if other is not None and pd.notna(other["_test"]) else np.nan
        base_valid = float(base["_valid"]) if pd.notna(base["_valid"]) else np.nan
        base_test = float(base["_test"]) if pd.notna(base["_test"]) else np.nan
        rows.append({
            "Support": support_label,
            "CNN transfer baseline": "CNN transfer · CE · no FGSM · no domain adaptation",
            "Baseline validation MCC": base_valid,
            "Baseline test MCC": base_test,
            "Best other method": _comparison_method_label(other) if other is not None else "—",
            "Other validation MCC": other_valid,
            "Other test MCC": other_test,
            "Validation Δ vs baseline": other_valid - base_valid if pd.notna(other_valid) and pd.notna(base_valid) else np.nan,
            "Test Δ vs baseline": other_test - base_test if pd.notna(other_test) and pd.notna(base_test) else np.nan,
        })
        plot_rows.append({"Support": support_label, "CNN transfer": base_valid, "Best other": other_valid})

    if not rows:
        return

    st.markdown("### CNN transfer baseline vs all other methods")
    st.caption(
        "Each support fraction is evaluated separately. The baseline is strictly transfer CNN + CE with FGSM off and no domain adaptation. "
        "The comparison method is selected independently within that fraction by validation MCC; test MCC is only reported afterward for the same selected method."
    )
    st.dataframe(_arrow_safe_dataframe(pd.DataFrame(rows)), use_container_width=True, hide_index=True)

    plot_df = pd.DataFrame(plot_rows).set_index("Support")
    if not plot_df.empty:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Validation MCC by support fraction**")
            st.bar_chart(plot_df[["CNN transfer", "Best other"]])
        with c2:
            test_df = pd.DataFrame(rows).set_index("Support")[["Baseline test MCC", "Other test MCC"]]
            test_df = test_df.rename(columns={"Baseline test MCC": "CNN transfer", "Other test MCC": "Best other"})
            st.markdown("**Test MCC of the validation-selected methods**")
            st.bar_chart(test_df)

    st.markdown("#### Fraction-by-fraction two-column view")
    for row in rows:
        st.markdown(f"**Support {row['Support']}**")
        left, right = st.columns(2)
        with left:
            st.markdown("**CNN transfer baseline**")
            st.metric("Validation MCC", _safe_metric(row["Baseline validation MCC"], 3))
            st.metric("Test MCC", _safe_metric(row["Baseline test MCC"], 3))
        with right:
            st.markdown("**Best of the rest**")
            st.caption(str(row["Best other method"]))
            st.metric("Validation MCC", _safe_metric(row["Other validation MCC"], 3), delta=_safe_metric(row["Validation Δ vs baseline"], 3))
            st.metric("Test MCC", _safe_metric(row["Other test MCC"], 3), delta=_safe_metric(row["Test Δ vs baseline"], 3))


def _merge_live_trial_aggregates(summary: pd.DataFrame, task: Optional[str]) -> pd.DataFrame:
    """Add complete active-scenario trial means before the launcher closes the scenario."""
    live = _live_repeat_progress_for_task(task)
    if live.empty or "event" not in live or "completed_scores" not in live:
        return summary
    rows = []
    for (tag, trial), frame in live[live["event"].astype(str).eq("trial_aggregate")].groupby(["run_tag", "trial_index"]):
        item = frame.iloc[-1]
        try:
            scores = json.loads(item.get("completed_scores", "[]"))
        except (TypeError, json.JSONDecodeError):
            scores = []
        if len(scores) != 5:
            continue
        match = re.search(r"_P(0p\d+)", str(tag))
        if not match:
            continue
        phase = "cnn_mlp" if "CNN_MLP" in str(tag) else "siamese" if "SIAMESE" in str(tag) else None
        if phase:
            raw_hparams = item.get("hparams", "{}")
            try:
                parsed_hparams = json.loads(raw_hparams) if isinstance(raw_hparams, str) else dict(raw_hparams or {})
            except (TypeError, ValueError, json.JSONDecodeError):
                parsed_hparams = {}
            stable_keys = {
                "model_name", "variant", "lr", "wd", "optimizer_type", "label_smoothing",
                "classif_loss", "dloss", "gamma", "dist_fct", "dmargin", "fgsm",
                "epsilon", "normalize", "n_aug", "bs", "new_size",
            }
            stable_hparams = {key: value for key, value in parsed_hparams.items() if key in stable_keys}
            aggregate_row = {
                "architecture": phase, "fraction": match.group(1), "selection_metric": "mcc",
                "valid_mcc_mean": float(np.mean(scores)), "valid_mcc_std": float(np.std(scores, ddof=1)),
                "valid_mcc_scores": json.dumps(scores), "head": "",
                "trial_index": int(float(trial)), "hparams": json.dumps(stable_hparams, sort_keys=True),
            }
            rows.append(aggregate_row)
            # Preserve the best no-domain-adaptation/no-FGSM stream separately;
            # broad CNN/MLP deduplication may otherwise discard it when a DANN
            # trial has the highest overall mean.
            if phase == "cnn_mlp":
                dloss = _normalized_variant_value(parsed_hparams.get("dloss", ""))
                fgsm = _normalized_variant_value(parsed_hparams.get("fgsm", ""))
                if dloss in {"no", "none"} and fgsm in {"0", "0.0", "false", "no"}:
                    vanilla_row = dict(aggregate_row)
                    vanilla_row["architecture"] = "cnn_mlp_vanilla"
                    rows.append(vanilla_row)
    if not rows:
        return summary
    live_df = pd.DataFrame(rows).sort_values("valid_mcc_mean", ascending=False).drop_duplicates(
        ["architecture", "fraction", "selection_metric"]
    )
    keys = ["architecture", "fraction", "selection_metric"]
    return pd.concat([summary, live_df[~live_df.set_index(keys).index.isin(summary.set_index(keys).index)]], ignore_index=True, sort=False)


def _audited_comparisons_for_task(task):
    # Share the exact same expensive ledger parse used by sidebar ranking.
    from otitenet.app.services.repeat_recommendations import _collect_comparisons_cached
    return _collect_comparisons_cached(str(Path.cwd()), str(task))


def _render_fresh_score_comparison_table(
    models_df: pd.DataFrame, task: Optional[str] = None
) -> None:
    """Render MCC/AUC winners and their companion binary validation metrics."""
    st.subheader("Fresh models and retrained heads")

    from otitenet.app.components.experiment_comparison import render_experiment_comparison
    candidates, rejected = _audited_comparisons_for_task(task)
    if not candidates.empty:
        render_experiment_comparison(candidates, rejected)
        return

    # Repeated holdouts must be selected within each repeat and then summarized;
    # selecting one global best run would leak split luck into the result.  The
    # collector's task-scoped output is therefore the primary table for these
    # experiments, including while a long launch is still partially complete.
    repeated_summary, _ = _repeated_holdout_summary_for_task(task)
    if not repeated_summary.empty:
        comparison_summary = _merge_live_trial_aggregates(repeated_summary, task)
        _render_repeated_wide_comparison(comparison_summary)
        _render_cnn_transfer_vs_rest(comparison_summary)
        _render_repeated_holdout_summary(task, models_df=models_df)
        return
    if task and ("holdout" in str(task).lower() or "meta-hpo" in str(task).lower()):
        st.warning(
            "The repeated-holdout aggregate is not available yet. The legacy comparison "
            "table is disabled here because it reports a best individual repeat rather than "
            "the required five-repeat mean."
        )
        return

    metric_specs = [
        ("MCC", "Valid MCC", "cnn_mlp_best_mcc", "Valid MCC"),
        ("AUC", "Valid AUC", None, "Valid AUC"),
        (
            "Sensitivity—best AUC",
            "Valid Recall NotNormal",
            None,
            "Valid AUC",
        ),
        (
            "Specificity—best AUC",
            "Valid Recall Normal",
            None,
            "Valid AUC",
        ),
        (
            "Sensitivity—best MCC",
            "Valid Recall NotNormal",
            "cnn_mlp_valid_sensitivity",
            "Valid MCC",
        ),
        (
            "Specificity—best MCC",
            "Valid Recall Normal",
            "cnn_mlp_valid_specificity",
            "Valid MCC",
        ),
    ]
    comparison_tables = {
        label: _fresh_metric_comparison_table(
            models_df,
            model_metric,
            cnn_mlp_metric,
            selection_metric=selection_metric,
            task=task,
        )
        for label, model_metric, cnn_mlp_metric, selection_metric in metric_specs
    }
    if comparison_tables["MCC"].empty:
        st.info("Fresh-model comparison data were not found yet.")
        return

    st.caption(
        "Validation metrics. The MCC views report the model selected by highest validation MCC; "
        "the AUC views report the model selected by highest validation AUC within each "
        "fraction/architecture cell. Sensitivity and specificity are reported for those selected "
        "models and are never selection criteria. Validation and test datasets must both be `inference`. "
        "`inference train images` is the exact number of inference-set images added "
        "to training (`0p0` = 0); source IDs identify the winning run and make "
        "cross-fraction provenance auditable. "
        "`Siamese` and `CNN/head` come from the app's Top Models / saved-head metrics. "
        "For a Siamese run without retrained-head metadata, the original inference "
        "head is shown and `n_aug` is `0`. "
        "`CNN/MLP` comes from the fresh-run CSV where MLP was the original head. "
        "A model is CNN when `Classif_Loss=ce` and `Dist_Fct=none`; all other rows are Siamese. "
        "For the binary views, `NotNormal` is positive: sensitivity is the true-positive rate "
        "(`1 - false-negative rate`) and specificity is the true-negative rate "
        "(`1 - false-positive rate`). A blank value means that metric was not saved; in particular, "
        "the original CNN/MLP artifacts saved hard predictions but not probabilities, so an AUC-selected "
        "CNN/MLP winner and its companion metrics cannot be reconstructed reliably."
    )
    tabs = st.tabs([label for label, _, _, _ in metric_specs])
    for tab, (label, _, _, _) in zip(tabs, metric_specs):
        with tab:
            st.dataframe(
                _arrow_safe_dataframe(comparison_tables[label]),
                use_container_width=True,
                hide_index=True,
            )


def _load_fresh_score_comparison_models(cursor, task: Optional[str]) -> pd.DataFrame:
    """Load every fraction candidate for one task, ignoring sidebar path filters."""
    return load_best_models_table(
        cursor,
        task=task,
        calibration_split="valid",
        include_sidebar_split=False,
        include_sidebar_dataset=False,
    )


@st.cache_data(show_spinner=False)
def _repeated_holdout_summary_for_task(task: Optional[str]) -> Tuple[pd.DataFrame, Optional[Path]]:
    """Load the newest task-matched repeated-holdout aggregate, if available."""
    if not task:
        return pd.DataFrame(), None
    candidates: List[Tuple[float, Path]] = []
    task_contexts: List[Tuple[float, Path]] = []
    for context_path in Path("paper_outputs").glob("*/run_*/run_context.json"):
        try:
            context = json.loads(context_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if str(context.get("task", "")) != str(task):
            continue
        if int(context.get("n_repeats", 0) or 0) > 1 and context.get("fractions"):
            task_contexts.append((context_path.stat().st_mtime, context_path))
        experiment_root = context_path.parents[1]
        for directory in (experiment_root / "final_results", experiment_root / "partial_audit"):
            summary_path = directory / "summary_scores.csv"
            if summary_path.exists():
                candidates.append((summary_path.stat().st_mtime, summary_path))
    if not candidates:
        # Do not fall through to the legacy single-best-repeat table while a
        # repeated-holdout task is still running. Return planned cells so the
        # UI shows coverage as pending and keeps aggregate metrics blank.
        if task_contexts:
            _, context_path = max(task_contexts)
            try:
                payload = json.loads(context_path.read_text())
            except (OSError, json.JSONDecodeError):
                return pd.DataFrame(), context_path
            phase_map = {"siamese": "siamese", "cnn_mlp": "cnn_mlp"}
            contract = {
                "expected_repeats": int(payload.get("n_repeats", 0) or 0),
                "fractions": [str(value) for value in payload.get("fractions", [])],
                "architectures": [
                    phase_map.get(str(value).lower(), str(value).lower())
                    for value in payload.get("phase_order", [])
                ],
            }
            rows = []
            missing = json.dumps(list(range(1, contract["expected_repeats"] + 1)))
            for architecture in contract["architectures"]:
                for fraction in contract["fractions"]:
                    for selection_metric in ("mcc", "auc"):
                        rows.append({
                            "architecture": architecture,
                            "fraction": fraction,
                            "selection_metric": selection_metric,
                            "n_repeats": 0,
                            "expected_repeats": contract["expected_repeats"],
                            "completed_repeat_ids": "[]",
                            "missing_repeat_ids": missing,
                            "head": "Pending",
                            "head_by_repeat": "{}",
                            "head_n_aug_by_repeat": "{}",
                            "source_by_repeat": "{}",
                            "hparams": "{}",
                            "hparams_by_repeat": "{}",
                            "inference_train_images": "[]",
                        })
            return pd.DataFrame(rows), context_path
        return pd.DataFrame(), None
    path = max(candidates)[1]
    try:
        return pd.read_csv(path), path
    except Exception:
        return pd.DataFrame(), path


@st.cache_data(show_spinner=False)
def _live_repeat_progress_for_task(task: Optional[str]) -> pd.DataFrame:
    # Load live repeat/trial events written by the training entrypoints.
    if not task:
        return pd.DataFrame()
    root = Path("logs") / "progresses" / str(task) / "csv"
    if not root.is_dir():
        return pd.DataFrame()
    frames = []
    for progress_path in sorted(root.glob("*_repeat_progress.csv"), key=lambda p: p.stat().st_mtime):
        try:
            frame = pd.read_csv(progress_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if not frame.empty:
            frame["progress_file"] = str(progress_path)
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def _repeated_holdout_contract(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        return {"expected_repeats": 0, "fractions": [], "architectures": []}
    if path.name == "run_context.json":
        contexts = [path]
    else:
        experiment_root = path.parent.parent
        contexts = sorted(experiment_root.glob("run_*/run_context.json"))
    for context_path in reversed(contexts):
        try:
            payload = json.loads(context_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        phase_map = {"siamese": "siamese", "cnn_mlp": "cnn_mlp"}
        return {
            "expected_repeats": int(payload.get("n_repeats", 0) or 0),
            "fractions": [str(value) for value in payload.get("fractions", [])],
            "architectures": [
                phase_map.get(str(value).lower(), str(value).lower())
                for value in payload.get("phase_order", [])
            ],
        }
    return {"expected_repeats": 0, "fractions": [], "architectures": []}


def _with_planned_repeated_holdout_cells(
    summary: pd.DataFrame, path: Optional[Path]
) -> Tuple[pd.DataFrame, int]:
    """Add pending planned cells so absent architectures are visible."""
    contract = _repeated_holdout_contract(path)
    expected = int(contract.get("expected_repeats", 0) or 0)
    if expected <= 0 and "expected_repeats" in summary:
        values = pd.to_numeric(summary["expected_repeats"], errors="coerce").dropna()
        expected = int(values.max()) if not values.empty else 0
    if expected <= 0 and "n_repeats" in summary:
        values = pd.to_numeric(summary["n_repeats"], errors="coerce").dropna()
        expected = int(values.max()) if not values.empty else 0

    architectures = list(contract.get("architectures", []))
    architectures.extend(summary.get("architecture", pd.Series(dtype=object)).dropna().astype(str).tolist())
    architectures = _unique_preserve_order(architectures)
    fractions = list(contract.get("fractions", []))
    fractions.extend(summary.get("fraction", pd.Series(dtype=object)).dropna().astype(str).tolist())
    fractions = _unique_preserve_order(fractions)
    selections = summary.get("selection_metric", pd.Series(["mcc", "auc"])).dropna().astype(str).tolist()
    selections = _unique_preserve_order(selections or ["mcc", "auc"])
    if not architectures or not fractions:
        return summary.copy(), expected

    planned = pd.DataFrame(
        [
            {"architecture": architecture, "fraction": fraction, "selection_metric": selection}
            for architecture in architectures
            for fraction in fractions
            for selection in selections
        ]
    )
    merged = planned.merge(
        summary,
        on=["architecture", "fraction", "selection_metric"],
        how="left",
    )
    merged["n_repeats"] = pd.to_numeric(merged.get("n_repeats"), errors="coerce").fillna(0).astype(int)
    if "expected_repeats" not in merged:
        merged["expected_repeats"] = expected
    else:
        merged["expected_repeats"] = pd.to_numeric(
            merged["expected_repeats"], errors="coerce"
        ).fillna(expected).astype(int)
    merged["expected_repeats"] = merged["expected_repeats"].where(
        merged["expected_repeats"].gt(0), expected
    )
    pending_defaults = {
        "completed_repeat_ids": "[]",
        "missing_repeat_ids": json.dumps(list(range(1, expected + 1))),
        "head": "Pending",
        "head_by_repeat": "{}",
        "head_n_aug_by_repeat": "{}",
        "source_by_repeat": "{}",
        "inference_train_images": "[]",
        "hparams": "{}",
        "hparams_by_repeat": "{}",
    }
    for column, default in pending_defaults.items():
        if column not in merged:
            merged[column] = default
        else:
            merged[column] = merged[column].where(merged[column].notna(), default)
    return merged, expected


def _support_token_for_model_row(row: pd.Series) -> Optional[str]:
    value = support_fraction_from_model_row(row)
    if value is None or not np.isfinite(value):
        return None
    lookup = {0.0: "0p0", 0.02: "0p02", 0.05: "0p05", 0.1: "0p1", 0.25: "0p25", 0.5: "0p5"}
    for fraction, token in lookup.items():
        if abs(float(value) - fraction) < 1e-9:
            return token
    return str(float(value)).replace(".", "p")


def _saved_head_repeated_holdout_summary(
    models_df: pd.DataFrame, expected_repeats: int, *, saved_only: bool = True
) -> pd.DataFrame:
    """Aggregate saved/recalculated heads after validation-only selection per repeat."""
    candidates = _saved_head_model_rows(models_df) if saved_only else models_df.copy()
    if candidates.empty:
        return pd.DataFrame()
    candidates = candidates.copy()
    candidates["_fraction"] = candidates.apply(_support_token_for_model_row, axis=1)
    candidates["_repeat"] = candidates.apply(repeat_from_model_row, axis=1)
    candidates["_fold"] = candidates.apply(fold_from_model_row, axis=1)
    candidates["_architecture"] = candidates.apply(
        lambda row: (
            # ``classif_loss=ce`` and ``dist_fct=none`` identifies a
            # CNN-style classifier, but does not by itself identify the
            # separate CNN/MLP experiment.  Siamese runs can have the same
            # loss settings while retaining KNN (or another) as their head.
            # Only an actual MLP head belongs to the CNN/MLP architecture.
            "cnn_mlp" if _is_cnn_model_row(row) and _is_mlp_head_row(row)
            else ("cnn_head" if _is_cnn_model_row(row) else "siamese")
        ),
        axis=1,
    )
    candidates = candidates[
        candidates["_fraction"].notna()
        & pd.to_numeric(candidates["_repeat"], errors="coerce").notna()
        & pd.to_numeric(candidates["_fold"], errors="coerce").notna()
    ].copy()
    if candidates.empty:
        return pd.DataFrame()
    candidates["_repeat"] = pd.to_numeric(candidates["_repeat"], errors="coerce").astype(int)
    candidates["_fold"] = pd.to_numeric(candidates["_fold"], errors="coerce").astype(int)

    selected_rows: List[Dict[str, Any]] = []
    metric_columns = {
        "mcc": ("Valid MCC", "Test MCC"),
        "auc": ("Valid AUC", "Test AUC"),
    }
    for selection_name, (selection_column, _) in metric_columns.items():
        if selection_column not in candidates:
            continue
        for (architecture, fraction, repeat, fold), frame in candidates.groupby(
            ["_architecture", "_fraction", "_repeat", "_fold"], sort=True
        ):
            winner = _best_row_by_metric(frame, selection_column)
            if winner is None:
                continue
            selected_rows.append({
                "architecture": architecture,
                "fraction": fraction,
                "selection_metric": selection_name,
                "repeat": int(repeat),
                "fold": int(fold),
                "n_calibration": _first_value(
                    winner.get("Inference Train Samples"),
                    winner.get("N_Calibration"),
                    winner.get("n_calibration"),
                ),
                "head": _first_value(
                    winner.get("Head"), winner.get("Head Config"),
                    top_models_head_label(winner.to_dict(), argparse.Namespace()),
                    default="",
                ),
                "head_n_aug": _first_value(winner.get("Head N Aug"), winner.get("N Aug"), default=0),
                "source": _source_run_id(winner),
                "valid_mcc": pd.to_numeric(
                    pd.Series([winner.get("Valid MCC")]), errors="coerce"
                ).iloc[0],
                "valid_auc": pd.to_numeric(
                    pd.Series([winner.get("Valid AUC")]), errors="coerce"
                ).iloc[0],
                "valid_sensitivity": pd.to_numeric(
                    pd.Series([winner.get("Valid Recall NotNormal")]), errors="coerce"
                ).iloc[0],
                "valid_specificity": pd.to_numeric(
                    pd.Series([winner.get("Valid Recall Normal")]), errors="coerce"
                ).iloc[0],
                "mcc": pd.to_numeric(pd.Series([winner.get("Test MCC")]), errors="coerce").iloc[0],
                "auc": pd.to_numeric(pd.Series([winner.get("Test AUC")]), errors="coerce").iloc[0],
                "sensitivity": pd.to_numeric(
                    pd.Series([winner.get("Test Recall NotNormal")]), errors="coerce"
                ).iloc[0],
                "specificity": pd.to_numeric(
                    pd.Series([winner.get("Test Recall Normal")]), errors="coerce"
                ).iloc[0],
            })
    selected = pd.DataFrame(selected_rows)
    if selected.empty:
        return selected

    rows: List[Dict[str, Any]] = []
    for keys, frame in selected.groupby(
        ["architecture", "fraction", "selection_metric"], sort=True
    ):
        ordered = frame.sort_values("repeat")
        repeat_ids = ordered["repeat"].astype(int).tolist()
        repeat_ids = sorted(set(repeat_ids))
        expected = int(expected_repeats or max(repeat_ids, default=0))
        # A reconstructed result is eligible only when every planned repeat
        # is present.  Partial rows (for example R1/R2 with R3-R5 missing)
        # must not appear as competitors or be mistaken for completed output.
        if expected <= 0 or len(ordered) != expected or repeat_ids != list(range(1, expected + 1)):
            continue
        required_columns = [
            f"{split}_{metric}"
            for split in ("valid", "test")
            for metric in ("mcc", "auc", "sensitivity", "specificity")
        ]
        if any(
            column not in ordered
            or pd.to_numeric(ordered[column], errors="coerce").notna().sum() != expected
            for column in required_columns
        ):
            continue
        row: Dict[str, Any] = {
            "architecture": keys[0],
            "fraction": keys[1],
            "selection_metric": keys[2],
            "n_repeats": len(set(repeat_ids)),
            "expected_repeats": expected,
            "completed_repeat_ids": json.dumps(repeat_ids),
            "missing_repeat_ids": json.dumps(
                [repeat for repeat in range(1, expected + 1) if repeat not in repeat_ids]
            ),
            "inference_train_images": json.dumps(
                pd.to_numeric(ordered["n_calibration"], errors="coerce").dropna().astype(int).tolist()
            ),
            "head": ordered["head"].iloc[0] if ordered["head"].nunique() == 1 else "Mixed",
            "n_fold_evaluations": int(len(ordered)),
            "fold_ids": json.dumps(
                [f"R{int(item.repeat)}F{int(item.fold)}" for item in ordered.itertuples(index=False)]
            ),
            "head_by_fold": json.dumps(
                {
                    f"R{int(item.repeat)}F{int(item.fold)}": str(item.head)
                    for item in ordered.itertuples(index=False)
                },
                sort_keys=True,
            ),
            "source_by_fold": json.dumps(
                {
                    f"R{int(item.repeat)}F{int(item.fold)}": str(item.source)
                    for item in ordered.itertuples(index=False)
                },
                sort_keys=True,
            ),
        }
        repeat_heads = ordered.groupby("repeat")["head"].agg(
            lambda values: " | ".join(sorted(set(map(str, values))))
        )
        repeat_n_aug = ordered.groupby("repeat")["head_n_aug"].agg(
            lambda values: " | ".join(sorted(set(str(int(float(value or 0))) for value in values)))
        )
        repeat_sources = ordered.groupby("repeat")["source"].agg(
            lambda values: " | ".join(sorted(set(map(str, values))))
        )
        row["head_by_repeat"] = json.dumps(
            {f"R{int(repeat)}": value for repeat, value in repeat_heads.items()}, sort_keys=True
        )
        row["head_n_aug_by_repeat"] = json.dumps(
            {f"R{int(repeat)}": value for repeat, value in repeat_n_aug.items()}, sort_keys=True
        )
        row["source_by_repeat"] = json.dumps(
            {f"R{int(repeat)}": value for repeat, value in repeat_sources.items()}, sort_keys=True
        )
        for metric in ("mcc", "auc", "sensitivity", "specificity"):
            for split_prefix, source_column in (
                ("valid", f"valid_{metric}"),
                ("test", metric),
            ):
                fold_values = pd.to_numeric(
                    ordered[source_column], errors="coerce"
                ).dropna().astype(float).tolist()
                row[f"{split_prefix}_{metric}_fold_scores"] = json.dumps(fold_values)
                row[f"{split_prefix}_{metric}_fold_mean"] = (
                    float(np.mean(fold_values)) if fold_values else np.nan
                )
                row[f"{split_prefix}_{metric}_fold_std"] = (
                    float(np.std(fold_values, ddof=1)) if len(fold_values) > 1 else np.nan
                )
                repeat_values = pd.to_numeric(
                    ordered.groupby("repeat")[source_column].mean(), errors="coerce"
                ).dropna().astype(float).tolist()
                row[f"{split_prefix}_{metric}_scores"] = json.dumps(repeat_values)
                row[f"{split_prefix}_{metric}_mean"] = (
                    float(np.mean(repeat_values)) if repeat_values else np.nan
                )
                row[f"{split_prefix}_{metric}_std"] = (
                    float(np.std(repeat_values, ddof=1)) if len(repeat_values) > 1 else np.nan
                )
        rows.append(row)
    return pd.DataFrame(rows)


def _repeated_holdout_display(summary: pd.DataFrame, *, final_only: bool = True) -> pd.DataFrame:
    metric_labels = {
        "mcc": "MCC",
        "auc": "AUC",
        "sensitivity": "Sensitivity",
        "specificity": "Specificity",
    }
    architecture = summary.get("architecture", pd.Series(index=summary.index, dtype=object))
    architecture = architecture.astype(str).replace({
        "siamese": "Siamese",
        "cnn_mlp": "CNN/MLP",
        "cnn_head": "CNN/head",
    })
    selection = summary.get("selection_metric", pd.Series(index=summary.index, dtype=object))
    selection = selection.astype(str).str.upper()
    support = summary.get("fraction", pd.Series(index=summary.index, dtype=object))
    support = support.astype(str).map(
        lambda value: f"{float(value.replace('p', '.')) * 100:g}%"
        if re.fullmatch(r"0(?:p\d+)?", value) else value
    )
    completed = pd.to_numeric(summary.get("n_repeats"), errors="coerce").fillna(0).astype(int)
    expected = pd.to_numeric(summary.get("expected_repeats"), errors="coerce").fillna(completed).astype(int)
    is_complete = expected.gt(0) & completed.ge(expected)
    missing = summary.get("missing_repeat_ids", pd.Series([""] * len(summary), index=summary.index))
    output = pd.DataFrame({
        "Architecture": architecture,
        "Support": support,
        "Selected by": selection,
        "Repeat coverage": [f"{done}/{planned}" for done, planned in zip(completed, expected)],
        "Status": np.where(is_complete, "Complete", "Partial / pending"),
        "Missing repeats": missing,
        "Fold evaluations": pd.to_numeric(
            summary.get("n_fold_evaluations", completed), errors="coerce"
        ).fillna(0).astype(int),
        "Fold IDs": summary.get("fold_ids", pd.Series("[]", index=summary.index)),
        "Head": summary.get("head"),
        "Head by repeat": summary.get("head_by_repeat"),
        "Head by fold": summary.get("head_by_fold"),
        "Head n_aug by repeat": summary.get("head_n_aug_by_repeat"),
        "Source by repeat": summary.get("source_by_repeat"),
        "Source by fold": summary.get("source_by_fold"),
        "HParams": summary.get("hparams", pd.Series("{}", index=summary.index)),
        "HParams by repeat": summary.get("hparams_by_repeat", pd.Series("{}", index=summary.index)),
        "Inference train images": summary.get("inference_train_images"),
    })
    for metric, label in metric_labels.items():
        for split_prefix, split_label in (("valid", "Validation"), ("test", "Test")):
            # Older summary files exposed test metrics without a test_ prefix.
            mean_column = f"{split_prefix}_{metric}_mean"
            std_column = f"{split_prefix}_{metric}_std"
            scores_column = f"{split_prefix}_{metric}_scores"
            if split_prefix == "test":
                mean_column = mean_column if mean_column in summary else f"{metric}_mean"
                std_column = std_column if std_column in summary else f"{metric}_std"
                scores_column = scores_column if scores_column in summary else f"{metric}_scores"
            mean = pd.to_numeric(
                summary.get(mean_column, pd.Series(np.nan, index=summary.index)),
                errors="coerce",
            )
            std = pd.to_numeric(
                summary.get(std_column, pd.Series(np.nan, index=summary.index)),
                errors="coerce",
            )
            output[f"{split_label} {label} mean"] = mean
            output[f"{split_label} {label} sample SD"] = std
            output[f"{split_label} {label} array"] = summary.get(
                scores_column, pd.Series("[]", index=summary.index)
            )
            fold_mean = pd.to_numeric(
                summary.get(
                    f"{split_prefix}_{metric}_fold_mean",
                    pd.Series(np.nan, index=summary.index),
                ),
                errors="coerce",
            )
            fold_std = pd.to_numeric(
                summary.get(
                    f"{split_prefix}_{metric}_fold_std",
                    pd.Series(np.nan, index=summary.index),
                ),
                errors="coerce",
            )
            output[f"{split_label} {label} fold mean"] = fold_mean
            output[f"{split_label} {label} fold sample SD"] = fold_std
            output[f"{split_label} {label} fold array"] = summary.get(
                f"{split_prefix}_{metric}_fold_scores",
                pd.Series("[]", index=summary.index),
            )
    return output


def _render_repeated_holdout_summary(
    task: Optional[str], models_df: Optional[pd.DataFrame] = None
) -> None:
    live_progress = _live_repeat_progress_for_task(task)
    if not live_progress.empty:
        st.subheader("Live repeated-holdout progress")
        live_columns = [
            "timestamp", "run_tag", "event", "trial_index", "total_trials",
            "repeat_index", "repeat_seed", "repeat_score", "completed_mean",
            "completed_scores", "hparams", "run_dir",
        ]
        live_columns = [column for column in live_columns if column in live_progress.columns]
        aggregate_progress = live_progress[
            live_progress["event"].astype(str).eq("trial_aggregate")
        ].copy()
        repeat_events = live_progress[
            live_progress["event"].astype(str).eq("repeat_completed")
        ].copy()
        completed_trials = (
            int(aggregate_progress["trial_index"].nunique())
            if "trial_index" in aggregate_progress
            else 0
        )
        partial_trials = (
            int(repeat_events["trial_index"].nunique()) - completed_trials
            if "trial_index" in repeat_events
            else 0
        )
        st.caption(
            f"Showing {completed_trials} trial(s) with all 5/5 repeats completed"
            + (f"; {max(0, partial_trials)} trial(s) still partial." if partial_trials else ".")
            + " Partial trials are excluded from this table."
        )
        live_view = aggregate_progress[live_columns].copy()
        if live_view.empty:
            st.info("No complete five-repeat trials yet.")
        else:
            st.dataframe(
                _arrow_safe_dataframe(live_view.tail(100)),
                use_container_width=True,
                hide_index=True,
            )

    summary, path = _repeated_holdout_summary_for_task(task)
    if summary.empty:
        if task and "holdout" in task.lower():
            st.info(
                "Repeated-holdout mean, sample SD, and score arrays will appear here "
                "as task-matched repeat summaries become available. Legacy/global CSV "
                "scores are intentionally not mixed into this task."
            )
        return
    summary, expected_repeats = _with_planned_repeated_holdout_cells(summary, path)
    # Reconstruct completed fresh-run winners directly from task-scoped rows
    # when the launcher has not yet written summary_scores.csv.
    fresh_live = _saved_head_repeated_holdout_summary(
        models_df if models_df is not None else pd.DataFrame(),
        expected_repeats,
        saved_only=False,
    )
    if not fresh_live.empty:
        _keys = ["architecture", "fraction", "selection_metric"]
        summary = pd.concat([
            summary[~summary.set_index(_keys).index.isin(fresh_live.set_index(_keys).index)],
            fresh_live,
        ], ignore_index=True, sort=False)
    output = _repeated_holdout_display(summary)
    st.subheader("Aggregate summary")
    st.dataframe(_arrow_safe_dataframe(output), use_container_width=True, hide_index=True)
    graph_rows = summary.copy()
    if not graph_rows.empty:
        graph_rows["Condition"] = (
            graph_rows["architecture"].astype(str)
            + " | " + graph_rows["fraction"].astype(str)
            + " | " + graph_rows["selection_metric"].astype(str).str.upper()
        )
        graph_columns = [
            column for column in ("valid_mcc_mean", "test_mcc_mean", "valid_auc_mean", "test_auc_mean")
            if column in graph_rows
        ]
        if graph_columns:
            st.subheader("Aggregate graphs")
            chart = graph_rows.set_index("Condition")[graph_columns].apply(pd.to_numeric, errors="coerce")
            st.bar_chart(chart)
    saved_heads = _saved_head_repeated_holdout_summary(
        models_df if models_df is not None else pd.DataFrame(), expected_repeats
    )
    st.caption(
        "Repeated patient-grouped holdout test metrics. Models are selected independently "
        "inside each fold using validation only; fold arrays expose every held-out evaluation, "
        "while repeat arrays summarize the fold-pooled training procedure. Mean and sample SD "
        "are reported for both levels. Mean/SD values are shown for every completed repeat and update incrementally; rows remain marked partial until all repeats finish. "
        f"Source: `{path}`"
    )
    if saved_heads.empty:
        return
    fresh_tab, saved_tab = st.tabs(["Original fresh-run heads", "Saved / recalculated heads"])
    with fresh_tab:
        st.caption("Metrics reconstructed from the prediction artifacts written by each fresh run.")
        st.dataframe(_arrow_safe_dataframe(output), use_container_width=True, hide_index=True)
    with saved_tab:
        st.caption(
            "Live task registry after classifier-head recalculation. Within every architecture × "
            "Support × repeat × fold cell, the winner is selected using validation only; the "
            "displayed arrays and mean/SD are test metrics from those selected heads."
        )
        st.dataframe(
            _arrow_safe_dataframe(_repeated_holdout_display(saved_heads)),
            use_container_width=True,
            hide_index=True,
        )


def _render_top_models_table(models_df: pd.DataFrame, args) -> None:
    st.write("**Top Models (all registry rows):**")
    st.markdown("**Table:** Top Models")

    models_df = ensure_calibration_alias_columns(models_df)
    display_columns = [
        col for col in models_df.columns
        if col not in {"Log Path", "N_Neighbors", "n_cal", "n_calibration"}
    ]

    display_df = models_df[display_columns].copy()
    display_df["Head"] = models_df.apply(
        lambda r: top_models_head_label(r.to_dict(), args),
        axis=1,
    )
    # Add short name columns for datasets if present
    for col in ["train_datasets", "valid_dataset", "test_dataset", "Train Datasets", "Valid Dataset", "Test Dataset"]:
        if col in display_df.columns:
            short_col = f"Short {col.replace('_', ' ').title()}"
            display_df[short_col] = display_df[col].apply(get_short_dataset_names)

    cols_now = list(display_df.columns)
    if "Head" in cols_now:
        cols_now.remove("Head")
        insert_at = cols_now.index("Normalize") + 1 if "Normalize" in cols_now else min(12, len(cols_now))
        cols_now.insert(insert_at, "Head")
        display_df = display_df[cols_now]

    st.dataframe(_arrow_safe_dataframe(display_df), use_container_width=True)


def _prediction_csv_candidates(row_dict: Dict[str, Any], split: str) -> List[str]:
    candidates: List[str] = []
    for key in ["Artifact Log Path", "Best Model Dir", "Log Path", "Source Run Path"]:
        path = _clean_str(row_dict.get(key))
        if not path:
            continue
        if os.path.isfile(path):
            path = os.path.dirname(path)
        candidates.append(os.path.join(path, f"{split}_predictions.csv"))
        parent = path
        for _ in range(3):
            parent = os.path.dirname(parent)
            if not parent or parent == ".":
                break
            candidates.append(os.path.join(parent, f"{split}_predictions.csv"))
    return _unique_preserve_order(candidates)


def _load_prediction_csv_for_row(row_dict: Dict[str, Any], split: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    for path in _prediction_csv_candidates(row_dict, split):
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if not df.empty:
            return df, path
    return None, None


def _validation_threshold_decision_for_row(
    row,
    confidence_threshold,
    vote_threshold_pct,
    require_both_thresholds,
):
    try:
        confidence_value = float(row.get("Confidence"))
    except Exception:
        confidence_value = np.nan
    try:
        ensemble_vote_pct = float(row.get("Ensemble Raw Vote %"))
    except Exception:
        ensemble_vote_pct = np.nan

    selected_prediction = row.get("Prediction")
    ensemble_prediction = row.get("Ensemble Raw Prediction", "Unknown")
    selected_passes = pd.notna(confidence_value) and confidence_value >= float(confidence_threshold)
    ensemble_passes = pd.notna(ensemble_vote_pct) and ensemble_vote_pct >= float(vote_threshold_pct)

    if require_both_thresholds:
        return selected_prediction if selected_passes and ensemble_passes else "Unknown"
    if selected_passes:
        return selected_prediction
    return ensemble_prediction if ensemble_passes and str(ensemble_prediction or "").strip() else "Unknown"


def _threshold_metric_value(eval_df: pd.DataFrame, metric_name: str) -> float:
    kept_df = eval_df[~eval_df["_Decision"].astype(str).str.lower().isin(["", "unknown", "na", "nan", "none"])].copy()
    if metric_name == "Coverage":
        return float(len(kept_df) / len(eval_df)) if len(eval_df) else np.nan
    if metric_name.endswith("kept"):
        if kept_df.empty:
            return np.nan
        if metric_name.startswith("ACC"):
            return float(np.mean([
                labels_match(pred, truth)
                for pred, truth in zip(kept_df["_Decision"], kept_df["Ground Truth"])
            ]))
        try:
            return float(matthews_corrcoef(
                kept_df["Ground Truth"].astype(str).str.lower().values,
                kept_df["_Decision"].astype(str).str.lower().values,
            ))
        except Exception:
            return np.nan

    pred = eval_df["_Decision"].astype(str).str.lower().replace({"unknown": "__unknown__"})
    truth = eval_df["Ground Truth"].astype(str).str.lower()
    if metric_name.startswith("ACC"):
        return float(accuracy_score(truth.values, pred.values))
    try:
        return float(matthews_corrcoef(truth.values, pred.values))
    except Exception:
        return np.nan


def _threshold_metric_from_arrays(decisions: np.ndarray, truth: np.ndarray, metric_name: str) -> float:
    decision_text = pd.Series(decisions).fillna("").astype(str).str.strip().str.lower().to_numpy()
    truth_text = pd.Series(truth).fillna("").astype(str).str.strip().str.lower().to_numpy()
    kept = ~np.isin(decision_text, ["", "unknown", "na", "nan", "none"])
    if metric_name == "Coverage":
        return float(np.mean(kept)) if len(kept) else np.nan
    if metric_name.endswith("kept"):
        if not np.any(kept):
            return np.nan
        if metric_name.startswith("ACC"):
            return float(np.mean([
                labels_match(pred, actual)
                for pred, actual in zip(decision_text[kept], truth_text[kept])
            ]))
        try:
            return float(matthews_corrcoef(truth_text[kept], decision_text[kept]))
        except Exception:
            return np.nan

    scored_decisions = np.where(kept, decision_text, "__unknown__")
    if metric_name.startswith("ACC"):
        return float(np.mean([
            labels_match(pred, actual)
            for pred, actual in zip(scored_decisions, truth_text)
        ]))
    try:
        return float(matthews_corrcoef(truth_text, scored_decisions))
    except Exception:
        return np.nan


def _compute_threshold_heat_arrays(
    decision_df: pd.DataFrame,
    metric_name: str,
    coverage_metric_name: str,
    require_both_thresholds: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    conf_values = np.round(np.linspace(0.0, 1.0, 21), 2)
    vote_values = np.arange(0.0, 101.0, 5.0)
    heat = np.full((len(vote_values), len(conf_values)), np.nan, dtype=float)
    coverage_metric_heat = np.full((len(vote_values), len(conf_values)), np.nan, dtype=float)
    coverage_heat = np.full((len(vote_values), len(conf_values)), np.nan, dtype=float)

    valid_truth = ~decision_df["Ground Truth"].astype(str).str.lower().isin(["", "unknown", "na", "nan", "none"])
    base_df = decision_df[valid_truth].copy()
    if base_df.empty:
        return conf_values, vote_values, heat, coverage_metric_heat, coverage_heat

    truth = base_df["Ground Truth"].astype(str).to_numpy()
    selected_pred = base_df["Prediction"].fillna("").astype(str).to_numpy()
    ensemble_pred = base_df["Ensemble Raw Prediction"].fillna("").astype(str).to_numpy()
    ensemble_has_prediction = ~np.isin(
        pd.Series(ensemble_pred).str.strip().str.lower().to_numpy(),
        ["", "unknown", "na", "nan", "none"],
    )
    confidence = pd.to_numeric(base_df["Confidence"], errors="coerce").to_numpy(dtype=float)
    ensemble_vote = pd.to_numeric(base_df["Ensemble Raw Vote %"], errors="coerce").to_numpy(dtype=float)

    for y_idx, vote_threshold in enumerate(vote_values):
        ensemble_passes = np.isfinite(ensemble_vote) & (ensemble_vote >= float(vote_threshold))
        for x_idx, confidence_threshold in enumerate(conf_values):
            selected_passes = np.isfinite(confidence) & (confidence >= float(confidence_threshold))
            if require_both_thresholds:
                decisions = np.where(selected_passes & ensemble_passes, selected_pred, "Unknown")
            else:
                decisions = np.where(
                    selected_passes,
                    selected_pred,
                    np.where(ensemble_passes & ensemble_has_prediction, ensemble_pred, "Unknown"),
                )
            heat[y_idx, x_idx] = _threshold_metric_from_arrays(decisions, truth, metric_name)
            coverage_metric_heat[y_idx, x_idx] = _threshold_metric_from_arrays(decisions, truth, coverage_metric_name)
            coverage_heat[y_idx, x_idx] = _threshold_metric_from_arrays(decisions, truth, "Coverage")

    return conf_values, vote_values, heat, coverage_metric_heat, coverage_heat


def _render_coverage_threshold_plot(
    conf_values,
    vote_values,
    metric_heat,
    coverage_heat,
    metric_name: str,
    title_prefix: str,
    x_label: str,
) -> None:
    x_grid, y_grid = np.meshgrid(conf_values, vote_values)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(
        metric_heat,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[
            float(np.min(conf_values)),
            float(np.max(conf_values)),
            float(np.min(vote_values)),
            float(np.max(vote_values)),
        ],
        interpolation="nearest",
    )
    finite_metric = metric_heat[np.isfinite(metric_heat)]
    if finite_metric.size:
        im.set_clim(float(np.nanmin(finite_metric)), float(np.nanmax(finite_metric)))
    finite_coverage = coverage_heat[np.isfinite(coverage_heat)]
    if finite_coverage.size:
        levels = [
            level for level in [0.25, 0.50, 0.75, 0.90]
            if finite_coverage.min() <= level <= finite_coverage.max()
        ]
        if levels:
            contours = ax.contour(x_grid, y_grid, coverage_heat, levels=levels, colors="black", linewidths=1.1)
            ax.clabel(contours, inline=True, fontsize=8, fmt=lambda value: f"{100.0 * value:.0f}%")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Top-N validation ensemble vote threshold (%)")
    ax.set_title(f"{title_prefix}: {metric_name} heatmap with coverage contours")
    fig.colorbar(im, ax=ax, label=metric_name)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _prediction_frame_for_thresholds(pred_df: pd.DataFrame, model_key: str) -> pd.DataFrame:
    if pred_df is None or pred_df.empty or "label" not in pred_df.columns:
        return pd.DataFrame()

    prob_cols = [c for c in pred_df.columns if str(c).startswith("probs_")]
    if not prob_cols:
        return pd.DataFrame()

    probs = pred_df[prob_cols].apply(pd.to_numeric, errors="coerce")
    if probs.empty:
        return pd.DataFrame()

    labels = [str(c)[len("probs_"):] for c in prob_cols]
    best_idx = probs.to_numpy(dtype=float).argmax(axis=1)
    confidence = probs.max(axis=1)
    pred_from_probs = pd.Series([labels[i] for i in best_idx], index=pred_df.index)
    prediction = pred_df["pred"] if "pred" in pred_df.columns else pred_from_probs
    if "name" in pred_df.columns:
        sample_key = pred_df["name"].astype(str)
    else:
        sample_key = pd.Series([str(i) for i in range(len(pred_df))], index=pred_df.index)

    return pd.DataFrame(
        {
            "_sample_key": sample_key.astype(str),
            "Ground Truth": pred_df["label"].astype(str),
            f"Prediction {model_key}": prediction.astype(str),
            f"Confidence {model_key}": pd.to_numeric(confidence, errors="coerce"),
        }
    )


def _build_validation_threshold_frame(model_rows: pd.DataFrame, selected_idx: int, max_models: int) -> pd.DataFrame:
    if model_rows is None or model_rows.empty:
        return pd.DataFrame()

    selected_idx = max(0, min(int(selected_idx), len(model_rows) - 1))
    rows = model_rows.head(int(max_models)).copy().reset_index(drop=True)
    if selected_idx >= len(rows):
        selected_idx = 0

    frames = []
    model_keys = []
    for idx, row in rows.iterrows():
        pred_df, _path = _load_prediction_csv_for_row(row.to_dict(), "valid")
        frame = _prediction_frame_for_thresholds(pred_df, f"m{idx}")
        if frame.empty:
            continue
        frames.append(frame)
        model_keys.append(f"m{idx}")

    if not frames or f"m{selected_idx}" not in model_keys:
        return pd.DataFrame()

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(
            frame.drop(columns=["Ground Truth"], errors="ignore"),
            on="_sample_key",
            how="inner",
        )
    if merged.empty:
        return pd.DataFrame()

    selected_key = f"m{selected_idx}"
    prediction_cols = [f"Prediction {key}" for key in model_keys if f"Prediction {key}" in merged.columns]
    if not prediction_cols:
        return pd.DataFrame()

    ensemble_predictions = []
    ensemble_votes = []
    for _, row in merged.iterrows():
        votes = [
            _clean_str(row.get(col))
            for col in prediction_cols
            if _clean_str(row.get(col)) and _clean_str(row.get(col)).lower() != "error"
        ]
        if not votes:
            ensemble_predictions.append("Unknown")
            ensemble_votes.append(np.nan)
            continue
        counts = pd.Series(votes).value_counts()
        winner = str(counts.index[0])
        ensemble_predictions.append(winner)
        ensemble_votes.append(100.0 * float(counts.iloc[0]) / float(len(votes)))

    return pd.DataFrame(
        {
            "Ground Truth": merged["Ground Truth"],
            "Prediction": merged[f"Prediction {selected_key}"],
            "Confidence": merged[f"Confidence {selected_key}"],
            "Ensemble Raw Prediction": ensemble_predictions,
            "Ensemble Raw Vote %": ensemble_votes,
        }
    )


def _render_threshold_heatmap_from_decisions(
    decision_df: pd.DataFrame,
    page_key: str,
    require_both_thresholds: bool,
    metric_name: str,
    coverage_metric_name: str,
) -> None:
    if decision_df is None or decision_df.empty:
        st.info("No validation predictions available for threshold heatmap.")
        return

    conf_values, vote_values, heat, coverage_metric_heat, coverage_heat = _compute_threshold_heat_arrays(
        decision_df,
        metric_name=metric_name,
        coverage_metric_name=coverage_metric_name,
        require_both_thresholds=require_both_thresholds,
    )
    if np.all(np.isnan(heat)):
        st.info("No validation labels available for threshold heatmap.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heat, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(conf_values))[::2])
    ax.set_xticklabels([f"{v:.1f}" for v in conf_values[::2]])
    ax.set_yticks(np.arange(len(vote_values))[::2])
    ax.set_yticklabels([f"{v:.0f}" for v in vote_values[::2]])
    ax.set_xlabel("Selected model validation confidence threshold")
    ax.set_ylabel("Top-N validation ensemble vote threshold (%)")
    ax.set_title(metric_name)
    fig.colorbar(im, ax=ax, label=metric_name)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    _render_coverage_threshold_plot(
        conf_values,
        vote_values,
        coverage_metric_heat,
        coverage_heat,
        coverage_metric_name,
        "Coverage-aware validation threshold plot",
        x_label="Selected model validation confidence threshold",
    )


def render_validation_threshold_heatmap(models_df: pd.DataFrame, page_key: str = "leaderboard") -> None:
    if models_df is None or models_df.empty:
        return

    with st.expander("Threshold Sensitivity Heatmap (validation)", expanded=False):
        max_default = min(5, len(models_df))
        metric_options = ["ACC kept", "ACC unknown=wrong", "Coverage", "MCC kept", "MCC unknown=wrong"]
        coverage_metric_options = ["ACC kept", "MCC kept", "ACC unknown=wrong", "MCC unknown=wrong"]

        with st.form(key=_k(page_key, "validation_threshold_form")):
            max_models = st.number_input(
                "Validation Top-N models",
                min_value=1,
                max_value=min(25, len(models_df)),
                value=max_default,
                step=1,
                key=_k(page_key, "validation_threshold_top_n"),
            )
            top_df = models_df.head(int(max_models)).copy().reset_index(drop=True)
            top_df["_validation_selection_key"] = top_df.apply(
                lambda row: _make_model_selection_key(row.to_dict()),
                axis=1,
            )
            selection_options = top_df["_validation_selection_key"].tolist()
            key_to_idx = {key: idx for idx, key in enumerate(selection_options)}
            selected_model_key = _k(page_key, "validation_threshold_selected_model")
            if st.session_state.get(selected_model_key) not in selection_options:
                st.session_state[selected_model_key] = selection_options[0] if selection_options else None
            selected_key = st.selectbox(
                "Selected validation model",
                options=selection_options,
                format_func=lambda key: (
                    f"#{top_df.iloc[key_to_idx[key]].get('#', key_to_idx[key] + 1)} | "
                    f"ID {top_df.iloc[key_to_idx[key]].get('Model ID', '?')}"
                ),
                key=selected_model_key,
            )
            require_both = st.checkbox(
                "Require both thresholds",
                value=bool(st.session_state.get("production_require_both_thresholds", False)),
                key=_k(page_key, "validation_threshold_require_both"),
            )
            metric_name = st.selectbox(
                "Heatmap metric",
                options=metric_options,
                index=0,
                key=_k(page_key, "validation_threshold_heatmap_metric"),
            )
            coverage_metric_name = st.selectbox(
                "Coverage-aware plot metric",
                options=coverage_metric_options,
                index=0,
                key=_k(page_key, "validation_threshold_coverage_plot_metric"),
            )
            render_clicked = st.form_submit_button("Render / update heatmap")

        cache_key = _k(page_key, "validation_threshold_cached")
        if render_clicked:
            selected_idx = key_to_idx.get(selected_key, 0)
            top_df = top_df.drop(columns=["_validation_selection_key"], errors="ignore")
            model_signature = tuple(_make_model_selection_key(row.to_dict()) for _, row in top_df.iterrows())
            config_signature = (
                model_signature,
                int(selected_idx),
                int(max_models),
                bool(require_both),
                str(metric_name),
                str(coverage_metric_name),
            )
            with st.spinner("Computing threshold heatmaps..."):
                decision_df = _build_validation_threshold_frame(top_df, int(selected_idx), int(max_models))
                conf_values, vote_values, heat, coverage_metric_heat, coverage_heat = _compute_threshold_heat_arrays(
                    decision_df,
                    metric_name=str(metric_name),
                    coverage_metric_name=str(coverage_metric_name),
                    require_both_thresholds=bool(require_both),
                )
            st.session_state[cache_key] = {
                "signature": config_signature,
                "metric_name": str(metric_name),
                "coverage_metric_name": str(coverage_metric_name),
                "conf_values": conf_values,
                "vote_values": vote_values,
                "heat": heat,
                "coverage_metric_heat": coverage_metric_heat,
                "coverage_heat": coverage_heat,
            }

        cached = st.session_state.get(cache_key)
        if not cached:
            st.info("Choose settings, then click Render / update heatmap.")
            return

        metric_name = cached["metric_name"]
        coverage_metric_name = cached["coverage_metric_name"]
        conf_values = cached["conf_values"]
        vote_values = cached["vote_values"]
        heat = cached["heat"]
        coverage_metric_heat = cached["coverage_metric_heat"]
        coverage_heat = cached["coverage_heat"]
        if np.all(np.isnan(heat)):
            st.info("No validation labels available for threshold heatmap.")
            return

        st.subheader("Threshold Sensitivity Heatmap")
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(heat, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(np.arange(len(conf_values))[::2])
        ax.set_xticklabels([f"{v:.1f}" for v in conf_values[::2]])
        ax.set_yticks(np.arange(len(vote_values))[::2])
        ax.set_yticklabels([f"{v:.0f}" for v in vote_values[::2]])
        ax.set_xlabel("Selected model validation confidence threshold")
        ax.set_ylabel("Top-N validation ensemble vote threshold (%)")
        ax.set_title(metric_name)
        fig.colorbar(im, ax=ax, label=metric_name)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        _render_coverage_threshold_plot(
            conf_values,
            vote_values,
            coverage_metric_heat,
            coverage_heat,
            coverage_metric_name,
            "Coverage-aware validation threshold plot",
            x_label="Selected model validation confidence threshold",
        )
        return


def _render_prediction_roc_curves(pred_df: pd.DataFrame, title: str) -> bool:
    if pred_df is None or pred_df.empty or "label" not in pred_df.columns:
        st.info("No prediction labels available for ROC plotting.")
        return False

    prob_cols = [c for c in pred_df.columns if str(c).startswith("probs_")]
    if not prob_cols:
        st.info("No saved probability columns available for ROC plotting.")
        return False

    fig, ax = plt.subplots(figsize=(7, 4.2))
    curves = 0
    truth = pred_df["label"].astype(str).str.strip()
    for col in prob_cols:
        label = str(col)[len("probs_"):]
        scores = pd.to_numeric(pred_df[col], errors="coerce")
        valid = scores.notna() & truth.ne("")
        if valid.sum() < 2:
            continue
        y_true = truth[valid].str.lower().eq(str(label).strip().lower()).astype(int).values
        if len(np.unique(y_true)) < 2:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_true, scores[valid].astype(float).values)
            auc_value = sk_auc(fpr, tpr)
        except Exception:
            continue
        ax.plot(fpr, tpr, linewidth=1.7, label=f"{label} vs rest (AUC={auc_value:.3f})")
        curves += 1

    if curves == 0:
        plt.close(fig)
        st.info("Not enough positive/negative samples to draw ROC curves.")
        return False

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="0.5")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    return True


def _render_best_models_auc_curves(models_df: pd.DataFrame, page_key: str, split: str = "valid") -> None:
    if models_df is None or models_df.empty:
        return

    st.subheader("AUC / ROC Curves")
    options, key_to_row, key_to_label = _make_model_selection_options(models_df)
    if not options:
        st.info("No selectable model rows available for ROC curves.")
        return

    selected_key = st.session_state.get(_k(page_key, "best_model_key"))
    if selected_key not in options:
        selected_key = st.session_state.get("selected_model_selection_key")
    if selected_key not in options:
        selected_key = options[0]

    row = key_to_row.get(selected_key)
    row_dict = row.to_dict() if row is not None else {}
    pred_df, path = _load_prediction_csv_for_row(row_dict, split)
    if pred_df is None:
        st.info(f"No `{split}_predictions.csv` artifact found for this model.")
        return
    st.caption(f"Using `{path}`")
    _render_prediction_roc_curves(pred_df, f"Model #{row_dict.get('#', '?')} {split} ROC curves")


def _render_top_models_filter_controls(models_df: pd.DataFrame, page_key: str) -> None:
    if models_df is None or models_df.empty:
        return

    excluded = {"Log Path", "Artifact Log Path", "Best Model Dir", "Source Run Path", "split_config_key"}
    candidate_columns = [
        col for col in models_df.columns
        if col not in excluded and models_df[col].nunique(dropna=True) > 1
    ]
    if not candidate_columns:
        return

    preferred = [
        "N_Calibration", "NNeg", "NPos", "Classif_Loss", "DLoss", "Prototypes",
        "Normalize", "N_Neighbors", "Model Name", "Task", "NSize", "FGSM",
        "Dist_Fct", "Proto_Strat", "Proto_Comp", "train_datasets",
        "valid_dataset", "test_dataset",
    ]
    ordered_columns = [c for c in preferred if c in candidate_columns]
    ordered_columns += [c for c in candidate_columns if c not in ordered_columns]

    def _is_integer_series(series: pd.Series) -> bool:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            return False
        return bool(np.all(np.isclose(numeric, np.round(numeric), rtol=0.0, atol=1e-12)))

    def _is_numeric_filter_column(series: pd.Series) -> bool:
        non_null = series.dropna()
        if non_null.empty:
            return False
        numeric = pd.to_numeric(non_null, errors="coerce")
        return bool(numeric.notna().mean() >= 0.9)

    def _filter_key(col: str, suffix: str) -> str:
        safe_col = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(col))
        return _k(page_key, f"top_models_filter_{safe_col}_{suffix}")

    with st.expander("Filter Top Models", expanded=False):
        filter_columns = st.multiselect(
            "Restrict by columns",
            options=ordered_columns,
            default=st.session_state.get(_k(page_key, "top_models_filter_columns"), []),
            key=_k(page_key, "top_models_filter_columns"),
        )

        filtered_df = models_df.copy()
        for col in filter_columns:
            if col not in filtered_df.columns:
                continue
            if _is_numeric_filter_column(filtered_df[col]):
                numeric_values = pd.to_numeric(filtered_df[col], errors="coerce")
                available = numeric_values.dropna()
                if available.empty:
                    continue
                min_value = float(available.min())
                max_value = float(available.max())
                is_integer = _is_integer_series(filtered_df[col])
                operators = [">=", "<="]
                if is_integer:
                    operators.append("=")
                operator = st.selectbox(
                    f"{col} filter",
                    options=operators,
                    index=0,
                    key=_filter_key(col, "operator"),
                )
                default_value = min_value if operator == ">=" else max_value
                if operator == "=" and is_integer:
                    value = st.number_input(
                        f"{col} value",
                        value=int(round(default_value)),
                        min_value=int(np.floor(min_value)),
                        max_value=int(np.ceil(max_value)),
                        step=1,
                        key=_filter_key(col, "value"),
                    )
                    filtered_df = filtered_df[numeric_values.eq(float(value))]
                else:
                    value = st.number_input(
                        f"{col} value",
                        value=float(default_value),
                        min_value=float(min_value),
                        max_value=float(max_value),
                        step=float(max((max_value - min_value) / 100.0, 0.0001)),
                        format="%.6f",
                        key=_filter_key(col, "value"),
                    )
                    if operator == ">=":
                        filtered_df = filtered_df[numeric_values >= float(value)]
                    else:
                        filtered_df = filtered_df[numeric_values <= float(value)]
            else:
                values = filtered_df[col].dropna().map(str).sort_values().unique().tolist()
                if not values:
                    continue
                selected_values = st.multiselect(
                    f"{col} values",
                    options=values,
                    default=values,
                    key=_filter_key(col, "values"),
                )
                if selected_values:
                    filtered_df = filtered_df[filtered_df[col].map(str).isin(set(selected_values))]
                else:
                    filtered_df = filtered_df.iloc[0:0]

        if filter_columns:
            st.caption(f"Draft restriction matches {len(filtered_df)} / {len(models_df)} models. Click Apply restrictions to update the table.")

        col_apply, col_clear = st.columns([1, 1])
        with col_apply:
            apply_clicked = st.button("Apply restrictions", key=_k(page_key, "top_models_filter_apply"))
        with col_clear:
            clear_clicked = st.button("Clear restrictions", key=_k(page_key, "top_models_filter_clear"))

        if clear_clicked:
            st.session_state.pop("top_models_filtered_selection_keys", None)
            st.session_state["top_models_filters_active"] = False
            st.rerun()
        elif apply_clicked:
            if filter_columns:
                st.session_state["top_models_filtered_selection_keys"] = [
                    _make_model_selection_key(row.to_dict()) for _, row in filtered_df.iterrows()
                ]
                st.session_state["top_models_filters_active"] = True
            else:
                st.session_state.pop("top_models_filtered_selection_keys", None)
                st.session_state["top_models_filters_active"] = False
            st.rerun()

        if st.session_state.get("top_models_filters_active"):
            active_df = apply_active_top_models_selection(models_df)
            st.caption(f"Showing {len(active_df)} / {len(models_df)} models after applied filters.")


def apply_active_top_models_selection(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the user-pruned Top Models selection to another dataframe."""
    return apply_selection_keys_to_models_df(
        df,
        st.session_state.get("top_models_filtered_selection_keys"),
        filters_active=bool(st.session_state.get("top_models_filters_active")),
    )


def _include_selected_model_row(display_df: pd.DataFrame, all_models_df: pd.DataFrame) -> pd.DataFrame:
    selected_key = st.session_state.get("selected_model_selection_key")
    if not selected_key or all_models_df is None or all_models_df.empty:
        return display_df

    display_df = display_df.copy() if display_df is not None else pd.DataFrame()
    display_keys = set()
    if not display_df.empty:
        display_keys = {
            _make_model_selection_key(row.to_dict())
            for _, row in display_df.iterrows()
        }
    if selected_key in display_keys:
        return display_df

    matches = [
        row
        for _, row in all_models_df.iterrows()
        if _make_model_selection_key(row.to_dict()) == selected_key
    ]
    if not matches:
        return display_df

    selected_df = pd.DataFrame([matches[0].to_dict()])
    if display_df.empty:
        return selected_df.reset_index(drop=True)

    return pd.concat([display_df, selected_df], ignore_index=True, sort=False)


def _render_calibration_vs_performance(models_df: pd.DataFrame, split: str = "valid") -> None:
    st.markdown("---")
    st.subheader("📈 Calibration vs Performance")

    if not st.checkbox(
        "Calculate calibration for displayed models",
        value=False,
        key=f"leaderboard_calibration_requested_{split}",
        help="Reads saved prediction probabilities only when enabled.",
    ):
        st.caption("Calibration is calculated on request; saved MCC and AUC load immediately.")
        return
    plot_df = models_df.copy()
    calibration_errors = []
    calibration_missing = 0
    # Ensure ECE and Brier columns exist and are numeric, compute if missing
    for idx, row in plot_df.iterrows():
        for col, metric_key in [("ECE", "ece"), ("Brier", "brier")]:
            val = row.get(col, np.nan)
            if pd.isna(val):
                log_path = row.get("Log Path")
                if log_path:
                    metrics = get_calibration_metrics(log_path, split=split)
                    if metrics and not metrics.get("error"):
                        plot_df.at[idx, "ECE"] = metrics.get("ece", np.nan)
                        plot_df.at[idx, "Brier"] = metrics.get("brier", np.nan)
                    elif metrics and metrics.get("error"):
                        calibration_errors.append({
                            "Model ID": row.get("Model ID"),
                            "Model": row.get("Model Name"),
                            "Reason": metrics.get("error"),
                            "Log Path": log_path,
                        })
                    else:
                        calibration_missing += 1
                else:
                    calibration_missing += 1
    for col in ["ECE", "Brier"]:
        if col not in plot_df.columns:
            plot_df[col] = np.nan
        plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
    if "Valid MCC" in plot_df.columns:
        plot_df["Calibration Plot MCC"] = pd.to_numeric(plot_df["Valid MCC"], errors="coerce")
    else:
        plot_df["Calibration Plot MCC"] = np.nan
    if "MCC" in plot_df.columns:
        plot_df["Calibration Plot MCC"] = plot_df["Calibration Plot MCC"].fillna(
            pd.to_numeric(plot_df["MCC"], errors="coerce")
        )
    plot_df = plot_df.dropna(subset=["Calibration Plot MCC", "ECE", "Brier"]).copy()

    st.caption(
        f"Calibration points available: {len(plot_df)} / {len(models_df)} models. "
        f"A point requires saved {split} probabilities in {split}_predictions.csv."
    )

    if plot_df.empty:
        st.info("Calibration metrics not available for plotting. Run models to compute ECE and Brier scores.")
        if calibration_errors or calibration_missing:
            with st.expander("Calibration rows skipped"):
                rows = calibration_errors[:]
                if calibration_missing:
                    rows.append({"Reason": f"{calibration_missing} rows had no {split}_predictions.csv calibration artifact"})
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
        return

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**Valid MCC vs {split} ECE**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.scatter(plot_df["Calibration Plot MCC"], plot_df["ECE"], alpha=0.6, s=50)
        ax.set_xlabel("Valid MCC (higher is better)", fontsize=10)
        ax.set_ylabel("ECE (lower is better)", fontsize=10)
        ax.set_title(f"{split.title()} Expected Calibration Error vs Valid MCC", fontsize=11)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if calibration_errors or calibration_missing:
        with st.expander("Calibration rows skipped"):
            rows = calibration_errors[:]
            if calibration_missing:
                rows.append({"Reason": f"{calibration_missing} rows had no {split}_predictions.csv calibration artifact"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with col2:
        st.markdown(f"**Valid MCC vs {split} Brier Score**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.scatter(plot_df["Calibration Plot MCC"], plot_df["Brier"], alpha=0.6, s=50)
        ax.set_xlabel("Valid MCC (higher is better)", fontsize=10)
        ax.set_ylabel("Brier Score (lower is better)", fontsize=10)
        ax.set_title(f"{split.title()} Brier Score vs Valid MCC", fontsize=11)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def _make_model_selection_options(models_df: pd.DataFrame):
    key_to_row = {}
    key_to_label = {}

    for _, row in models_df.iterrows():
        row_dict = row.to_dict()
        selection_key = _make_model_selection_key(row_dict)

        if selection_key in key_to_row:
            continue

        key_to_row[selection_key] = row

        model_num = row_dict.get("#", "?")
        model_name = row_dict.get("Model Name")
        mcc = _safe_metric(row_dict.get("MCC"), digits=3)
        valid_mcc = _safe_metric(row_dict.get("Valid MCC"), digits=3)
        dist_fct = row_dict.get("Dist_Fct")
        normalize = row_dict.get("Normalize")
        trial = row_dict.get("Trial", row_dict.get("trial_index"))
        artifact_id = str(row_dict.get("Artifact ID", row_dict.get("uuid", "")) or "").strip()
        identity_bits = []
        if trial is not None and str(trial).strip().lower() not in {"", "nan", "none"}:
            identity_bits.append(f"trial={trial}")
        if artifact_id and artifact_id.lower() not in {"nan", "none"}:
            identity_bits.append(f"run={artifact_id[:8]}")
        identity_txt = f", {', '.join(identity_bits)}" if identity_bits else ""

        key_to_label[selection_key] = (
            f"#{model_num} - {model_name} "
            f"(MCC={mcc}, valid={valid_mcc}, dist_fct={dist_fct}, normalize={normalize}{identity_txt})"
        )

    options = _unique_preserve_order(list(key_to_row.keys()))
    return options, key_to_row, key_to_label


def _render_selected_model_calibration(row_dict: Dict[str, Any], split: str = "valid") -> None:
    log_path = row_dict.get("Log Path")

    if not _has_value(log_path):
        return

    st.subheader(f"📈 Calibration Curve (Model #{row_dict.get('#', '?')}, {split})")

    metrics = get_calibration_metrics(log_path, split=split)

    if metrics is None:
        st.info("No calibration metrics available for this model.")
        return

    if metrics.get("error"):
        st.warning(f"Could not load calibration metrics: {metrics['error']}")
        return

    ece_val = metrics.get("ece")
    brier_val = metrics.get("brier")
    prob_true = np.array(metrics.get("prob_true", []), dtype=float)
    prob_pred = np.array(metrics.get("prob_pred", []), dtype=float)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Expected Calibration Error (ECE)", _safe_metric(ece_val))
    with c2:
        st.metric("Brier Score", _safe_metric(brier_val))

    if ece_val is not None:
        if ece_val < 0.05:
            st.success("✅ The model is well-calibrated.")
        elif ece_val < 0.15:
            st.warning("⚠️ The model shows moderate calibration error.")
        else:
            st.error("❌ The model is poorly calibrated.")

    if len(prob_true) < 2 or len(prob_pred) < 2:
        st.info("Not enough bins to render a calibration curve (need at least 2 points).")
        return

    df_curve = pd.DataFrame(
        {
            "prob_pred": prob_pred,
            "prob_true": prob_true,
        }
    ).sort_values("prob_pred")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(
        df_curve["prob_pred"],
        df_curve["prob_true"],
        marker="o",
        linewidth=1.5,
        label=f"Model #{row_dict.get('#', '?')} (ECE: {_safe_metric(ece_val)}, Brier: {_safe_metric(brier_val)})",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _set_selected_model(row_dict: Dict[str, Any], selected_key: str) -> None:
    row_dict = dict(row_dict)
    row_dict.update(extract_params_from_log_path(_first_value(row_dict.get("Best Model Dir"), row_dict.get("Log Path"), default="")))

    row_dict["model_id"] = row_dict.get("Registry ID")

    if "N_Neighbors" in row_dict:
        row_dict["n_neighbors"] = row_dict["N_Neighbors"]
    if "NSize" in row_dict:
        row_dict["new_size"] = row_dict["NSize"]
    if "Dist_Fct" in row_dict:
        row_dict["dist_fct"] = row_dict["Dist_Fct"]
    if "Classif_Loss" in row_dict:
        row_dict["classif_loss"] = row_dict["Classif_Loss"]

    st.session_state.selected_model_params = row_dict
    st.session_state.selected_params_version = st.session_state.get("selected_params_version", 0) + 1
    st.session_state.selected_model_log_path = row_dict.get("Log Path")
    st.session_state.selected_model_selection_key = selected_key
    st.session_state.selected_model_version = st.session_state.get("selected_model_version", 0) + 1


def _render_model_selector(models_df: pd.DataFrame, page_key: str, calibration_split: str = "valid") -> None:
    if models_df.empty:
        st.warning("No models found in leaderboard.")
        return

    st.markdown("---")

    options, key_to_row, key_to_label = _make_model_selection_options(models_df)

    if not options:
        st.warning("No selectable models found.")
        return

    widget_key = _k(page_key, "best_model_key")

    canonical_key = st.session_state.get("selected_model_selection_key")
    if canonical_key and canonical_key in options:
        last = st.session_state.get(_k(page_key, "best_model_last_sync"))
        version = st.session_state.get("selected_model_version")
        if version is not None and version != last:
            st.session_state[widget_key] = canonical_key
            st.session_state[_k(page_key, "best_model_last_sync")] = version

    current_value = st.session_state.get(widget_key)
    if current_value not in options:
        st.session_state[widget_key] = options[0]

    selected_key = st.selectbox(
        "Select a model to use:",
        options=options,
        format_func=lambda k: key_to_label.get(k, str(k)),
        key=widget_key,
    )

    row = key_to_row.get(selected_key)
    if row is not None:
        row_dict = row.to_dict()
        _render_selected_model_calibration(row_dict, split=calibration_split)

    if st.button("✅ Use Selected Model", key=_k(page_key, "use_selected_model_btn")):
        row = key_to_row.get(selected_key)

        if row is None:
            st.error("Could not resolve selected model.")
        else:
            row_dict = row.to_dict()
            _set_selected_model(row_dict, selected_key)

            st.success(f"✅ Selected model #{row_dict.get('#', '?')}: {row_dict.get('Model Name')}")
            st.info("Switch to '🔬 New Analysis' tab to upload an image and run analysis with this model.")
            st.rerun()

    if st.session_state.get("selected_model_params"):
        st.info("ℹ️ Model parameters loaded. Check sidebar for current settings. Go to '🔬 New Analysis' tab to run analysis.")


def _render_cached_optimization(page_key: str) -> None:
    current_model_key = (
        st.session_state.get("selected_model_selection_key")
        or st.session_state.get(_k(page_key, "best_model_key"))
        or st.session_state.get("sidebar_best_model_key")
    )

    if st.session_state.get(_k(page_key, "k_opt_model_key")) not in (None, current_model_key):
        st.session_state.pop(_k(page_key, "optimized_k_value"), None)
        st.session_state.pop(_k(page_key, "k_opt_best_mcc"), None)
        st.session_state.pop(_k(page_key, "k_opt_curve"), None)
        st.session_state[_k(page_key, "k_opt_model_key")] = current_model_key

    # Backward-compatible fallback to old global keys.
    optimized_value = st.session_state.get(
        _k(page_key, "optimized_k_value"),
        st.session_state.get("optimized_k_value"),
    )
    best_mcc = st.session_state.get(
        _k(page_key, "k_opt_best_mcc"),
        st.session_state.get("k_opt_best_mcc"),
    )
    mcc_curve = st.session_state.get(
        _k(page_key, "k_opt_curve"),
        st.session_state.get("k_opt_curve", []),
    )
    proto_results = st.session_state.get(
        _k(page_key, "k_opt_proto_results"),
        st.session_state.get("k_opt_proto_results", {}),
    )

    if optimized_value is None:
        st.info(
            "No cached KNN/prototype optimization found yet. "
            "If your original optimizer button was in the old app.py, move that block here next."
        )
        return

    if best_mcc is not None:
        st.success(f"✅ Previous Optimization Found: {optimized_value} (Validation MCC: {best_mcc:.3f})")
    else:
        st.success(f"✅ Previous Optimization Found: {optimized_value}")

    if not (mcc_curve and proto_results):
        return

    try:
        curve_df = pd.DataFrame(mcc_curve).sort_values("k")

        if curve_df.empty or "mcc" not in curve_df.columns:
            return

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.plot(
            curve_df["k"],
            curve_df["mcc"],
            marker="o",
            linewidth=2.5,
            markersize=7,
            label="KNN",
            zorder=3,
        )

        for strategy in ["mean", "kmeans", "gmm"]:
            result = proto_results.get(strategy, {})
            per_components = result.get("per_components", [])

            if not per_components:
                continue

            per_df = pd.DataFrame(per_components).sort_values("n_components")

            ax.plot(
                per_df["n_components"],
                per_df["mcc"],
                marker="s",
                linewidth=2.5,
                markersize=7,
                label=f"{strategy.capitalize()}",
                zorder=2,
            )

        if best_mcc is not None:
            ax.axhline(
                y=best_mcc,
                linestyle="--",
                linewidth=1.5,
                alpha=0.6,
                zorder=1,
            )

        ax.set_xlabel("k (KNN) / n_components (Prototypes)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Validation MCC", fontsize=12, fontweight="bold")
        ax.set_title("KNN vs Prototype Strategies: MCC Comparison", fontsize=13, fontweight="bold")
        ax.legend(loc="best", fontsize=11, framealpha=0.95)
        ax.grid(True, alpha=0.3)

        all_mccs = list(curve_df["mcc"].dropna().values)
        for result in proto_results.values():
            if result.get("best_mcc") is not None:
                all_mccs.append(result.get("best_mcc"))

        if all_mccs:
            ymin = max(-1.0, min(all_mccs) - 0.05)
            ymax = min(1.0, max(all_mccs) + 0.1)
            if ymin < ymax:
                ax.set_ylim([ymin, ymax])

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    except Exception as e:
        st.warning(f"Could not display cached chart: {e}")


def _render_pca_with_prototypes(args, page_key: str) -> None:
    with st.expander("🧭 PCA with Prototypes", expanded=False):
        st.caption("Compute PCA of encoded representations for the current sidebar model and overlay class prototypes.")

        pca_cols = st.columns([2, 2, 2])

        with pca_cols[0]:
            proto_strategies = st.multiselect(
                "Prototype Aggregation",
                options=["mean", "kmeans", "gmm"],
                default=["mean"],
                key=_k(page_key, "pca_proto_strategy"),
                help=(
                    "Select one or more: mean (single average per class), "
                    "kmeans (k centers per class), or gmm (gaussian mixture components per class)."
                ),
            )

        with pca_cols[1]:
            proto_components = st.slider(
                "Components per Class",
                min_value=1,
                max_value=5,
                value=3,
                step=1,
                key=_k(page_key, "pca_proto_components"),
                help="Number of prototypes/centroids/components per class.",
            )

        with pca_cols[2]:
            st.empty()

        if not proto_strategies:
            st.warning("Please select at least one prototype aggregation strategy.")
            proto_strategies = ["mean"]

        strategies_str = "_".join(sorted(proto_strategies))
        model_path_base = os.path.basename(getattr(args, "path", "") or "no_path")

        current_model_key = (
            f"{getattr(args, 'task', 'task')}_"
            f"{model_path_base}_"
            f"{getattr(args, 'new_size', 'size')}_"
            f"{getattr(args, 'n_neighbors', 'nn')}_"
            f"{getattr(args, 'dist_fct', 'dist')}_"
            f"{strategies_str}_"
            f"{proto_components}"
        )

        cache_key_model = _k(page_key, "pca_model_key")
        cache_key_fig = _k(page_key, "pca_fig_bytes")

        has_pca_cache = (
            st.session_state.get(cache_key_model) == current_model_key
            and st.session_state.get(cache_key_fig)
        )

        col_pca_btn, col_pca_status = st.columns([3, 2])

        with col_pca_btn:
            if st.button("Compute PCA (encodings + prototypes)", key=_k(page_key, "compute_pca")):
                st.session_state[cache_key_fig] = None
                st.session_state[cache_key_model] = None

                with st.spinner("Computing PCA on encodings..."):
                    try:
                        fig_bytes = compute_pca_for_args(
                            args,
                            proto_strategies=proto_strategies,
                            proto_components=proto_components,
                        )
                        st.session_state[cache_key_fig] = fig_bytes
                        st.session_state[cache_key_model] = current_model_key
                        st.rerun()
                    except Exception as e:
                        st.error(f"PCA failed: {e}")

        with col_pca_status:
            if has_pca_cache:
                st.success("✅ Cached")

        if has_pca_cache:
            st.info("Displaying cached PCA from previous run.")
            st.image(st.session_state[cache_key_fig], use_container_width=True)


def _render_model_usage_summary(cursor) -> None:
    st.subheader("📊 Models Used for Analysis")

    try:
        # Get the active task from session state or args if available
        active_task = st.session_state.get("production_task") or None

        cursor.execute(
            """
            SELECT (
                       SELECT bmr.id
                       FROM best_models_registry bmr
                       WHERE bmr.model_name = mus.model_name
                         AND bmr.task = mus.task
                         AND CAST(bmr.nsize AS CHAR) = CAST(mus.nsize AS CHAR)
                         AND CAST(bmr.fgsm AS CHAR) = CAST(mus.fgsm AS CHAR)
                         AND CAST(bmr.normalize AS CHAR) = CAST(mus.normalize AS CHAR)
                         AND CAST(bmr.n_calibration AS CHAR) = CAST(mus.n_calibration AS CHAR)
                         AND CAST(bmr.classif_loss AS CHAR) = CAST(mus.classif_loss AS CHAR)
                         AND CAST(bmr.dloss AS CHAR) = CAST(mus.dloss AS CHAR)
                         AND CAST(bmr.prototypes AS CHAR) = CAST(mus.prototypes AS CHAR)
                         AND CAST(bmr.npos AS CHAR) = CAST(mus.npos AS CHAR)
                         AND CAST(bmr.nneg AS CHAR) = CAST(mus.nneg AS CHAR)
                         AND CAST(bmr.n_neighbors AS CHAR) = CAST(mus.n_neighbors AS CHAR)
                       ORDER BY bmr.mcc DESC, bmr.id ASC
                       LIMIT 1
                   ) AS model_id,
                   mus.model_name, mus.task, mus.nsize, mus.fgsm, mus.normalize,
                   mus.n_calibration, mus.classif_loss, mus.dloss, mus.prototypes,
                   mus.npos, mus.nneg, mus.n_neighbors, mus.num_samples_analyzed,
                   mus.last_used
            FROM model_usage_summary mus
            ORDER BY mus.last_used DESC
            """
        )

        usage_rows = cursor.fetchall() or []

        if not usage_rows:
            st.info("No models have been used for analysis yet.")
            return

        usage_columns = [
            "Model ID", "Model", "Task", "Size", "FGSM", "Normalize", "N_Cal",
            "Loss", "DLoss", "Prototypes", "NPos", "NNeg",
            "N_Neighbors", "Samples", "Last Used",
        ]

        usage_df = pd.DataFrame(usage_rows, columns=usage_columns)

        # Filter by active task if set
        if active_task is not None:
            usage_df = usage_df[usage_df["Task"] == active_task]

        st.markdown("**Table:** Model Usage Summary")
        st.dataframe(_arrow_safe_dataframe(usage_df), use_container_width=True)

    except Exception as e:
        st.warning(f"Could not load model usage summary: {e}")


# -------------------------------------------------
# Trial-level audit table
# -------------------------------------------------

def _render_all_repeated_trials(task: Optional[str]) -> None:
    """Render one task-scoped row per historical Optuna trial."""
    if not task:
        return
    data = _live_repeat_progress_for_task(task).copy()
    if data.empty:
        return
    if "progress_file" in data.columns and "_progress_file" not in data.columns:
        data["_progress_file"] = data["progress_file"].map(lambda value: Path(str(value)).name)
    if not {"run_tag", "trial_index", "event"}.issubset(data.columns):
        return
    data["trial_index"] = pd.to_numeric(data["trial_index"], errors="coerce")
    data = data.dropna(subset=["trial_index"]).copy()
    rows = []
    for (run_tag, trial), group in data.groupby(["run_tag", "trial_index"], sort=True):
        aggregate = group[group["event"].astype(str).eq("trial_aggregate")]
        last = aggregate.iloc[-1] if not aggregate.empty else group.iloc[-1]
        repeat_events = group[group["event"].astype(str).eq("repeat_completed")]
        score_text = last.get("completed_scores", "[]")
        try:
            scores = json.loads(score_text) if isinstance(score_text, str) else list(score_text or [])
        except (TypeError, json.JSONDecodeError):
            scores = []
        scores = [float(value) for value in scores if pd.notna(value)]
        rows.append({
            "Phase": "CNN/MLP" if "CNN_MLP" in str(run_tag) else "Siamese" if "SIAMESE" in str(run_tag) else "Unknown",
            "Support": (re.search(r"_P(0p\d+)", str(run_tag)).group(1)
                        if re.search(r"_P(0p\d+)", str(run_tag)) else "—"),
            "Trial": int(trial),
            "Status": "Complete" if len(scores) == 5 and not aggregate.empty else str(last.get("status", "partial")),
            "Repeat coverage": f"{len(set(pd.to_numeric(repeat_events.get('repeat_index'), errors='coerce').dropna().astype(int)))} / 5",
            "MCC per repeat": scores,
            "MCC mean": float(np.mean(scores)) if scores else np.nan,
            "MCC sample SD": float(np.std(scores, ddof=1)) if len(scores) > 1 else np.nan,
            "Run tag": run_tag,
            "HParams": last.get("hparams", "{}"),
        })
    if rows:
        st.subheader("All repeated-holdout Optuna trials")
        st.caption("One row per historical trial and support fraction. Only 5/5 trials are eligible for winner selection.")
        st.dataframe(_arrow_safe_dataframe(pd.DataFrame(rows)), use_container_width=True, hide_index=True)


# -------------------------------------------------
# Public render entrypoint
# -------------------------------------------------

def render(
    ctx,
    page_key: str = "leaderboard",
    title: str = "🏆 Best Models",
    include_model_table: bool = True,
    include_calibration: bool = True,
    include_model_selector: bool = True,
    include_embedding_tools: bool = False,
    include_usage_summary: bool = True,
):
    """
    Render the leaderboard / learned-embedding page.

    page_key is important: it namespaces Streamlit widget keys so this function
    can be called from multiple tabs without DuplicateWidgetID errors.
    """
    cursor = ctx.cursor
    args = ctx.args
    active_task = st.session_state.get("production_task") or getattr(args, "task", None)
    aggregate_evaluation = False

    st.header(title)
    if active_task:
        st.caption(f"Task: {active_task}")
        refresh_col, cache_col = st.columns([1, 3])
        with refresh_col:
            refresh_tables = st.button(
                "↻ Refresh tables",
                key=_k(page_key, "refresh_model_tables"),
                help="Reload registry, progress manifests, metrics, and saved heads from disk/database.",
            )
        with cache_col:
            st.caption(
                "Tables are cached so filters and tab changes stay fast. "
                "Refresh bypasses the cache when new results must appear immediately."
            )
        if refresh_tables:
            clear_leaderboard_data_caches()
            st.session_state.pop("best_models_table", None)
            st.session_state.pop("all_task_models_table", None)
        _render_all_repeated_trials(active_task)
        if str(active_task) in {"patient-v2-full-20260916", "four_classes_table1_20261017"}:
            if st.checkbox("Afficher les seuils de confiance 0,80 / 0,90 (scores déjà calculés)",
                           value=False, key="show_confidence_cutoffs_" + str(active_task)):
                from otitenet.app.pages.confidence_cutoff_audit import render as render_cutoff_audit
                render_cutoff_audit(str(active_task))
        if str(active_task) == "four_classes_full_20261019":
            from otitenet.app.pages.fourclass_patient_scores import render as render_fourclass_patient_scores
            render_fourclass_patient_scores(active_task)

    # Clear filter selections when task changes (avoid stale filters with new task data)
    last_task_key = _k(page_key, "last_active_task")
    last_task = st.session_state.get(last_task_key)
    if active_task != last_task:
        st.session_state[_k(page_key, "top_models_filter_columns")] = []
        st.session_state[_k(page_key, "top_models_filters_active")] = False
        st.session_state[_k(page_key, "top_models_filtered_selection_keys")] = None
        st.session_state.pop("all_task_models_table", None)
        st.session_state[last_task_key] = active_task


    if include_model_table or include_calibration or include_model_selector:
        try:
            calibration_split_key = _k(page_key, "calibration_split")
            calibration_split_options = ["valid", "test", "train"]
            calibration_split = str(st.session_state.get(calibration_split_key, "valid"))
            if calibration_split not in calibration_split_options:
                calibration_split = "valid"
            # Discover and enrich the active task once per rerun.  The previous
            # implementation repeated the full DB/log-tree scan for the sidebar
            # table and again for the cross-repeat comparison table.
            all_task_models_df = load_best_models_table(
                cursor,
                task=active_task,
                calibration_split=calibration_split,
                include_sidebar_split=False,
                include_sidebar_dataset=False,
            )
            aggregate_summary, _ = _repeated_holdout_summary_for_task(active_task)
            aggregate_evaluation = not aggregate_summary.empty
            st.session_state["all_task_models_table"] = all_task_models_df.copy()
            models_df = _filter_models_df_by_sidebar_split(all_task_models_df)
            if models_df.empty:
                if aggregate_evaluation and include_model_table:
                    _render_fresh_score_comparison_table(
                        all_task_models_df,
                        task=active_task,
                    )
                elif active_task:
                    st.warning(f"No models found in leaderboard for task {active_task}.")
                else:
                    st.warning("No models found in leaderboard.")
            else:
                _update_model_number_map(models_df)

                display_models_df = apply_active_top_models_selection(models_df).reset_index(drop=True)
                display_models_df = _include_selected_model_row(display_models_df, models_df).reset_index(drop=True)
                if display_models_df.empty:
                    if aggregate_evaluation and include_model_table:
                        _render_fresh_score_comparison_table(
                            all_task_models_df,
                            task=active_task,
                        )
                    else:
                        st.info("No models match the selected Top Models filters.")
                        _render_top_models_filter_controls(models_df, page_key)
                else:
                    _update_model_number_map(display_models_df)

                    if not aggregate_evaluation:
                        _render_top_models_filter_controls(models_df, page_key)

                        calibration_split = st.selectbox(
                            "Calibration / ROC split",
                            options=calibration_split_options,
                            index=calibration_split_options.index(calibration_split),
                            key=calibration_split_key,
                        )
                        if calibration_split_key != "leaderboard_calibration_split":
                            st.session_state["leaderboard_calibration_split"] = calibration_split

                    if include_model_selector and not aggregate_evaluation:
                        _render_model_selector(display_models_df, page_key, calibration_split=calibration_split)

                    if include_model_table:
                        # Keep the active task, but retain candidates from every
                        # ``Select --path dataset`` and split within that task. The
                        # summary's own filters enforce inference/inference and fraction.
                        _render_fresh_score_comparison_table(
                            all_task_models_df,
                            task=active_task,
                        )
                        if aggregate_evaluation:
                            st.caption(
                                "Aggregate scores use complete repeated-holdout means. ROC and "
                                "calibration plots below are artifact-level diagnostics."
                            )
                            _render_best_models_auc_curves(all_task_models_df, page_key, split="valid")
                            _render_calibration_vs_performance(all_task_models_df, split="valid")
                        else:
                            st.divider()
                            _render_top_models_table(models_df, args)
                            _render_best_models_auc_curves(display_models_df, page_key, split=calibration_split)
                            render_validation_threshold_heatmap(display_models_df, page_key)

                    if include_calibration and not aggregate_evaluation:
                        _render_calibration_vs_performance(display_models_df, split=calibration_split)

        except Exception as e:
            st.error(f"Could not load best models leaderboard: {e}")

    if include_embedding_tools and not aggregate_evaluation:
        st.divider()
        st.subheader("🔧 KNN Optimization")
        st.caption("Optimize k/prototype heads on the validation split for the currently selected sidebar model.")

        _render_cached_optimization(page_key)

        st.divider()
        _render_pca_with_prototypes(args, page_key)

    if include_usage_summary:
        st.divider()
        _render_model_usage_summary(cursor)
