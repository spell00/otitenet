
# /home/simon/otitenet/otitenet/app/services/inference_results_service.py

from __future__ import annotations

import copy
import glob
import os
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score


# -------------------------------------------------
# Formatting helpers
# -------------------------------------------------

def fmt_metric(value, digits: int = 4) -> str:
    """Format a scalar metric for Streamlit."""
    try:
        if value is None:
            return "—"
        value = float(value)
        if np.isnan(value):
            return "—"
        return f"{value:.{digits}f}"
    except Exception:
        return "—"


def fmt_confidence(value, digits: int = 4) -> str:
    """Format confidence/probability values safely."""
    try:
        if value is None:
            return "—"
        value = float(value)
        if np.isnan(value):
            return "—"
        return f"{value:.{digits}f}"
    except Exception:
        return "—"


# -------------------------------------------------
# Label normalization / correctness
# -------------------------------------------------

def _normalize_label(label) -> str:
    """
    Normalize labels for robust comparison.

    Handles common spelling/case variations:
    - NotNormal / not normal / abnormal
    - Normal / healthy
    """
    if label is None:
        return ""

    text = str(label).strip()
    if text == "":
        return ""

    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "", text)

    aliases = {
        "normal": "normal",
        "healthy": "normal",
        "notnormal": "notnormal",
        "nothealthy": "notnormal",
        "abnormal": "notnormal",
        "otitis": "notnormal",
        "otite": "notnormal",
        "malade": "notnormal",
        "infected": "notnormal",
        "infection": "notnormal",
    }

    return aliases.get(text, text)


def labels_match(pred_label, true_label):
    """
    Return True/False/None for prediction correctness.

    Returns None when ground truth is unavailable or unknown.
    """
    pred = _normalize_label(pred_label)
    truth = _normalize_label(true_label)

    if not truth or truth in {"unknown", "na", "nan", "none"}:
        return None

    if not pred or pred in {"unknown", "na", "nan", "none"}:
        return None

    return pred == truth


# -------------------------------------------------
# Ground truth loading from Excel
# -------------------------------------------------

GROUND_TRUTH_WORKBOOK_CANDIDATES = [
    os.environ.get("OTITENET_GT_XLSX"),
    "LOG_Entrainement_IA.xlsx",
    "LOG_Entrainement_IA(1).xlsx",
    "./LOG_Entrainement_IA.xlsx",
    "./LOG_Entrainement_IA(1).xlsx",
    "data/LOG_Entrainement_IA.xlsx",
    "data/LOG_Entrainement_IA(1).xlsx",
    "data/datasets/LOG_Entrainement_IA.xlsx",
    "data/datasets/LOG_Entrainement_IA(1).xlsx",
    "/home/simon/otitenet/LOG_Entrainement_IA.xlsx",
    "/home/simon/otitenet/LOG_Entrainement_IA(1).xlsx",
]


def _norm_filename_for_gt(path_or_name) -> str:
    """Normalize filenames for ground-truth lookup."""
    if path_or_name is None:
        return ""

    name = os.path.basename(str(path_or_name).strip())
    name = unicodedata.normalize("NFC", name)
    return name.lower()


def _candidate_gt_workbooks(inference_dir=None) -> List[str]:
    """
    Return possible workbook paths.

    The expected workbook contains:
      sheet: classifications
      column A: path
      column B: class
    """
    candidates = []

    for path in GROUND_TRUTH_WORKBOOK_CANDIDATES:
        if path:
            candidates.append(path)

    if inference_dir:
        inference_dir = str(inference_dir)
        candidates.extend(
            [
                os.path.join(inference_dir, "LOG_Entrainement_IA.xlsx"),
                os.path.join(inference_dir, "LOG_Entrainement_IA(1).xlsx"),
                os.path.join(os.path.dirname(inference_dir), "LOG_Entrainement_IA.xlsx"),
                os.path.join(os.path.dirname(inference_dir), "LOG_Entrainement_IA(1).xlsx"),
                os.path.join(os.path.dirname(os.path.dirname(inference_dir)), "LOG_Entrainement_IA.xlsx"),
                os.path.join(os.path.dirname(os.path.dirname(inference_dir)), "LOG_Entrainement_IA(1).xlsx"),
            ]
        )

    # Bounded fallback search for copied workbooks.
    for root in [".", "data", "data/datasets", "/home/simon/otitenet"]:
        try:
            candidates.extend(
                glob.glob(
                    os.path.join(root, "**", "LOG_Entrainement_IA*.xlsx"),
                    recursive=True,
                )
            )
        except Exception:
            pass

    out = []
    seen = set()

    for path in candidates:
        if not path:
            continue

        path = os.path.abspath(os.path.expanduser(str(path)))

        if path not in seen:
            out.append(path)
            seen.add(path)

    return out


def _read_classifications_with_openpyxl(xlsx_path: str) -> Dict[str, str]:
    """
    Read ground truth using openpyxl.

    Expected:
      sheet name: classifications
      column A: path
      column B: class
    """
    from openpyxl import load_workbook

    wb = load_workbook(xlsx_path, read_only=True, data_only=True)

    if "classifications" not in wb.sheetnames:
        raise ValueError(f"Workbook has no sheet named 'classifications'. Found: {wb.sheetnames}")

    ws = wb["classifications"]
    rows = list(ws.iter_rows(values_only=True))

    if not rows:
        return {}

    header = [str(x).strip().lower() if x is not None else "" for x in rows[0]]

    # Prefer named columns but fall back to user-specified positions.
    try:
        path_idx = header.index("path")
    except ValueError:
        path_idx = 0

    try:
        class_idx = header.index("class")
    except ValueError:
        class_idx = 1

    mapping = {}

    for row in rows[1:]:
        if not row or len(row) <= max(path_idx, class_idx):
            continue

        path_val = row[path_idx]
        class_val = row[class_idx]

        if path_val is None or class_val is None:
            continue

        key = _norm_filename_for_gt(path_val)
        label = str(class_val).strip()

        if key and label:
            mapping[key] = label

    return mapping


def _read_classifications_with_pandas(xlsx_path: str) -> Dict[str, str]:
    """
    Fallback reader using pandas.

    Important: user confirmed column B of sheet 'classifications' is the class.
    """
    df = pd.read_excel(xlsx_path, sheet_name="classifications")

    if df.shape[1] < 2:
        return {}

    path_col = df.columns[0]
    class_col = df.columns[1]

    mapping = {}

    for _, row in df.iterrows():
        path_val = row.get(path_col)
        class_val = row.get(class_col)

        if pd.isna(path_val) or pd.isna(class_val):
            continue

        key = _norm_filename_for_gt(path_val)
        label = str(class_val).strip()

        if key and label:
            mapping[key] = label

    return mapping


@st.cache_data(show_spinner=False)
def _load_ground_truth_map_cached(inference_dir=None):
    """
    Load ground-truth map from LOG_Entrainement_IA*.xlsx.

    Returns:
      mapping, workbook_path, error
    """
    errors = []

    for xlsx_path in _candidate_gt_workbooks(inference_dir):
        if not os.path.exists(xlsx_path):
            continue

        try:
            mapping = _read_classifications_with_openpyxl(xlsx_path)
            if mapping:
                return mapping, xlsx_path, None
        except Exception as exc:
            errors.append(f"{xlsx_path}: openpyxl failed: {exc}")

        try:
            mapping = _read_classifications_with_pandas(xlsx_path)
            if mapping:
                return mapping, xlsx_path, None
        except Exception as exc:
            errors.append(f"{xlsx_path}: pandas failed: {exc}")

    return {}, None, " | ".join(errors[-5:])


def inference_ground_truth(filename, inference_dir="data/datasets/inference"):
    """
    Return ground truth class for an inference image.

    The source of truth is:
      Excel workbook: LOG_Entrainement_IA*.xlsx
      Sheet: classifications
      Column A: path
      Column B: class

    Matching is by basename, so both of these match:
      data/datasets/inference/00001-D.jpeg
      00001-D.jpeg
    """
    mapping, _xlsx_path, _error = _load_ground_truth_map_cached(inference_dir)

    key = _norm_filename_for_gt(filename)

    if key in mapping:
        return mapping[key]

    # Extension-insensitive fallback.
    key_no_ext = os.path.splitext(key)[0]

    for stored_key, label in mapping.items():
        if os.path.splitext(stored_key)[0] == key_no_ext:
            return label

    return "Unknown"


def ground_truth_source(inference_dir="data/datasets/inference"):
    """Small diagnostic helper for UI/debugging."""
    mapping, xlsx_path, error = _load_ground_truth_map_cached(inference_dir)
    return {
        "workbook": xlsx_path,
        "n_labels": len(mapping),
        "error": error,
    }


# -------------------------------------------------
# Inference metrics
# -------------------------------------------------

def compute_inference_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute ACC/MCC/AUC from a dataframe with:
      Ground Truth, Prediction, Correct, Confidence

    AUC is only computed when binary labels and numeric confidence are available.
    """
    if df is None or len(df) == 0:
        return {"ACC": np.nan, "MCC": np.nan, "AUC": np.nan, "N": 0}

    work = df.copy()

    if "Ground Truth" not in work.columns or "Prediction" not in work.columns:
        return {"ACC": np.nan, "MCC": np.nan, "AUC": np.nan, "N": len(work)}

    work["_truth_norm"] = work["Ground Truth"].apply(_normalize_label)
    work["_pred_norm"] = work["Prediction"].apply(_normalize_label)

    valid = work[
        (work["_truth_norm"].notna())
        & (work["_pred_norm"].notna())
        & (~work["_truth_norm"].isin(["", "unknown", "na", "nan", "none"]))
        & (~work["_pred_norm"].isin(["", "unknown", "na", "nan", "none"]))
    ].copy()

    if valid.empty:
        return {"ACC": np.nan, "MCC": np.nan, "AUC": np.nan, "N": 0}

    y_true = valid["_truth_norm"].values
    y_pred = valid["_pred_norm"].values

    try:
        acc = float(accuracy_score(y_true, y_pred))
    except Exception:
        acc = np.nan

    try:
        mcc = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        mcc = np.nan

    auc = np.nan
    try:
        # Binary AUC only. Treat notnormal as positive if present.
        classes = sorted(set(y_true))
        if len(classes) == 2 and "Confidence" in valid.columns:
            positive = "notnormal" if "notnormal" in classes else classes[-1]
            y_bin = np.array([1 if y == positive else 0 for y in y_true])
            conf = pd.to_numeric(valid["Confidence"], errors="coerce").values

            if not np.isnan(conf).all() and len(np.unique(y_bin)) == 2:
                # If confidence is for the predicted class, flip it when the predicted
                # class is the negative class. This is approximate but useful for dashboarding.
                pred_is_pos = np.array([1 if p == positive else 0 for p in y_pred])
                pos_score = np.where(pred_is_pos == 1, conf, 1.0 - conf)
                auc = float(roc_auc_score(y_bin, pos_score))
    except Exception:
        auc = np.nan

    out = {
        "ACC": acc,
        "MCC": mcc,
        "AUC": auc,
        "N": int(len(valid)),
    }

    for label in sorted(set(y_true) | set(y_pred)):
        true_pos = y_true == label
        pred_pos = y_pred == label
        tp = int(np.sum(true_pos & pred_pos))
        fp = int(np.sum(~true_pos & pred_pos))
        fn = int(np.sum(true_pos & ~pred_pos))
        support = int(np.sum(true_pos))

        if support == 0:
            precision = np.nan
            recall = np.nan
            f1 = np.nan
        else:
            precision = tp / (tp + fp) if (tp + fp) else np.nan
            recall = tp / (tp + fn) if (tp + fn) else np.nan
            f1 = (
                2 * precision * recall / (precision + recall)
                if np.isfinite(precision) and np.isfinite(recall) and (precision + recall)
                else np.nan
            )
        display_label = str(label)
        out[f"F1 {display_label}"] = f1
        out[f"Recall {display_label}"] = recall
        out[f"Precision {display_label}"] = precision
        out[f"Support {display_label}"] = support

    return out


# -------------------------------------------------
# Model-row to args helper
# -------------------------------------------------

def _row_get(row: Dict[str, Any], *keys, default=None):
    for key in keys:
        if key in row and row.get(key) is not None:
            return row.get(key)
    return default


def _coerce_int_or_default(value, default=None):
    text = str(value or "").strip()
    if text == "" or text.lower() in {"none", "nan", "null"}:
        return default
    try:
        return int(float(text))
    except Exception:
        return default


def args_from_inference_row(base_args, row_dict: Dict[str, Any]):
    """
    Build a model args namespace from a leaderboard/inference row.

    Used by inference_results.py and ensemble.py.
    """
    try:
        args = copy.copy(base_args)
    except Exception:
        args = base_args

    # A row-specific args object must not inherit the sidebar-selected model/head.
    # Each caller applies the row/default head explicitly after this point.
    for attr in (
        "best_classifier_config",
        "classification_head_config",
        "classifier_head_config",
        "head_config",
        "classification_head_family",
        "learned_classifier_label",
        "n_aug",
        "prototype_strategy",
        "prototype_components",
        "prototypes_to_use",
        "n_neighbors",
        "siamese_inference",
    ):
        try:
            if hasattr(args, attr):
                delattr(args, attr)
        except Exception:
            pass

    row = dict(row_dict or {})
    row_log_path = _row_get(row, "Artifact Log Path", "Log Path", "source_run_log_path", "Source Run Path", "log_path")
    if row_log_path:
        try:
            from otitenet.app.utils import extract_params_from_log_path

            parsed = extract_params_from_log_path(row_log_path)
            for key, value in parsed.items():
                if value is not None and row.get(key) is None:
                    row[key] = value
        except Exception:
            pass

    if row_log_path:
        from pathlib import Path
        import json
        directory = Path(str(row_log_path))
        for candidate in (directory/'run_metadata.json', directory.parent/'run_metadata.json'):
            if candidate.is_file():
                metadata = json.loads(candidate.read_text())
                saved = {**metadata.get('args',{}), **metadata.get('optimized_params',{})}
                for key in ('new_size','normalize','n_aug','variant','path','seed','n_calibration','prototypes_to_use','classif_loss','dloss','fgsm','n_neighbors','train_datasets','valid_dataset','test_dataset'):
                    if key in saved:
                        setattr(args, key, saved[key])
                for key in ('embedding_version','base_resize_size','siamese_inference','matching_temperature','matching_metric'):
                    if key in saved:
                        row[key] = saved[key]
                break

    model_id = _row_get(row, "Registry ID", "DB Model ID", "model_id", "id")
    if model_id is None and "Registry ID" not in row:
        model_id = _row_get(row, "Model ID")
    if model_id is not None:
        try:
            args.model_id = int(model_id)
        except Exception:
            args.model_id = model_id

    mapping = {
        "siamese_inference": ("siamese_inference", "Siamese Inference"),
        "matching_temperature": ("matching_temperature", "Matching Temperature"),
        "matching_metric": ("matching_metric", "Matching Metric"),
        "embedding_version": ("embedding_version", "Embedding Version"),
        "base_resize_size": ("base_resize_size", "Base Resize Size"),
        "model_name": ("Model Name", "model_name", "Model"),
        "new_size": ("NSize", "nsize", "Size", "new_size"),
        "n_aug": ("N Aug", "N_Aug", "n_aug"),
        "variant": ("Variant", "variant"),
        "fgsm": ("FGSM", "fgsm"),
        "prototypes_to_use": ("Prototypes", "prototypes", "prototype"),
        "n_positives": ("NPos", "npos", "n_positives"),
        "n_negatives": ("NNeg", "nneg", "n_negatives"),
        "dloss": ("DLoss", "dloss"),
        "dist_fct": ("Dist_Fct", "dist_fct", "Dist"),
        "classif_loss": ("Classif_Loss", "classif_loss", "Loss"),
        "n_calibration": ("n_cal", "N_Calibration", "n_calibration", "N_Cal"),
        "normalize": ("Normalize", "normalize"),
        "n_neighbors": ("N_Neighbors", "n_neighbors"),
        "path": ("Path", "path", "Dataset", "Artifact Dataset", "Combo Dataset"),
        "task": ("Task", "task"),
        "log_path": ("Artifact Log Path", "Log Path", "source_run_log_path", "Source Run Path", "log_path"),
        "source_run_log_path": ("Source Run Path", "source_run_log_path", "Log Path"),
        "prototype_strategy": ("Proto_Strat", "prototype_strategy"),
        "prototype_components": ("Proto_Comp", "prototype_components"),
        "valid_mcc": ("Valid MCC", "valid_mcc"),
        "mcc": ("MCC", "mcc"),
        "valid_auc": ("Valid AUC", "Valid_AUC", "valid_auc"),
        "test_mcc": ("Test MCC", "Test_MCC", "test_mcc"),
        "test_auc": ("Test AUC", "Test_AUC", "test_auc"),
        "train_datasets": ("train_datasets", "Train Datasets"),
        "valid_dataset": ("valid_dataset", "Valid Dataset"),
        "test_dataset": ("test_dataset", "Test Dataset"),
        "split_config_key": ("split_config_key", "Split Config Key"),
        "train_encodings_path": ("train_encodings_path", "Train Encodings Path"),
        "valid_encodings_path": ("valid_encodings_path", "Valid Encodings Path"),
        "test_encodings_path": ("test_encodings_path", "Test Encodings Path"),
        "best_model_dir": ("Best Model Dir", "best_model_dir", "model_dir"),
    }
    row_path_value = _row_get(row, *mapping["path"])

    for attr, keys in mapping.items():
        value = _row_get(row, *keys)
        if value is None:
            continue

        if attr in {"new_size", "n_neighbors", "n_positives", "n_negatives", "prototype_components"}:
            fallback = {
                "new_size": 224,
                "n_neighbors": 1,
                "n_positives": 1,
                "n_negatives": 1,
                "prototype_components": 1,
            }.get(attr)
            value = _coerce_int_or_default(value, fallback)
            if value is None:
                continue
        elif attr in {"valid_mcc", "mcc", "valid_auc", "test_mcc", "test_auc"}:
            try:
                value = float(value)
            except Exception:
                pass
        elif attr == "path" and isinstance(value, str) and value and not os.path.isabs(value) and not value.startswith("data/"):
            value = os.path.join("data", value)

        setattr(args, attr, value)

    split_key = getattr(args, "split_config_key", None)
    if split_key and str(split_key).strip() not in {"", "None", "nan"}:
        args.split_config_in_path = True
        args._split_config_in_path = True

    # Some rows only have log_path, not path. Recover the model dataset from
    # the artifact path so preprocessing can use otite_ds_<N> as the first resize.
    path_text = str(getattr(args, "path", "") or "").strip()
    row_had_path = row_path_value is not None and str(row_path_value).strip().lower() not in {"", "none", "nan", "null"}
    if not row_had_path or not path_text or path_text.lower() in {"none", "nan", "null"}:
        try:
            from otitenet.app.utils import extract_params_from_log_path

            parsed = extract_params_from_log_path(getattr(args, "log_path", None) or row.get("Log Path") or "")
            dataset = parsed.get("Dataset")
            if dataset:
                args.path = dataset if os.path.isabs(str(dataset)) or str(dataset).startswith("data/") else os.path.join("data", str(dataset))
        except Exception:
            pass

    if not hasattr(args, "bs"):
        args.bs = 32
    if not hasattr(args, "groupkfold"):
        args.groupkfold = 1
    if not hasattr(args, "random_recs"):
        args.random_recs = 0
    if not hasattr(args, "task"):
        args.task = "otite"
    if not hasattr(args, "n_neighbors"):
        args.n_neighbors = 1
    if not hasattr(args, "prototypes_to_use"):
        args.prototypes_to_use = "class"
    if not hasattr(args, "prototype_strategy"):
        args.prototype_strategy = "mean"
    if not hasattr(args, "prototype_components"):
        args.prototype_components = 1
    if not hasattr(args, "siamese_inference"):
        args.siamese_inference = "knn"

    return args


# -------------------------------------------------
# Leakage-safe inference sample selection
# -------------------------------------------------

def unseen_evaluation_splits_for_args(args) -> Tuple[Dict[str, str], Optional[str], Optional[str]]:
    """Return filename -> split for samples not used in gradient training.

    Validation and test samples are both eligible for inference evaluation.
    The page reports them separately and together, while excluding ``train``.
    Missing split provenance fails closed.
    """
    raw_path = str(getattr(args, "path", "") or "").strip()
    if not raw_path:
        return {}, None, "model dataset path is missing"

    normalized = os.path.normpath(raw_path)
    candidates = []
    if os.path.basename(normalized).lower() == "infos.csv":
        candidates.append(normalized)
    else:
        candidates.append(os.path.join(normalized, "infos.csv"))
        if not os.path.isabs(normalized) and not normalized.startswith("data" + os.sep):
            candidates.append(os.path.join("data", normalized, "infos.csv"))

    infos_path = next((path for path in candidates if os.path.isfile(path)), None)
    if infos_path is None:
        return {}, None, f"no infos.csv found for model dataset: {raw_path}"

    try:
        infos = pd.read_csv(infos_path)
    except Exception as exc:
        return {}, infos_path, f"could not read split manifest: {exc}"

    required = {"name", "group"}
    missing = sorted(required - set(infos.columns))
    if missing:
        return {}, infos_path, f"split manifest is missing columns: {', '.join(missing)}"

    filename_groups = infos.assign(_filename=infos['name'].map(lambda x: os.path.basename(str(x)).casefold())).groupby('_filename')['group'].nunique()
    if filename_groups.gt(1).any():
        return {}, infos_path, "same image filename appears in multiple splits"
    groups = infos["group"].astype(str).str.strip().str.lower()
    eligible = infos.loc[groups.isin({"valid", "test"}), ["name", "group"]]
    split_by_name = {
        os.path.basename(str(row["name"]).strip()).casefold(): str(row["group"]).strip().lower()
        for _, row in eligible.dropna(subset=["name"]).iterrows()
        if str(row["name"]).strip()
    }
    if not split_by_name:
        return {}, infos_path, "split manifest contains no group=valid or group=test samples"
    return split_by_name, infos_path, None


def filter_paths_to_unseen_evaluation(
    image_paths: Iterable[str], args
) -> Tuple[List[str], Dict[str, str], Optional[str], Optional[str]]:
    """Keep valid+test image paths and return their split membership."""
    split_by_name, infos_path, error = unseen_evaluation_splits_for_args(args)
    if error:
        return [], {}, infos_path, error
    filtered = [
        path for path in image_paths
        if os.path.basename(str(path)).casefold() in split_by_name
    ]
    return filtered, split_by_name, infos_path, None


# Backward-compatible wrappers for callers outside the Inference page.
def untouched_test_filenames_for_args(args) -> Tuple[set[str], Optional[str], Optional[str]]:
    split_by_name, infos_path, error = unseen_evaluation_splits_for_args(args)
    return {name for name, split in split_by_name.items() if split == "test"}, infos_path, error


def filter_paths_to_untouched_test(image_paths: Iterable[str], args) -> Tuple[List[str], Optional[str], Optional[str]]:
    split_by_name, infos_path, error = unseen_evaluation_splits_for_args(args)
    if error:
        return [], infos_path, error
    test_names = {name for name, split in split_by_name.items() if split == "test"}
    return [path for path in image_paths if os.path.basename(str(path)).casefold() in test_names], infos_path, None


# -------------------------------------------------
# Analysis result normalization
# -------------------------------------------------

def normalize_analysis_result(result):
    """
    Normalize run_analysis_on_file(...) return shapes.

    Supported shapes:
      (pred_label, confidence)
      (pred_label, confidence, complete_log_path)
      (pred_label, confidence, complete_log_path, existing)
      (pred_label, confidence, complete_log_path, existing, gradcam_path)
    """
    if isinstance(result, dict):
        pred_label = result.get("pred_label", result.get("Prediction", result.get("prediction")))
        confidence = result.get("confidence", result.get("Confidence"))
        complete_log_path = result.get("complete_log_path", result.get("log_path", result.get("Log Path")))
        existing = result.get("existing", result.get("Existing"))
        gradcam_path = result.get("gradcam_path", result.get("Grad-CAM Path"))
        return pred_label, confidence, complete_log_path, existing, gradcam_path

    if not isinstance(result, (tuple, list)):
        raise ValueError(f"Unsupported analysis result type: {type(result)}")

    if len(result) < 2:
        raise ValueError(f"Analysis result has too few values: {len(result)}")

    pred_label = result[0]
    confidence = result[1]
    complete_log_path = result[2] if len(result) > 2 else None
    existing = result[3] if len(result) > 3 else None
    gradcam_path = result[4] if len(result) > 4 else None

    return pred_label, confidence, complete_log_path, existing, gradcam_path


# -------------------------------------------------
# Grad-CAM discovery
# -------------------------------------------------

def _strip_extension(filename: str) -> str:
    return os.path.splitext(os.path.basename(str(filename)))[0]


def find_inference_gradcam_images(log_path, filename, n_layers: int = 4) -> List[str]:
    """
    Find Grad-CAM images generated during inference/new analysis.

    Expected current layout:
      <log_path>/<base>/<base>_grad_cam_all_classes_layerX.png

    Also searches legacy/fallback patterns under log_path.
    """
    if not log_path or not filename:
        return []

    base = _strip_extension(filename)
    log_path = str(log_path).rstrip("/")

    roots = [
        log_path,
        os.path.join(log_path, base),
        os.path.join(log_path, "queries"),
        os.path.join(log_path, "queries", base),
    ]

    patterns = []

    for root in roots:
        patterns.extend(
            [
                os.path.join(root, f"{base}_grad_cam_all_classes_layer*.png"),
                os.path.join(root, f"*{base}*grad*cam*layer*.png"),
                os.path.join(root, f"*{base}*Grad*CAM*.png"),
                os.path.join(root, "**", f"{base}_grad_cam_all_classes_layer*.png"),
                os.path.join(root, "**", f"*{base}*grad*cam*.png"),
                os.path.join(root, "**", f"*{base}*Grad*CAM*.png"),
            ]
        )

    found = []

    for pattern in patterns:
        try:
            found.extend(glob.glob(pattern, recursive=True))
        except Exception:
            pass

    found = [
        p for p in found
        if os.path.isfile(p)
        and str(p).lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    ]

    # Deduplicate while preserving order.
    found = list(dict.fromkeys(found))

    def layer_key(path):
        name = os.path.basename(str(path)).lower()
        match = re.search(r"layer(\d+)", name)
        if match:
            return int(match.group(1))
        return -1

    found = sorted(found, key=layer_key)

    if n_layers is not None and int(n_layers) > 0 and len(found) > int(n_layers):
        found = found[-int(n_layers):]

    return found
