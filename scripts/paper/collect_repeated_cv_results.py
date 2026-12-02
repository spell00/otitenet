#!/usr/bin/env python3
"""Collect candidate predictions and repeated-CV summaries for one task."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score


CLASS_ORDER = ["Normal", "NotNormal", "Wax", "Tube"]
OPTUNA_PARAM_KEYS = (
    "model_name", "variant", "lr", "wd", "optimizer_type",
    "label_smoothing", "classif_loss", "dloss", "gamma", "dist_fct",
    "dmargin", "fgsm", "epsilon", "normalize", "n_aug", "bs", "new_size",
)


TAG_RE = re.compile(
    r"(?P<experiment>.+)_(?P<architecture>SIAMESE|CNN_MLP)_R(?P<repeat>\d+)_"
    r"CV(?P<fold>\d+)_P(?P<fraction>0p\d+)_S(?P<seed>\d+)$"
)
PATIENT_RE = re.compile(r"^(0*\d+)-[DG](?:\d+)?-", re.IGNORECASE)


def architecture_for_candidate(tag_architecture: str, metadata: dict, params: dict) -> str:
    """Return the reporting architecture using the app's model contract."""
    if str(tag_architecture).upper() == "CNN_MLP":
        return "cnn_mlp"
    optimized = metadata.get("optimized_params") or {}
    classif_loss = str(
        optimized.get("classif_loss", params.get("classif_loss", ""))
    ).strip().lower()
    dist_fct = str(
        optimized.get("dist_fct", params.get("dist_fct", ""))
    ).strip().lower()
    return "cnn_head" if classif_loss == "ce" and dist_fct == "none" else "siamese"


def head_for_candidate(architecture: str, metadata: dict, params: dict) -> str:
    """Identify the head that produced the saved prediction artifacts."""
    if architecture == "cnn_mlp":
        return "MLP"
    value = (
        metadata.get("learned_classifier_label")
        or metadata.get("best_head_name")
        or params.get("siamese_inference")
        or "original inference head"
    )
    labels = {
        "linearsvc": "Linear SVC",
        "linear_svc": "Linear SVC",
        "rbfsvc": "RBF SVC",
        "rbf_svc": "RBF SVC",
        "knn": "KNN",
    }
    normalized = str(value).strip()
    return labels.get(normalized.lower(), normalized)


def repeated_holdout_contract(output: Path) -> dict:
    """Load planned repeats, supports, and phases adjacent to an output folder."""
    contexts = sorted(output.parent.glob("run_*/run_context.json"))
    for path in reversed(contexts):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        return {
            "expected_repeats": int(payload.get("n_repeats", 0) or 0),
            "fractions": [str(value) for value in payload.get("fractions", [])],
            "phase_order": [str(value) for value in payload.get("phase_order", [])],
        }
    return {"expected_repeats": 0, "fractions": [], "phase_order": []}


def completed_scenario_tags(output: Path) -> set[str]:
    """Return scenario tags explicitly marked completed by the launcher.

    Prediction files are written throughout an Optuna scenario.  Without this
    gate, an active scenario can be mistaken for a completed repeat as soon as
    its first trial writes valid/test predictions.
    """
    catalogs = sorted(output.parent.glob("run_*/run_catalog.csv"))
    completed: set[str] = set()
    for path in catalogs:
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            continue
        if not {"run_tag", "status"}.issubset(frame.columns):
            continue
        rows = frame[frame["status"].astype(str).str.strip().str.lower().eq("completed")]
        completed.update(rows["run_tag"].dropna().astype(str))
    return completed


def metadata_for(prediction_path: Path, task_root: Path) -> dict:
    for directory in [prediction_path.parent, *prediction_path.parents]:
        if directory == task_root.parent:
            break
        for filename in ("run_metadata.json", "run_summary.json", "metrics.json"):
            path = directory / filename
            if path.exists():
                try:
                    payload = json.loads(path.read_text())
                except (OSError, json.JSONDecodeError):
                    continue
                params = (
                    payload.get("params") or payload.get("args") or {}
                    if isinstance(payload, dict) else {}
                )
                tag = params.get("run_tag") or payload.get("run_tag")
                if tag and TAG_RE.match(str(tag)):
                    # Variant-level metrics.json has the predictions' exact head/
                    # variant metrics, but the Optuna trial identity and sampled
                    # parameters live in the run-root run_metadata.json.  Merge
                    # those args instead of dropping trial_index/hyperparameters.
                    if filename == "metrics.json":
                        for ancestor in directory.parents:
                            if ancestor == task_root.parent:
                                break
                            run_metadata_path = ancestor / "run_metadata.json"
                            if not run_metadata_path.exists():
                                continue
                            try:
                                run_metadata = json.loads(run_metadata_path.read_text())
                            except (OSError, json.JSONDecodeError):
                                continue
                            run_args = run_metadata.get("args", {}) if isinstance(run_metadata, dict) else {}
                            if isinstance(run_args, dict):
                                params = {**run_args, **params}
                            break
                    payload["_params"] = params
                    payload["_metadata_path"] = str(path)
                    return payload
    return {}


def normalized_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    aliases = {
        "label": ("label", "true_label"),
        "pred": ("pred", "pred_label"),
        "name": ("name", "filename"),
    }
    out = pd.DataFrame(index=frame.index)
    for target, choices in aliases.items():
        source = next((column for column in choices if column in frame), None)
        if source is None:
            raise ValueError(f"{path} has no {target} column")
        out[target] = frame[source].astype(str)
    probability_columns = [column for column in frame if column.startswith("probs_")]
    for column in probability_columns:
        out[column] = pd.to_numeric(frame[column], errors="coerce")
    return out


def metrics(frame: pd.DataFrame) -> dict[str, float]:
    multiclass_truth = frame["label"].astype(str)
    multiclass_pred = frame["pred"].astype(str)
    truth = multiclass_truth.eq("NotNormal").astype(int)
    pred = multiclass_pred.eq("NotNormal").astype(int)
    tp = int(((truth == 1) & (pred == 1)).sum())
    tn = int(((truth == 0) & (pred == 0)).sum())
    fp = int(((truth == 0) & (pred == 1)).sum())
    fn = int(((truth == 1) & (pred == 0)).sum())
    auc = np.nan
    if "probs_NotNormal" in frame and truth.nunique() == 2:
        scores = pd.to_numeric(frame["probs_NotNormal"], errors="coerce")
        if scores.notna().all():
            auc = float(roc_auc_score(truth, scores))
    return {
        "mcc": float(matthews_corrcoef(multiclass_truth, multiclass_pred)),
        "auc": auc,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "n_samples": len(frame),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def patient_cluster_interval(
    frame: pd.DataFrame, metric_name: str, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float]:
    patients = frame["patient_id"].dropna().unique()
    if len(patients) < 2 or n_bootstrap < 1:
        return np.nan, np.nan
    grouped = {patient: group for patient, group in frame.groupby("patient_id")}
    values = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        boot = pd.concat([grouped[patient] for patient in sampled], ignore_index=True)
        value = metrics(boot)[metric_name]
        if np.isfinite(value):
            values.append(value)
    if not values:
        return np.nan, np.nan
    return tuple(float(value) for value in np.percentile(values, [2.5, 97.5]))


def save_confusion_matrix(frame: pd.DataFrame, path: Path, title: str) -> None:
    matrix = confusion_matrix(frame["label"], frame["pred"], labels=CLASS_ORDER)
    pd.DataFrame(matrix, index=CLASS_ORDER, columns=CLASS_ORDER).to_csv(path.with_suffix(".csv"))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axis = plt.subplots(figsize=(5.2, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(CLASS_ORDER)), CLASS_ORDER, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASS_ORDER)), CLASS_ORDER)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(figure)


def paired_patient_bootstrap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    metric_name: str,
    rng: np.random.Generator,
    n_bootstrap: int,
) -> tuple[float, float, float]:
    shared = sorted(set(left["patient_id"].dropna()) & set(right["patient_id"].dropna()))
    if len(shared) < 2:
        return np.nan, np.nan, np.nan
    left_groups = {patient: group for patient, group in left.groupby("patient_id")}
    right_groups = {patient: group for patient, group in right.groupby("patient_id")}
    deltas = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(shared, size=len(shared), replace=True)
        left_boot = pd.concat([left_groups[patient] for patient in sampled], ignore_index=True)
        right_boot = pd.concat([right_groups[patient] for patient in sampled], ignore_index=True)
        delta = metrics(left_boot)[metric_name] - metrics(right_boot)[metric_name]
        if np.isfinite(delta):
            deltas.append(float(delta))
    if not deltas:
        return np.nan, np.nan, np.nan
    low, high = np.percentile(deltas, [2.5, 97.5])
    p_two_sided = 2 * min(np.mean(np.asarray(deltas) <= 0), np.mean(np.asarray(deltas) >= 0))
    return float(low), float(high), float(min(1.0, p_two_sided))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--logs-root", type=Path, default=Path("logs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260828)
    parser.add_argument("--split-coverage", type=Path)
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip confusion-matrix rendering for fast in-progress refreshes.",
    )
    args = parser.parse_args()
    task_root = args.logs_root / args.task
    args.output.mkdir(parents=True, exist_ok=True)
    contract = repeated_holdout_contract(args.output)
    completed_tags = completed_scenario_tags(args.output)

    prediction_rows: list[pd.DataFrame] = []
    score_rows: list[dict] = []
    for valid_path in sorted(task_root.rglob("valid_predictions.csv")):
        test_path = valid_path.with_name("test_predictions.csv")
        if not test_path.exists():
            continue
        metadata = metadata_for(valid_path, task_root)
        params = metadata.get("_params", {})
        tag = str(params.get("run_tag") or metadata.get("run_tag") or "")
        match = TAG_RE.match(tag)
        if not match:
            continue
        if completed_tags and tag not in completed_tags:
            continue
        fields = match.groupdict()
        architecture = architecture_for_candidate(fields["architecture"], metadata, params)
        candidate_id = str(valid_path.parent.relative_to(task_root))
        optimized_params = metadata.get("optimized_params") or params.get("optimized_params") or {
            key: params[key] for key in OPTUNA_PARAM_KEYS if key in params
        }
        if not isinstance(optimized_params, dict):
            optimized_params = {}
        hparams = json.dumps(optimized_params, sort_keys=True)
        common = {
            "candidate_id": candidate_id,
            "run_tag": tag,
            "architecture": architecture,
            "head": head_for_candidate(architecture, metadata, params),
            "repeat": int(fields["repeat"]),
            "fold": int(fields["fold"]),
            "fraction": fields["fraction"],
            "seed": int(fields["seed"]),
            "trial_index": params.get("trial_index", metadata.get("trial_index")),
            "n_calibration": params.get("n_calibration", metadata.get("n_calibration")),
            "variant": metadata.get("variant", valid_path.parent.name),
            "metadata_path": metadata.get("_metadata_path", ""),
            "hparams": hparams,
        }
        for split, path in (("valid", valid_path), ("test", test_path)):
            frame = normalized_predictions(path)
            frame.insert(0, "split", split)
            for key, value in reversed(common.items()):
                frame.insert(0, key, value)
            frame["patient_id"] = frame["name"].map(
                lambda name: f"patient_{int(PATIENT_RE.match(name).group(1))}"
                if PATIENT_RE.match(name) else pd.NA
            )
            prediction_rows.append(frame)
            score_rows.append({**common, "split": split, **metrics(frame)})

    if not prediction_rows:
        raise SystemExit(f"No completed prediction pairs found under {task_root}")
    candidates = pd.concat(prediction_rows, ignore_index=True)
    candidate_scores = pd.DataFrame(score_rows)
    candidates.to_csv(args.output / "all_candidate_predictions.csv", index=False)
    candidate_scores.to_csv(args.output / "all_candidate_scores.csv", index=False)

    selected_scores: list[dict] = []
    selected_predictions: list[pd.DataFrame] = []
    valid_scores = candidate_scores[candidate_scores["split"].eq("valid")]
    group = ["architecture", "repeat", "fold", "fraction"]
    expected_repeats = int(contract.get("expected_repeats", 0) or 0)
    for selection_metric in ("mcc", "auc"):
        eligible = valid_scores.dropna(subset=[selection_metric, "trial_index"]).copy()
        eligible["trial_index"] = pd.to_numeric(eligible["trial_index"], errors="coerce")
        eligible = eligible.dropna(subset=["trial_index"])
        # Within a shared Optuna trial, compare_all may write multiple variants.
        # Choose the best variant inside each repeat, then rank the *trial* by
        # the mean across its complete R1..Rn set.  Never mix trial identities
        # merely because different candidates won different repeats.
        trial_repeat_group = ["architecture", "fraction", "trial_index", "repeat", "fold"]
        ranked = eligible.sort_values(
            trial_repeat_group + [selection_metric, "candidate_id"],
            ascending=[True, True, True, True, True, False, True],
        )
        per_trial_repeat = ranked.drop_duplicates(trial_repeat_group, keep="first")
        complete_trial_rows = []
        for trial_keys, trial_frame in per_trial_repeat.groupby(
            ["architecture", "fraction", "trial_index"], sort=True
        ):
            repeats = sorted(trial_frame["repeat"].astype(int).tolist())
            required = expected_repeats or max(repeats, default=0)
            if required <= 0 or repeats != list(range(1, required + 1)):
                continue
            if len(trial_frame) != required:
                continue
            complete_trial_rows.append({
                "architecture": trial_keys[0],
                "fraction": trial_keys[1],
                "trial_index": trial_keys[2],
                "trial_mean": float(pd.to_numeric(trial_frame[selection_metric], errors="coerce").mean()),
            })
        complete_trials = pd.DataFrame(complete_trial_rows)
        if complete_trials.empty:
            continue
        best_trials = (
            complete_trials.sort_values(
                ["architecture", "fraction", "trial_mean", "trial_index"],
                ascending=[True, True, False, True],
            )
            .drop_duplicates(["architecture", "fraction"], keep="first")
        )
        winners = per_trial_repeat.merge(
            best_trials[["architecture", "fraction", "trial_index"]],
            on=["architecture", "fraction", "trial_index"],
            how="inner",
        )
        for winner in winners.to_dict("records"):
            test = candidates[
                candidates["candidate_id"].eq(winner["candidate_id"])
                & candidates["split"].eq("test")
            ].copy()
            test["selection_metric"] = selection_metric
            selected_predictions.append(test)
            valid_metric_values = metrics(
                candidates[
                    candidates["candidate_id"].eq(winner["candidate_id"])
                    & candidates["split"].eq("valid")
                ]
            )
            test_metric_values = metrics(test)
            selected_scores.append({
                **{key: winner[key] for key in group},
                "selection_metric": selection_metric,
                "candidate_id": winner["candidate_id"],
                "trial_index": int(winner["trial_index"]),
                "head": winner.get("head"),
                "n_calibration": winner.get("n_calibration"),
                "hparams": winner.get("hparams", "{}"),
                **test_metric_values,
                **{f"valid_{key}": value for key, value in valid_metric_values.items()},
            })
    fold_scores = pd.DataFrame(selected_scores)
    oof = pd.concat(selected_predictions, ignore_index=True)
    fold_scores.to_csv(args.output / "selected_fold_scores.csv", index=False)
    oof.to_csv(args.output / "selected_predictions.csv", index=False)
    # Backward-compatible filename; these are pooled repeated-holdout predictions,
    # not statistically independent out-of-fold observations.
    oof.to_csv(args.output / "selected_oof_predictions.csv", index=False)
    gap_columns = ["mcc", "auc", "sensitivity", "specificity"]
    validation_test_gaps = fold_scores.copy()
    for metric_name in gap_columns:
        validation_test_gaps[f"{metric_name}_valid_minus_test"] = (
            validation_test_gaps[f"valid_{metric_name}"] - validation_test_gaps[metric_name]
        )
    validation_test_gaps.to_csv(args.output / "validation_test_gaps.csv", index=False)

    repeat_rows: list[dict] = []
    repeat_group = ["architecture", "fraction", "selection_metric", "repeat"]
    for keys, frame in oof.groupby(repeat_group, sort=True):
        duplicates = frame["name"].duplicated().sum()
        if duplicates:
            raise ValueError(f"{keys}: {duplicates} duplicate test samples in pooled OOF data")
        calibration = pd.to_numeric(frame.get("n_calibration"), errors="coerce").dropna()
        heads = sorted(set(frame["head"].dropna().astype(str))) if "head" in frame else []
        selected_folds = fold_scores.copy()
        for column, value in zip(repeat_group, keys):
            selected_folds = selected_folds[selected_folds[column].eq(value)]
        repeat_row = {
            **dict(zip(repeat_group, keys)),
            "head": heads[0] if len(heads) == 1 else " | ".join(heads),
            "trial_index": int(pd.to_numeric(frame["trial_index"], errors="coerce").dropna().iloc[0]),
            "n_calibration": int(calibration.iloc[0]) if not calibration.empty else np.nan,
            "hparams": (frame["hparams"].dropna().iloc[0] if "hparams" in frame and not frame["hparams"].dropna().empty else "{}"),
            **metrics(frame),
        }
        for metric_name in ("mcc", "auc", "sensitivity", "specificity"):
            valid_values = pd.to_numeric(
                selected_folds.get(f"valid_{metric_name}"), errors="coerce"
            ).dropna()
            repeat_row[f"valid_{metric_name}"] = (
                float(valid_values.mean()) if not valid_values.empty else np.nan
            )
        repeat_rows.append(repeat_row)
    repeat_scores = pd.DataFrame(repeat_rows)
    repeat_scores.to_csv(args.output / "repeat_scores.csv", index=False)

    summary_rows = []
    rng = np.random.default_rng(args.bootstrap_seed)
    summary_group = ["architecture", "fraction", "selection_metric"]
    for keys, frame in repeat_scores.groupby(summary_group, sort=True):
        row = dict(zip(summary_group, keys))
        ordered = frame.sort_values("repeat")
        selected_folds = fold_scores.copy()
        for column, value in zip(summary_group, keys):
            selected_folds = selected_folds[selected_folds[column].eq(value)]
        selected_folds = selected_folds.sort_values(["repeat", "fold"])
        row["n_fold_evaluations"] = int(len(selected_folds))
        row["fold_ids"] = json.dumps(
            [
                f"R{int(item.repeat)}F{int(item.fold)}"
                for item in selected_folds[["repeat", "fold"]].itertuples(index=False)
            ]
        )
        repeat_ids = ordered["repeat"].dropna().astype(int).tolist()
        expected_repeats = int(contract.get("expected_repeats", 0) or 0)
        if expected_repeats <= 0:
            expected_repeats = max(repeat_ids, default=len(repeat_ids))
        # A metric-specific winner is eligible only when that metric exists
        # for every planned repeat.  In particular, ROC AUC is mathematically
        # undefined for a single-class split; such a repeat is unavailable for
        # AUC selection rather than silently omitted from the mean.
        required_metric = pd.to_numeric(
            ordered.get(f"valid_{selection_metric}"), errors="coerce"
        )
        if (
            expected_repeats <= 0
            or len(ordered) != expected_repeats
            or repeat_ids != list(range(1, expected_repeats + 1))
            or required_metric.isna().any()
        ):
            continue
        required_columns = [
            f"valid_{metric}" for metric in ("mcc", "auc", "sensitivity", "specificity")
        ] + [metric for metric in ("mcc", "auc", "sensitivity", "specificity")]
        if any(
            column not in selected_folds
            or pd.to_numeric(selected_folds[column], errors="coerce").notna().sum() != expected_repeats
            for column in required_columns
        ):
            continue
        row["n_repeats"] = int(frame["repeat"].nunique())
        row["expected_repeats"] = expected_repeats
        row["completed_repeat_ids"] = json.dumps(repeat_ids)
        row["missing_repeat_ids"] = json.dumps(
            [repeat for repeat in range(1, expected_repeats + 1) if repeat not in repeat_ids]
        )
        head_map = {
            f"R{int(item.repeat)}": str(item.head)
            for item in ordered[["repeat", "head"]].itertuples(index=False)
        }
        row["head"] = next(iter(set(head_map.values()))) if len(set(head_map.values())) == 1 else "Mixed"
        trial_ids = pd.to_numeric(ordered.get("trial_index"), errors="coerce").dropna().astype(int).unique().tolist()
        if len(trial_ids) != 1:
            continue
        row["trial_index"] = trial_ids[0]
        row["head_by_repeat"] = json.dumps(head_map, sort_keys=True)
        hparams_by_repeat = {}
        for item in ordered[["repeat", "hparams"]].itertuples(index=False):
            try:
                hparams_by_repeat[f"R{int(item.repeat)}"] = json.loads(item.hparams)
            except (TypeError, json.JSONDecodeError):
                hparams_by_repeat[f"R{int(item.repeat)}"] = {}
        row["hparams_by_repeat"] = json.dumps(hparams_by_repeat, sort_keys=True)
        unique_hparams = {json.dumps(value, sort_keys=True) for value in hparams_by_repeat.values()}
        row["hparams"] = next(iter(unique_hparams)) if len(unique_hparams) == 1 else row["hparams_by_repeat"]
        row["inference_train_images"] = json.dumps(
            ordered["n_calibration"].dropna().astype(int).tolist()
        )
        for metric_name in ("mcc", "auc", "sensitivity", "specificity"):
            for split_prefix, source_column in (
                ("valid", f"valid_{metric_name}"),
                ("test", metric_name),
            ):
                fold_values = pd.to_numeric(
                    selected_folds.get(source_column), errors="coerce"
                ).dropna().astype(float).tolist()
                row[f"{split_prefix}_{metric_name}_fold_scores"] = json.dumps(fold_values)
                row[f"{split_prefix}_{metric_name}_fold_mean"] = (
                    float(np.mean(fold_values)) if fold_values else np.nan
                )
                row[f"{split_prefix}_{metric_name}_fold_std"] = (
                    float(np.std(fold_values, ddof=1)) if len(fold_values) > 1 else np.nan
                )
                values = ordered[source_column].dropna().astype(float).tolist()
                row[f"{split_prefix}_{metric_name}_scores"] = json.dumps(values)
                row[f"{split_prefix}_{metric_name}_mean"] = (
                    float(np.mean(values)) if values else np.nan
                )
                row[f"{split_prefix}_{metric_name}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
                )
            # Backward-compatible test aliases for downstream paper scripts.
            row[f"{metric_name}_scores"] = row[f"test_{metric_name}_scores"]
            row[f"{metric_name}_mean"] = row[f"test_{metric_name}_mean"]
            row[f"{metric_name}_std"] = row[f"test_{metric_name}_std"]
            row[f"{metric_name}_fold_scores"] = row[f"test_{metric_name}_fold_scores"]
            row[f"{metric_name}_fold_mean"] = row[f"test_{metric_name}_fold_mean"]
            row[f"{metric_name}_fold_std"] = row[f"test_{metric_name}_fold_std"]
            selected = oof[
                oof["architecture"].eq(keys[0])
                & oof["fraction"].eq(keys[1])
                & oof["selection_metric"].eq(keys[2])
            ]
            low, high = patient_cluster_interval(
                selected, metric_name, rng, args.bootstrap
            )
            row[f"{metric_name}_ci95_low"] = low
            row[f"{metric_name}_ci95_high"] = high
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output / "summary_scores.csv", index=False)
    (args.output / "score_arrays.json").write_text(
        json.dumps(summary_rows, indent=2, allow_nan=True) + "\n"
    )

    if not args.skip_plots:
        confusion_root = args.output / "confusion_matrices"
        confusion_root.mkdir(exist_ok=True)
        for keys, frame in oof.groupby(
            ["architecture", "fraction", "selection_metric"], sort=True
        ):
            architecture, fraction, selection_metric = keys
            stem = confusion_root / f"{architecture}_{fraction}_{selection_metric}_aggregate"
            save_confusion_matrix(
                frame,
                stem,
                f"{architecture} {fraction} {selection_metric}, all held-out fold predictions",
            )

    comparison_rows = []
    comparison_rng = np.random.default_rng(args.bootstrap_seed + 1)
    for selection_metric in sorted(oof["selection_metric"].unique()):
        selected = oof[oof["selection_metric"].eq(selection_metric)]
        # Architecture comparisons are paired within support level.
        for fraction, fraction_frame in selected.groupby("fraction"):
            architectures = sorted(fraction_frame["architecture"].unique())
            if len(architectures) == 2:
                left_name, right_name = architectures
                left = fraction_frame[fraction_frame["architecture"].eq(left_name)]
                right = fraction_frame[fraction_frame["architecture"].eq(right_name)]
                for metric_name in gap_columns:
                    low, high, p_value = paired_patient_bootstrap(
                        left, right, metric_name, comparison_rng, args.bootstrap
                    )
                    comparison_rows.append({
                        "selection_metric": selection_metric,
                        "comparison": "architecture",
                        "fraction": fraction,
                        "left": left_name,
                        "right": right_name,
                        "metric": metric_name,
                        "delta": metrics(left)[metric_name] - metrics(right)[metric_name],
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_two_sided": p_value,
                    })
        # Support comparisons use 0p0 as the prespecified reference.
        for architecture, architecture_frame in selected.groupby("architecture"):
            baseline = architecture_frame[architecture_frame["fraction"].eq("0p0")]
            if baseline.empty:
                continue
            for fraction in sorted(set(architecture_frame["fraction"]) - {"0p0"}):
                support = architecture_frame[architecture_frame["fraction"].eq(fraction)]
                for metric_name in gap_columns:
                    low, high, p_value = paired_patient_bootstrap(
                        support, baseline, metric_name, comparison_rng, args.bootstrap
                    )
                    comparison_rows.append({
                        "selection_metric": selection_metric,
                        "comparison": "support_vs_0p0",
                        "architecture": architecture,
                        "fraction": fraction,
                        "left": fraction,
                        "right": "0p0",
                        "metric": metric_name,
                        "delta": metrics(support)[metric_name] - metrics(baseline)[metric_name],
                        "ci95_low": low,
                        "ci95_high": high,
                        "p_two_sided": p_value,
                    })
    pd.DataFrame(comparison_rows).to_csv(args.output / "bootstrap_comparisons.csv", index=False)

    if args.split_coverage:
        coverage = pd.read_csv(args.split_coverage)
        coverage.to_csv(args.output / "patient_split_coverage.csv", index=False)
        if "test" not in coverage or int(coverage["test"].min()) < 1:
            raise ValueError("Split coverage does not test every image at least once")
        if "valid" not in coverage or int(coverage["valid"].min()) < 1:
            raise ValueError("Split coverage does not validate every image at least once")
    print(f"Wrote {len(candidate_scores)} candidate split scores and {len(repeat_scores)} repeat scores to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
