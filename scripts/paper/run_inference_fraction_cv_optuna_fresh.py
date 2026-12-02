#!/usr/bin/env python3
"""Run fresh Siamese and CNN/MLP Optuna studies for repeated 60/20/20 holdouts.

Each fraction gets one Optuna study. Every trial is evaluated on all five repeated
holdouts with identical sampled hyperparameters, and the study objective is the
mean validation MCC across those five holdouts.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / ".conda/bin/python"
TASK = "four_classes_220726"


def quoted(command: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in command)


def append_catalog(path: Path, row: dict[str, object]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def common(scenario: pd.Series, args: argparse.Namespace, tag: str) -> list[str]:
    dataset_path = Path(str(scenario.dataset_path))
    if not dataset_path.is_absolute():
        dataset_path = ROOT / dataset_path
    return [
        "--path", str(dataset_path),
        "--task", args.task,
        "--train_datasets", "from_infos_csv",
        "--valid_dataset", "from_infos_csv",
        "--test_dataset", "from_infos_csv",
        "--groupkfold", "1",
        "--n_calibration", str(int(scenario.inference_train)),
        "--seed", str(int(args.seed)),
        "--n_trials", str(args.n_trials),
        "--n_epochs", str(args.n_epochs),
        "--early_stop", str(args.early_stop),
        "--num_workers", str(args.num_workers),
        "--run_tag", tag,
        "--reset_opt_state", str(int(args.reset_opt_state)),
        "--repeat_manifest", str(args.scenario_manifest.resolve()),
        "--repeat_label", str(scenario.scenario_label),
        "--n_repeats", str(args.n_repeats),
    ]


def siamese_command(scenario: pd.Series, args: argparse.Namespace, variant="siamese") -> tuple[str, list[str]]:
    tag = (
        f"{args.experiment_name}_SIAMESE_"
        f"P{scenario.scenario_label}_"
        f"S{int(args.seed)}"
    )
    command = [
        str(PYTHON), "-m", "otitenet.train.train_triplet_new",
        *common(scenario, args, tag),
        "--exp_id", f"{args.experiment_name}_siamese",
        "--calibration_preassigned_train", "1",
        "--kind", "siamese",
        "--model_name", "resnet18",
        "--new_size", "64",
        "--bs", str(args.siamese_batch_size),
        "--prototypes_to_use", "None",
        "--normalize", "None",
        "--siamese_inference", "knn",
        "--auto_select_k", "1",
        "--log_dvclive", "1",
        "--dvclive_save_dvc_exp", "1",
        "--dvclive_monitor_system", "0",
        "--log_comet", "0",
        "--log_mlflow", "0",
        "--heavy_best_analysis", "0",
        "--run_explainability", "0",
        "--epoch_progress", "1",
        "--amp", "1",
        "--amp_dtype", "bf16",
    ]
    if variant == "matching_networks":
        for flag, value in (("--prototypes_to_use", "no"), ("--siamese_inference", "matching_networks"), ("--auto_select_k", "0")):
            command[command.index(flag)+1] = value
        command += ["--classif_loss", "matching_nll", "--support_final_epochs", "0"]
    return tag, command


def cnn_command(scenario: pd.Series, args: argparse.Namespace) -> tuple[str, list[str]]:
    tag = (
        f"{args.experiment_name}_CNN_MLP_"
        f"P{scenario.scenario_label}_"
        f"S{int(args.seed)}"
    )
    command = [
        str(PYTHON), "-m", "otitenet.train.train_cnn_mlp_compare",
        *common(scenario, args, tag),
        "--exp_id", f"{args.experiment_name}_cnn_mlp",
        "--new_size", "64",
        "--bs", str(args.cnn_batch_size),
        "--compare_all", "0", "--variant", "cnn_transfer",
        "--amp", "1",
        "--amp_dtype", "bf16",
        "--log_mlflow", "0",
        "--verbose", "1",
    ]
    return tag, command


def validate_scenarios(scenarios: pd.DataFrame, n_splits: int, n_repeats: int) -> None:
    required = {
        "repeat", "repeat_seed", "fold_in_repeat", "cv_run",
        "valid_fold", "test_fold", "scenario_label",
        "scenario_fraction", "target_inference_train", "inference_train", "dataset_path",
    }
    missing = required.difference(scenarios.columns)
    if missing:
        raise ValueError(f"Scenario manifest is missing columns: {sorted(missing)}")
    # design = str(scenarios.get("split_design", pd.Series(["legacy_rotating_cv"])).iloc[0])
    design = 'repeated_holdout'
    if design != "repeated_holdout":
        raise ValueError(
            "This runner now expects split_design=repeated_holdout: one independent "
            "60/20/20 split per repeat. Regenerate the scenario manifest with the "
            "updated prepare_inference_fraction_cv_scenarios.py."
        )
    repeated_holdout = True
    folds_per_repeat = 1
    first = scenarios[
        scenarios["repeat"].eq(1) & scenarios["fold_in_repeat"].eq(1)
    ]
    labels = first["scenario_label"].astype(str).tolist()
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Scenario labels must be non-empty and unique within each CV run")
    if len(scenarios) != n_repeats * folds_per_repeat * len(labels):
        raise ValueError(
            f"Expected {n_repeats * folds_per_repeat * len(labels)} scenarios, got {len(scenarios)}"
        )
    expected_targets = first["target_inference_train"].astype(int).tolist()
    expected_repeat_seeds = {repeat: scenarios[scenarios["repeat"].eq(repeat)]["repeat_seed"].unique() for repeat in range(1, n_repeats + 1)}
    if any(len(seeds) != 1 for seeds in expected_repeat_seeds.values()):
        print(len(seeds) for seeds in expected_repeat_seeds.values())
        print(seeds for seeds in expected_repeat_seeds.values())
        raise ValueError("Each repetition must use exactly one split/training seed")
    if len({int(seeds[0]) for seeds in expected_repeat_seeds.values()}) != n_repeats:
        raise ValueError("Repetition seeds must be unique")
    for repeat in range(1, n_repeats + 1):
        for fold in range(1, folds_per_repeat + 1):
            subset = scenarios[
                scenarios["repeat"].eq(repeat)
                & scenarios["fold_in_repeat"].eq(fold)
            ]
            if subset["scenario_label"].astype(str).tolist() != labels:
                raise ValueError(f"Unexpected fraction order for repeat {repeat}, fold {fold}")
            if subset["target_inference_train"].astype(int).tolist() != expected_targets:
                raise ValueError(f"Unexpected calibration targets for repeat {repeat}, fold {fold}")
            if repeated_holdout:
                valid_folds = subset["valid_fold"].astype(int).unique()
                test_folds = subset["test_fold"].astype(int).unique()
                allowed_folds = range(1, 6) if n_splits == 1 else range(1, n_splits + 1)
                if (
                    len(valid_folds) != 1
                    or len(test_folds) != 1
                    or int(valid_folds[0]) == int(test_folds[0])
                    or int(valid_folds[0]) not in allowed_folds
                    or int(test_folds[0]) not in allowed_folds
                ):
                    raise ValueError(f"Invalid repeated-holdout split for repeat {repeat}")
                if "split_manifest_sha256" in subset and subset["split_manifest_sha256"].nunique() != 1:
                    raise ValueError(f"Split changed across support levels for repeat {repeat}")
            else:
                expected_test = fold % n_splits + 1
                if not subset["valid_fold"].eq(fold).all() or not subset["test_fold"].eq(expected_test).all():
                    raise ValueError(f"Invalid validation/test rotation for repeat {repeat}, fold {fold}")
            for path in subset["dataset_path"]:
                dataset_path = Path(str(path))
                if not dataset_path.is_absolute():
                    dataset_path = ROOT / dataset_path
                if not (dataset_path / "infos.csv").exists():
                    raise FileNotFoundError(dataset_path / "infos.csv")


def child_run_tag(tag: str, repeat: pd.Series) -> str:
    """Build the tag consumed by collect_repeated_cv_results.py."""
    prefix = tag.rsplit("_P", 1)[0]
    return (
        f"{prefix}_R{int(repeat['cv_run'])}_CV1"
        f"_P{repeat.scenario_label}_S{int(repeat.repeat_seed)}"
    )


def run_one(
    phase: str,
    scenario: pd.Series,
    command: list[str],
    tag: str,
    output: Path,
    catalog: Path,
    env: dict[str, str],
    dry_run: bool,
) -> int:
    key = (
        f"{phase}_r{int(scenario['repeat'])}_holdout_{scenario.scenario_label}"
    )
    log = output / "logs" / f"{key}.log"
    base = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "repeat": int(scenario["repeat"]),
        "repeat_seed": int(scenario.repeat_seed),
        "fold_in_repeat": int(scenario.fold_in_repeat),
        "cv_run": int(scenario.cv_run),
        "valid_fold": int(scenario.valid_fold),
        "test_fold": int(scenario.test_fold),
        "scenario_fraction": float(scenario.scenario_fraction),
        "scenario_label": str(scenario.scenario_label),
        "n_calibration": int(scenario.inference_train),
        "run_tag": tag,
        "status": "planned",
        "log": str(log.relative_to(output)),
        "command": quoted(command),
    }
    append_catalog(catalog, base)
    print(f"\n=== {key}: {tag} ===", flush=True)
    task = command[command.index("--task") + 1] if "--task" in command else "unknown"
    progress_file = (
        ROOT / "logs" / "progresses" / str(task) / "csv"
        / f"{tag}_{task}_repeat_progress.csv"
    )
    print(f"Repeat/trial progress CSV: {progress_file}", flush=True)
    if dry_run:
        return 0
    with log.open("w") as handle:
        handle.write(f"$ {quoted(command)}\n\n")
        handle.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            handle.flush()
        return_code = process.wait()
    status = "completed" if return_code == 0 else f"failed:{return_code}"
    append_catalog(
        catalog,
        {
            **base,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
        },
    )
    # Record the actual five child run tags so the collector can gate
    # prediction artifacts on completion of the aggregate command.
    if return_code == 0 and "--repeat_manifest" in command:
        manifest = Path(command[command.index("--repeat_manifest") + 1])
        repeated = pd.read_csv(manifest, dtype={"scenario_label": str})
        repeated = repeated[repeated["scenario_label"].eq(str(scenario.scenario_label))]
        for _, repeat in repeated.sort_values("cv_run").iterrows():
            append_catalog(
                catalog,
                {
                    **base,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "repeat": int(repeat["repeat"]),
                    "repeat_seed": int(repeat["repeat_seed"]),
                    "fold_in_repeat": int(repeat["fold_in_repeat"]),
                    "cv_run": int(repeat["cv_run"]),
                    "valid_fold": int(repeat["valid_fold"]),
                    "test_fold": int(repeat["test_fold"]),
                    "run_tag": child_run_tag(tag, repeat),
                    "status": status,
                },
            )
    return return_code


def collect_task_results(
    args: argparse.Namespace,
    destination: Path,
    *,
    bootstrap: int,
    skip_plots: bool,
) -> bool:
    """Refresh task-level repeat aggregates without interrupting training."""
    command = [
        str(PYTHON),
        str(ROOT / "scripts/paper/collect_repeated_cv_results.py"),
        "--task", str(args.task),
        "--output", str(destination),
        "--bootstrap", str(int(bootstrap)),
        "--bootstrap-seed", str(int(args.seed)),
    ]
    coverage = Path(str(args.scenario_manifest).replace("_scenarios.csv", "_coverage.csv"))
    if coverage.exists():
        command.extend(["--split-coverage", str(coverage)])
    if skip_plots:
        command.append("--skip-plots")
    print(f"\n=== Refresh repeated-holdout summary ===\n$ {quoted(command)}", flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode:
        print(
            f"Summary refresh deferred (collector exit {completed.returncode}); training continues.",
            flush=True,
        )
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-manifest", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "paper_outputs/inference_fraction_cv_fresh_optuna",
    )
    parser.add_argument(
        "--n-splits", type=int, choices=(1, 5), default=1,
        help="Use 1 for repeated 60/20/20 holdouts; 5 is legacy rotating CV.",
    )
    parser.add_argument(
        "--n-repeats", type=int, default=5,
        help="Number of independent 60/20/20 holdouts (not folds-times-repeats).",
    )
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--n-epochs", type=int, default=5, help="Training epochs per Optuna trial")
    parser.add_argument("--early-stop", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--siamese-batch-size", type=int, default=64)
    parser.add_argument("--cnn-batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", default=TASK)
    parser.add_argument(
        "--experiment-name",
        default=datetime.now(timezone.utc).strftime("PATIENT_CV_%Y%m%d"),
        help="Stable name reused when extending the same Optuna studies later.",
    )
    parser.add_argument(
        "--reset-opt-state",
        type=int,
        choices=(0, 1),
        default=0,
        help="Use 1 only for the first launch; use 0 with a larger --n-trials to resume.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-auto-collect", action="store_true")
    parser.add_argument(
        "--collect-bootstrap",
        type=int,
        default=2000,
        help="Patient-cluster bootstrap replicates for the final aggregate.",
    )
    args = parser.parse_args()
    scenarios = pd.read_csv(args.scenario_manifest, dtype={"scenario_label": str})
    validate_scenarios(scenarios, args.n_splits, args.n_repeats)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_root / f"run_{stamp}"
    (output / "logs").mkdir(parents=True, exist_ok=False)
    (output / "scenario_manifest.csv").write_bytes(args.scenario_manifest.read_bytes())
    fraction_rows = scenarios[
        scenarios["repeat"].eq(1) & scenarios["fold_in_repeat"].eq(1)
    ]
    total_trials = len(fraction_rows) * args.n_trials * 2
    (output / "run_context.json").write_text(
        json.dumps(
            {
                "created_utc": stamp,
                "task": args.task,
                "experiment_name": args.experiment_name,
                "trial_source": "fresh Optuna; no previous-best parameters",
                "split_design": "repeated_holdout",
                "phase_order": ["siamese", "cnn_mlp"],
                "n_splits": args.n_splits,
                "n_repeats": args.n_repeats,
                "fractions": scenarios.loc[
                    scenarios["repeat"].eq(1) & scenarios["fold_in_repeat"].eq(1), "scenario_label"
                ].astype(str).tolist(),
                "target_n_calibration": scenarios.loc[
                    scenarios["repeat"].eq(1) & scenarios["fold_in_repeat"].eq(1), "target_inference_train"
                ].astype(int).tolist(),
                "actual_n_calibration": sorted(
                    scenarios["inference_train"].astype(int).unique().tolist(), reverse=True
                ),
                "fractions_per_phase": len(fraction_rows),
                "holdouts_per_fraction": args.n_repeats,
                "n_trials_per_fraction": args.n_trials,
                "total_optuna_trials": total_trials,
            },
            indent=2,
        )
        + "\n"
    )
    catalog = output / "run_catalog.csv"
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    print(f"Experiment root: {output}", flush=True)
    print(f"Total fresh Optuna trials: {total_trials}", flush=True)
    for phase, builder in (("siamese", siamese_command), ("cnn_mlp", cnn_command)):
        print(f"\n=== Phase: {phase} ===", flush=True)
        # One command/study per fraction. The training entrypoint expands it
        # into five repeated holdouts inside each Optuna objective call.
        fraction_rows = scenarios[
            scenarios["repeat"].eq(1) & scenarios["fold_in_repeat"].eq(1)
        ]
        for _, scenario in fraction_rows.iterrows():
            tag, command = builder(scenario, args)
            return_code = run_one(
                phase, scenario, command, tag, output, catalog, env, args.dry_run
            )
            if return_code:
                return return_code
            if not args.dry_run and not args.no_auto_collect:
                collect_task_results(
                    args,
                    args.output_root / "partial_audit",
                    bootstrap=0,
                    skip_plots=True,
                )
    if not args.dry_run and not args.no_auto_collect:
        collect_task_results(
            args,
            args.output_root / "final_results",
            bootstrap=args.collect_bootstrap,
            skip_plots=False,
        )
    print("All fresh CV fraction studies completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
