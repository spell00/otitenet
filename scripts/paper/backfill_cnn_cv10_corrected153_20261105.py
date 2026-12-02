#!/usr/bin/env python3
"""Recover verified 10-fold CNN pooled metrics and failed Optuna trial values.
No training, no test-based model selection. Idempotent sidecar for live supervisors.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import matthews_corrcoef

ROOT = Path("/home/simon/otitenet")
TASK = "otitenet_v2_hpo_cv10_binary_corrected153_20261103"
PROGRESS = ROOT / "logs/progresses" / TASK / "csv"
JOBS = (
    ("CNN80", "0p8", "C80HPO_T",
     "run_cnn_enhanced_cv10_corrected153_20261104_fixed.py",
     "otitenet_cnn_cv10_corrected153_20261104"),
    ("CNN0", "0p0", "CZ10_T",
     "run_cnn_zero_cv10_corrected153_20261104.py",
     "otitenet_cnn_zero_cv10_corrected153_20261104"),
)
CLASSES = {"Normal", "NotNormal"}

def atomic_json(path, obj):
    temp = path.with_suffix(path.suffix + ".recovering")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    os.replace(temp, path)

def load_module(file, tag):
    spec = importlib.util.spec_from_file_location(tag, str(ROOT / "scripts/paper" / file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def connect(db):
    conn = sqlite3.connect(str(db), timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn

def backup_once(db):
    destination = db.parent / "optuna_before_cnn_recovery_20261105.db"
    if not destination.exists():
        src = connect(db)
        dst = sqlite3.connect(str(destination))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        print("DB_BACKUP", destination, flush=True)

def trial_state(db, number):
    with connect(db) as conn:
        row = conn.execute(
            "SELECT trial_id,state FROM trials WHERE number=?", (number - 1,)
        ).fetchone()
    return row

def recover_optuna(db, number, score, test_score, valid_n, test_n):
    """Only repair a definitively FAILED trial with verified 243-image outcomes."""
    assert valid_n == test_n == 243 and -1 <= score <= 1
    backup_once(db)
    with connect(db) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT trial_id,state FROM trials WHERE number=?", (number - 1,)
        ).fetchone()
        if row is None:
            raise RuntimeError(f"No Optuna trial for {db}, {number}")
        trial_id, state = row
        if state == "COMPLETE":
            return False
        if state != "FAIL":
            return False
        prev = conn.execute(
            "SELECT count(*) FROM trial_values WHERE trial_id=?", (trial_id,)
        ).fetchone()[0]
        if prev:
            raise RuntimeError(f"Refuse to overwrite existing trial values: {trial_id}")
        conn.execute(
            "INSERT INTO trial_values (trial_id,objective,value,value_type) "
            "VALUES (?,?,?,?)", (trial_id, 0, score, "FINITE")
        )
        changed = conn.execute(
            "UPDATE trials SET state='COMPLETE' WHERE trial_id=? AND state='FAIL'",
            (trial_id,)
        ).rowcount
        if changed != 1:
            raise RuntimeError(f"State changed unexpectedly: {trial_id}")
        for key, value in (
            ("pooled_valid_mcc", score),
            ("pooled_test_mcc_monitor_only", test_score),
            ("recovery_provenance", "2026-11-05: 10-fold original predictions, column alias fix, no retraining"),
        ):
            exists = conn.execute(
                "SELECT count(*) FROM trial_user_attributes WHERE trial_id=? AND key=?",
                (trial_id, key)
            ).fetchone()[0]
            if not exists:
                conn.execute(
                    "INSERT INTO trial_user_attributes(trial_id,key,value_json) VALUES(?,?,?)",
                    (trial_id, key, json.dumps(value))
                )
    return True

def compute_one(module, manifest, job, db, prefix, number, repair):
    progress = list(PROGRESS.glob(prefix + f"{number:02d}*repeat_progress.csv"))
    if not progress:
        return None
    if len(progress) != 1:
        raise RuntimeError(f"Ambiguous progress ledgers for {job} trial {number}: {progress}")
    table = pd.read_csv(progress[0])
    reps = table.loc[table.event == "repeat_completed"].copy()
    if len(reps) != 10:
        return None
    if set(reps.repeat_index.astype(int)) != set(range(1, 11)):
        raise RuntimeError(f"Duplicate or missing folds for {job} trial {number}")
    state = trial_state(db, number)
    if state is None:
        raise RuntimeError(f"No Optuna trial exists for {job} trial {number}")
    trial_id, status = state
    if status == "RUNNING":
        return None  # supervisor must first finish recording its trial
    if status not in {"FAIL", "COMPLETE"}:
        return None

    vpath = job / f"trial{number:02d}_pooled_valid_predictions.csv"
    tpath = job / f"trial{number:02d}_pooled_test_predictions.csv"
    vmeta = job / f"trial{number:02d}_valid_metrics.json"
    tmeta = job / f"trial{number:02d}_test_metrics.json"
    if status == "COMPLETE" and all(x.is_file() for x in (vpath, tpath, vmeta, tmeta)):
        saved_valid, saved_test = json.loads(vmeta.read_text()), json.loads(tmeta.read_text())
        if saved_valid.get("n") == saved_test.get("n") == 243:
            return {
                "trial": number, "state_before": status,
                "pooled_valid_mcc": saved_valid["pooled_mcc"],
                "pooled_test_mcc": saved_test["pooled_mcc"],
                "n_valid": 243, "n_test": 243, "optuna_repaired": False,
            }
    validation = module.pool_saved_predictions(reps, manifest, "valid",
                                               save_path=vpath)
    test = module.pool_saved_predictions(reps, manifest, "test",
                                         save_path=tpath)
    for name, metrics, path in (
        ("valid", validation, vpath), ("test", test, tpath)
    ):
        if metrics["n"] != 243 or metrics["n_normal"] != 215 or metrics["n_notnormal"] != 28:
            raise RuntimeError(f"Wrong counts {name}, {number}: {metrics}")
        if not set(metrics["classes"]).issubset(CLASSES):
            raise RuntimeError(f"Unexpected labels {name}, {number}")
        pooled = pd.read_csv(path)
        if not pooled["name"].is_unique or set(pooled["pred"]) - CLASSES:
            raise RuntimeError(f"Nonunique names or unknown predictions in {path}")

    fold_scores = []
    for r in reps.sort_values("repeat_index").itertuples():
        preds = pd.read_csv(module.prediction_file(r.run_dir, "test"))
        truth = "label" if "label" in preds.columns else "true_label"
        pred = "pred" if "pred" in preds.columns else "pred_label"
        if truth not in preds or pred not in preds:
            raise RuntimeError(f"Missing test columns: {r.run_dir}")
        fold_scores.append(float(matthews_corrcoef(preds[truth], preds[pred])))
    atomic_json(job / f"trial{number:02d}_valid_metrics.json", {
        "trial": number, "selection_by": "pooled_validation_MCC", **validation,
        "progress_file": str(progress[0])
    })
    atomic_json(job / f"trial{number:02d}_test_metrics.json", {
        "trial": number, "monitoring_only": True, "selected_on_test": False,
        "fold_test_mcc_diagnostics_only": fold_scores, **test
    })
    changed = recover_optuna(db, number, validation["pooled_mcc"],
                             test["pooled_mcc"], validation["n"], test["n"]) if repair else False
    return {
        "trial": number, "state_before": status,
        "pooled_valid_mcc": validation["pooled_mcc"],
        "pooled_test_mcc": test["pooled_mcc"],
        "n_valid": 243, "n_test": 243, "optuna_repaired": changed,
    }

def run(repair):
    result = {}
    for tag, support, prefix, script, folder in JOBS:
        job = ROOT / "paper_outputs" / folder / "binary" / support
        db = job / "database/optuna.db"
        module = load_module(script, "cnn_recovery_" + tag)
        manifest = module.assert_complete_10fold("binary", support)
        rows = []
        errors = []
        for n in range(1, 21):
            try:
                row = compute_one(module, manifest, job, db, prefix, n, repair)
                if row:
                    rows.append(row)
                    if row["optuna_repaired"]:
                        print("RESTORED", tag, n, round(row["pooled_valid_mcc"], 6),
                              round(row["pooled_test_mcc"], 6), flush=True)
            except Exception as exc:
                errors.append({"trial": n, "error": repr(exc)})
                print("ERROR", tag, n, repr(exc), flush=True)
        rows.sort(key=lambda x: x["trial"])
        if rows:
            winner = max(rows, key=lambda x: x["pooled_valid_mcc"])
            test_top = max(rows, key=lambda x: x["pooled_test_mcc"])
            summary = {
                "model": tag, "support": support, "selection": "validation_only",
                "n_unique_per_split": 243,
                "completed_and_pooled": len(rows),
                "best_validation_trial": winner["trial"],
                "best_validation_mcc": winner["pooled_valid_mcc"],
                "corresponding_test_mcc": winner["pooled_test_mcc"],
                "diagnostic_best_test_trial_not_selected": test_top["trial"],
                "diagnostic_best_test_mcc": test_top["pooled_test_mcc"],
                "errors": errors, "trials": rows,
            }
            atomic_json(job / "recovered_pooled_cv10_summary.json", summary)
            pd.DataFrame(rows).to_csv(job / "recovered_pooled_cv10_scores.csv", index=False)
            print("SUMMARY", tag, "n", len(rows), "best_by_valid", winner["trial"],
                  "valid", round(winner["pooled_valid_mcc"], 6),
                  "SAME_trial_test", round(winner["pooled_test_mcc"], 6),
                  "errors", len(errors), flush=True)
            result[tag] = summary
        elif errors:
            print("ERRORS_ONLY", tag, errors, flush=True)
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repair-db", action="store_true")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--interval", type=int, default=60)
    args = p.parse_args()
    while True:
        run(args.repair_db)
        if not args.watch:
            break
        time.sleep(args.interval)

if __name__ == "__main__":
    main()
