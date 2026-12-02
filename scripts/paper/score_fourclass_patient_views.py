#!/usr/bin/env python3
"""Non-invasive, incremental patient-level evaluation of completed four-class OtiteNet jobs.

No training labels, predictions, model weights or source manifests are rewritten.
Can be run once or as a low-overhead watcher while the grid is training.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

from sklearn.metrics import matthews_corrcoef

ROOT = Path("/home/simon/otitenet")
TASK = "four_classes_full_20261019"
EXPERIMENT = ROOT / "paper_outputs" / TASK
OUTPUT = EXPERIMENT / "patient_views"
VIEWS = ("notnormal_vs_rest", "notnormal_vs_rest_abstain_wax")
SPLITS = ("valid", "test")
LABELS = {"Normal", "NotNormal", "Wax", "Tube"}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_atomic(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp." + str(os.getpid()))
    try:
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def score_split(
    job: dict, index: int, run: Path, role: str, patient_rows: list[dict],
) -> list[dict]:
    path = run / f"{role}_predictions.csv"
    if not path.is_file():
        path = run / "cnn_transfer" / f"{role}_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {role} predictions in {run}")
    raw = read_csv(path)
    if not raw:
        raise ValueError(f"Empty predictions: {path}")
    for r in raw:
        actual = r.get("label") or r.get("true_label")
        pred = r.get("pred") or r.get("pred_label")
        if actual not in LABELS or pred not in LABELS:
            raise ValueError(f"Unexpected label {actual!r}/{pred!r}: {path}")
        patient_rows.append({
            "configuration": job["name"], "fraction": job["fraction"],
            "repeat": index, "split": role, "patient_image": r.get("name", ""),
            "true_four_class": actual, "pred_four_class": pred,
            "true_binary": "NotNormal" if actual == "NotNormal" else "Normal",
            "pred_binary": "NotNormal" if pred == "NotNormal" else "Normal",
            "needs_ear_washing": int(pred == "Wax"),
            "included_when_abstaining": int(pred != "Wax"),
            "source_predictions": str(path.relative_to(ROOT)),
        })
    records = []
    for view in VIEWS:
        eligible = [r for r in raw if view != "notnormal_vs_rest_abstain_wax"
                    or (r.get("pred") or r.get("pred_label")) != "Wax"]
        y = [int((r.get("label") or r.get("true_label")) == "NotNormal") for r in eligible]
        p = [int((r.get("pred") or r.get("pred_label")) == "NotNormal") for r in eligible]
        n = len(eligible)
        tp = sum(a == 1 and b == 1 for a, b in zip(y, p))
        tn = sum(a == 0 and b == 0 for a, b in zip(y, p))
        fp = sum(a == 0 and b == 1 for a, b in zip(y, p))
        fn = sum(a == 1 and b == 0 for a, b in zip(y, p))
        preds = Counter(r.get("pred") or r.get("pred_label") for r in raw)
        records.append({
            "configuration": job["name"], "fraction": job["fraction"],
            "family": job["family"], "condition": job["condition"],
            "repeat": index, "split": role, "view": view,
            "n_total": len(raw), "n_scored": n, "n_abstained": len(raw)-n,
            "coverage": n / len(raw), "accuracy": (tp+tn)/n if n else "",
            "mcc": float(matthews_corrcoef(y, p)) if n else "",
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "pred_wax": preds["Wax"], "pred_tube": preds["Tube"],
            "pred_notnormal": preds["NotNormal"], "pred_normal": preds["Normal"],
        })
    return records


REPEAT_FIELDS = [
    "configuration", "fraction", "family", "condition", "repeat", "split",
    "view", "n_total", "n_scored", "n_abstained", "coverage", "accuracy", "mcc",
    "tp", "tn", "fp", "fn", "pred_wax", "pred_tube", "pred_notnormal", "pred_normal",
]
PATIENT_FIELDS = [
    "configuration", "fraction", "repeat", "split", "patient_image",
    "true_four_class", "pred_four_class", "true_binary", "pred_binary",
    "needs_ear_washing", "included_when_abstaining", "source_predictions",
]
SUMMARY_FIELDS = [
    "configuration", "fraction", "family", "condition", "view", "split",
    "repeats", "mcc_mean", "mcc_sd", "accuracy_mean", "accuracy_sd",
    "coverage_mean", "n_total_over_repeats", "n_scored_over_repeats",
    "n_abstained_over_repeats", "pred_wax_over_repeats",
    "pred_tube_over_repeats", "patients_csv",
]


def config_summary(job: dict, rows: list[dict], patient_path: Path) -> list[dict]:
    out = []
    for view in VIEWS:
        for role in SPLITS:
            sub = [r for r in rows if r["view"] == view and r["split"] == role]
            assert len(sub) == 5 and {r["repeat"] for r in sub} == set(range(1,6))
            mcc = [float(r["mcc"]) for r in sub if r["mcc"] != ""]
            acc = [float(r["accuracy"]) for r in sub if r["accuracy"] != ""]
            out.append({
                "configuration": job["name"], "fraction": job["fraction"],
                "family": job["family"], "condition": job["condition"],
                "view": view, "split": role, "repeats": 5,
                "mcc_mean": statistics.mean(mcc) if len(mcc) == 5 else "",
                "mcc_sd": statistics.stdev(mcc) if len(mcc) == 5 else "",
                "accuracy_mean": statistics.mean(acc) if len(acc) == 5 else "",
                "accuracy_sd": statistics.stdev(acc) if len(acc) == 5 else "",
                "coverage_mean": statistics.mean(r["coverage"] for r in sub),
                "n_total_over_repeats": sum(r["n_total"] for r in sub),
                "n_scored_over_repeats": sum(r["n_scored"] for r in sub),
                "n_abstained_over_repeats": sum(r["n_abstained"] for r in sub),
                "pred_wax_over_repeats": sum(r["pred_wax"] for r in sub),
                "pred_tube_over_repeats": sum(r["pred_tube"] for r in sub),
                "patients_csv": str(patient_path.relative_to(ROOT)),
            })
    return out


def process_job(job: dict, metadata: dict) -> None:
    per_patient = []
    per_repeat = []
    runs = [Path(s) for s in metadata["run_directories"]]
    if len(runs) != 5:
        raise ValueError(f"Expected 5 saved runs: {job['name']}")
    seeds = {}
    for run in runs:
        meta = json.loads((run / "run_metadata.json").read_text())
        if not str(meta["args"]["exp_id"]).startswith(job["name"]):
            raise ValueError(f"Wrong experiment ID: {run}")
        seed = int(meta["args"]["seed"])
        if seed in seeds: raise ValueError(f"Duplicate seed: {seed}")
        seeds[seed] = run
    if sorted(seeds) != [42,43,44,45,46]:
        raise ValueError(f"Unexpected seeds for {job['name']}: {sorted(seeds)}")
    for repeat, seed in enumerate(sorted(seeds), 1):
        for role in SPLITS:
            per_repeat.extend(score_split(job, repeat, seeds[seed], role, per_patient))
    if len(per_repeat) != 20:
        raise ValueError(f"Unexpected number of repeat views: {len(per_repeat)}")
    path = OUTPUT / "by_job" / (job["name"] + ".patients.csv")
    summary_path = OUTPUT / "by_job" / (job["name"] + ".summary.csv")
    repeat_path = OUTPUT / "by_job" / (job["name"] + ".repeats.csv")
    summary = config_summary(job, per_repeat, path)
    write_csv_atomic(path, per_patient, PATIENT_FIELDS)
    write_csv_atomic(repeat_path, per_repeat, REPEAT_FIELDS)
    write_csv_atomic(summary_path, summary, SUMMARY_FIELDS)


def scan() -> dict:
    queue = json.loads((EXPERIMENT / "queue.json").read_text())
    index_path = EXPERIMENT / "candidate_calibration_and_retention.json"
    records = json.loads(index_path.read_text()) if index_path.is_file() else []
    indexed = {r["name"]: r for r in records}
    ready = [j for j in queue
             if (EXPERIMENT / "jobs" / (j["name"] + ".done.json")).is_file()
             and j["name"] in indexed]
    completed = 0
    errors = []
    for job in ready:
        summary_path = OUTPUT / "by_job" / (job["name"] + ".summary.csv")
        if summary_path.is_file(): continue
        try:
            process_job(job, indexed[job["name"]])
            completed += 1
        except Exception as exc:
            errors.append({"configuration": job["name"], "error": str(exc)})
    all_summary = []
    all_repeats = []
    for job in ready:
        stem = OUTPUT / "by_job" / job["name"]
        summary_path = Path(str(stem) + ".summary.csv")
        repeats_path = Path(str(stem) + ".repeats.csv")
        if summary_path.is_file() and repeats_path.is_file():
            all_summary.extend(read_csv(summary_path))
            all_repeats.extend(read_csv(repeats_path))
    write_csv_atomic(OUTPUT / "summary_by_configuration.csv", all_summary, SUMMARY_FIELDS)
    write_csv_atomic(OUTPUT / "scores_by_repeat.csv", all_repeats, REPEAT_FIELDS)
    report = {
        "task": TASK, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "completed_jobs_in_grid": len(ready),
        "evaluated_jobs": len(all_summary)//4,
        "new_jobs": completed,
        "errors": errors,
        "definitions": {
            "notnormal_vs_rest": "Positive if true/pred == NotNormal; Normal, Wax, Tube belong to rest.",
            "notnormal_vs_rest_abstain_wax": "Same, but predicted Wax is excluded from scoring, counted as wash_and_reassess; denominator/coverage retained.",
            "selection": "No model selection here; saved predictions only; never use test metrics to select.",
        },
    }
    (OUTPUT / "status.json").write_text(json.dumps(report,indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    while True:
        report = scan()
        print(json.dumps(report,ensure_ascii=False),flush=True)
        if not args.watch: break
        time.sleep(max(30,args.seconds))


if __name__ == "__main__":
    main()
