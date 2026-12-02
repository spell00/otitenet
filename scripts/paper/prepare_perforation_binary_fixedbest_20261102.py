#!/usr/bin/env python3
"""Prepare exact fixed-best binary reruns on the 2026-11-01 perforation dataset.

Default action is prepare/dry-run only. Use --execute explicitly to train.
Does not write to the original v2/v3 experiments.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "paper_outputs/patient-v2-full-20260916"
SELECTED = ROOT / "paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv"
SCENARIOS = ROOT / "data/patient_inductive_v4_perforation20261101_binary"
OUT = ROOT / "paper_outputs/otitenet_perforation_binary_fixedbest_20261102"
TASK = "otitenet_perforation_binary_fixedbest_20261102"
MANIFEST = SCENARIOS / "scenarios_binary_fixedbest_20261102.csv"
SAMPLES = {"0p0", "0p02", "0p05", "0p1", "0p25", "0p5"}
GROUPS = {"train", "valid", "test", "unused"}
OVERRIDE = {"00035-D-4août2025.jpeg", "00035-G-4août2025.jpeg"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value(cmd, flag, new):
    if flag not in cmd:
        raise ValueError("Missing expected flag: " + flag)
    cmd[cmd.index(flag) + 1] = str(new)


def normalize_data():
    old_scenarios = pd.read_csv(SCENARIOS.parent / "patient_inductive_v3_rotating5fold_binary/scenarios.csv")
    assert len(old_scenarios) == 30, len(old_scenarios)
    assert set(old_scenarios["scenario_label"]) == SAMPLES
    assert set(old_scenarios["repeat"]) == {1, 2, 3, 4, 5}
    assert (OUT / "original_infos").is_dir()
    runs = []
    for _, original in old_scenarios.iterrows():
        old_path = Path(original["dataset_path"])
        new_path = SCENARIOS / old_path.name.replace("v3_rotating5fold", "v4_perforation20261101")
        src = new_path / "infos.csv"
        assert src.exists(), src
        df = pd.read_csv(src, dtype=str, keep_default_na=False)
        assert set(df["group"]).issubset(GROUPS), (src, set(df["group"]))
        assert len(df) == 4969 and df["name"].is_unique
        new_images = df["name"].str.startswith("ext_")
        assert int(new_images.sum()) == 2775
        assert (df.loc[new_images, "group"] == "train").all()
        assert set(df.loc[df.dataset.eq("inference") & df.name.isin(OVERRIDE), "label"]) == {"Normal"}
        # Historical otitis externa remains abnormal, including OtitExterna from Turkey.
        old_oe = df.raw_label.str.casefold().isin({"otitexterna", "otitiseksterna"})
        assert (df.loc[old_oe, "label"] == "NotNormal").all()
        # Exactly Normal is Normal; all other four-class labels map to NotNormal.
        assert set(df.label).issubset({"Normal", "NotNormal", "Wax", "Tube"})
        # Tube-only findings are Normal. This is an *observable abnormality* target,
        # not a tube-presence classifier. Other clinical findings stay NotNormal.
        from unicodedata import normalize as unicode_normalize, combining
        def tube_label(raw):
            raw = unicode_normalize("NFKD", str(raw))
            raw = "".join(c for c in raw if not combining(c)).casefold().strip()
            return raw in {"tube", "earventulation", "tympanostomytubes", "aerateur transtympanique"}
        tube_only = df["label"].eq("Tube") | df["raw_label"].map(tube_label)
        df["label"] = (df["label"].eq("Normal") | tube_only).map({True:"Normal", False:"NotNormal"})
        assert set(df.label) == {"Normal", "NotNormal"}
        a = df[df.dataset.eq("inference") & df.group.isin({"train", "valid", "test"})]
        assert a.groupby("subject_id").group.nunique().max() <= 1
        assert all((new_path / name).exists() for name in df.name)
        backup = OUT / "original_infos" / (new_path.name + ".csv")
        if not backup.exists():
            shutil.copy2(src, backup)
        # One-way binary collapse of staged v4 data only, never previous v2/v3.
        df.to_csv(src, index=False)
        row = original.to_dict()
        row["dataset_path"] = str(new_path)
        row["evaluation_protocol"] = TASK
        row["historical_train"] = int((df.dataset.ne("inference") & df.group.eq("train")).sum())
        row["inference_train"] = int((df.dataset.eq("inference") & df.group.eq("train")).sum())
        row["inference_valid"] = int((df.dataset.eq("inference") & df.group.eq("valid")).sum())
        row["inference_test"] = int((df.dataset.eq("inference") & df.group.eq("test")).sum())
        runs.append(row)
    resulting = pd.DataFrame(runs)
    resulting.to_csv(MANIFEST, index=False)
    report = {
        "dataset_path": str(SCENARIOS),
        "n_scenarios": len(resulting),
        "label_schema": ["Normal", "NotNormal"],
        "all_external_train_only": True,
        "quebec_external_otitis_normal": sorted(OVERRIDE),
        "historical_external_otitis": "NotNormal",
        "support_fractions": sorted(SAMPLES),
        "support_counts_r1": resulting[resulting.repeat.eq(1)][["scenario_label","inference_train"]].to_dict("records"),
        "historical_train_images": int(resulting.iloc[0].historical_train),
        "data_manifest_sha256": digest(MANIFEST),
        "previous_splits_preserved": True,
        "clinical_note": "Only visible-image label of two included Quebec external-otitis images is Normal; other abnormalities remain NotNormal",
    }
    (OUT / "dataset_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return resulting, report


def prepare():
    if OUT.exists():
        raise RuntimeError("Output directory exists. Refusing to overwrite " + str(OUT))
    OUT.mkdir(parents=True)
    (OUT / "original_infos").mkdir()
    (OUT / "configs").mkdir()
    (OUT / "jobs").mkdir()
    scenarios, data_report = normalize_data()
    source_jobs = json.loads((OLD / "queue.json").read_text())
    index = {x["name"]: x for x in source_jobs}
    selected = pd.read_csv(SELECTED, dtype={"fraction":str})
    assert len(selected) == 24
    assert len(selected[["fraction","family","category"]].drop_duplicates()) == 24
    jobs = []
    for _, entry in selected.iterrows():
        fraction = str(entry["fraction"])
        old_name = str(entry["config"]).removeprefix("V2_CNN_MLP_") + "_P" + fraction
        source = index[old_name]
        cmd = list(source["command"])
        config_original = Path(cmd[cmd.index("--fixed_hparams")+1])
        fixed = OUT / "configs" / (old_name + ".json")
        shutil.copy2(config_original, fixed)
        row = scenarios[(scenarios.scenario_label.eq(fraction)) & scenarios.repeat.eq(1)].iloc[0]
        tag = "PF20261102_" + ("CNN" if entry.family=="cnn" else "SIAMESE") + "_" + old_name + "_S42"
        for flag, replacement in [
            ("--task", TASK), ("--exp_id", tag), ("--run_tag", tag),
            ("--path", row.dataset_path), ("--repeat_manifest", MANIFEST),
            ("--repeat_label", fraction), ("--n_repeats", 5),
            ("--n_calibration", int(row.inference_train)), ("--fixed_hparams", fixed),
            ("--n_trials", 1), ("--seed", 42),
        ]:
            value(cmd, flag, replacement)
        if "--base_resize_size" not in cmd:
            raise ValueError("Missing base resize control")
        if "--calibration_preassigned_train" in cmd:
            assert cmd[cmd.index("--calibration_preassigned_train")+1] == "1"
        # Fixed hyperparameters, no new HPO: other flags copied from original model.
        assert cmd[cmd.index("--n_trials")+1] == "1"
        assert cmd[cmd.index("--new_size")+1] == "64"
        jobs.append({
            "name":old_name, "tag":tag, "fraction":fraction,
            "family":str(entry.family), "category":str(entry.category),
            "previous_config":str(entry["config"]),
            "fixed_hparams_sha256":digest(fixed),
            "command":cmd, "previous_valid_mcc":float(entry.valid_mean),
            "previous_test_mcc":float(entry.test_mean),
        })
    assert len(jobs) == 24 and len({j["tag"] for j in jobs}) == 24
    (OUT / "queue.json").write_text(json.dumps(jobs, indent=2, ensure_ascii=False)+"\n")
    with (OUT / "commands.sh").open("w") as f:
        f.write("#!/usr/bin/env bash\n# Inspection only: 24 jobs, each with 5 repeated folds. Run launcher with --execute for gated training.\n")
        for j in jobs:
            f.write("# " + j["tag"] + "\n" + shlex.join(j["command"]) + "\n")
    (OUT / "commands.sh").chmod(0o644)
    source_sha = {str(p.relative_to(ROOT)):digest(p)
                 for sub in ("train", "data", "models", "ml", "logging", "utils")
                 for p in sorted((ROOT/"src/otitenet"/sub).rglob("*.py"))}
    (OUT / "source_hashes.json").write_text(json.dumps(source_sha,indent=2))
    metadata = {
        "state":"prepared_not_started", "task":TASK,
        "experiment":"PF20261102_binary_fixedbest",
        "distinct_fixed_models":24, "repeats_per_model":5, "planned_model_fits":120,
        "best_selection":"previous saved validation-selected v06 fixed configurations",
        "new_hpo":False, "source_models":str(OLD), "prior_selected":str(SELECTED),
        "new_data":str(SCENARIOS), "scenario_manifest":str(MANIFEST),
        "launch_command":"cd /home/simon/otitenet && .conda/bin/python scripts/paper/prepare_perforation_binary_fixedbest_20261102.py --execute",
        "warning":"Review source labels, video-frame density and overlapping patient/sample images before launch.",
        "data_summary":data_report,
    }
    (OUT / "status.json").write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:metadata[k] for k in ("state","task","distinct_fixed_models","planned_model_fits","new_hpo")},indent=2))
    print("READY:",OUT)


def execute():
    if not (OUT / "queue.json").exists():
        raise RuntimeError("Prepare experiment first.")
    jobs=json.loads((OUT/"queue.json").read_text())
    expected=json.loads((OUT/"source_hashes.json").read_text())
    current={k:digest(ROOT/k) for k in expected}
    if current!=expected:
        raise RuntimeError("Training source code has changed since preparation. Do not mix revisions.")
    env={**os.environ,
        "PYTHONPATH":str(ROOT/"src")+":"+str(ROOT),
        "PYTHONUNBUFFERED":"1",
        "OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","DVC_STUDIO_OFFLINE":"true"}
    for i,j in enumerate(jobs,1):
        done=OUT/"jobs"/(j["name"]+".done.json")
        if done.exists():
            continue
        if digest(Path(j["command"][j["command"].index("--fixed_hparams")+1]))!=j["fixed_hparams_sha256"]:
            raise RuntimeError("Fixed hyperparameters changed: "+j["name"])
        status={"state":"running","job":i,"total":len(jobs),"name":j["name"],"start":time.time()}
        (OUT/"status.json").write_text(json.dumps(status,indent=2))
        with (OUT/"jobs"/(j["name"]+".log")).open("a") as log:
            log.write("\n$ "+shlex.join(j["command"])+"\n")
            p=subprocess.Popen(j["command"],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in p.stdout:
                log.write(line);log.flush();print(line,end="",flush=True)
            rc=p.wait()
        ledgers=list((ROOT/"logs/progresses"/TASK/"csv").glob(j["tag"]+"*repeat_progress.csv"))
        completed=False
        for ledger in ledgers:
            for e in csv.DictReader(ledger.open()):
                if e.get("event")=="trial_aggregate" and e.get("status")=="completed":
                    try:
                        if len(json.loads(e.get("completed_scores","[]")))==5:
                            completed=True
                    except (ValueError,TypeError):
                        pass
        if rc!=0 or not completed:
            status.update(state="blocked",returncode=rc,completed_five_repeats=completed)
            (OUT/"status.json").write_text(json.dumps(status,indent=2))
            raise RuntimeError("Job failed/incomplete: "+j["name"])
        done.write_text(json.dumps({"name":j["name"],"tag":j["tag"],"returncode":rc,"repeats":5},indent=2))
    (OUT/"status.json").write_text(json.dumps({"state":"completed","jobs":len(jobs)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true",help="Explicitly launch training of the 24 five-repeat configurations")
    args=parser.parse_args()
    execute() if args.execute else prepare()
