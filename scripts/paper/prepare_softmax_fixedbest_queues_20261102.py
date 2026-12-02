#!/usr/bin/env python3
"""Prepare 3-class and 5-class softmax fixed-best OtiteNet rerun queues.

The full 24 previously selected validation-ranked fixed configurations are used
separately for each task. One command trains/evaluates five repeats. Preparation
does not launch training; --execute requires a --task argument.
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
import time
from pathlib import Path
import pandas as pd

ROOT=Path("/home/simon/otitenet")
OLD=ROOT/"paper_outputs/patient-v2-full-20260916"
SELECTED=ROOT/"paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv"
TASKS={"three":"otitenet_softmax3_perforation20261102",
       "five":"otitenet_softmax5_perforation20261102"}
QUEUES={k:ROOT/"paper_outputs"/(v+"_fixedbest") for k,v in TASKS.items()}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def setflag(cmd,flag,v):
    if flag not in cmd:raise ValueError("Missing "+flag)
    cmd[cmd.index(flag)+1]=str(v)

def code_digest():
    return {str(p.relative_to(ROOT)):digest(p) for x in ("train","data","models","ml","logging","utils")
        for p in sorted((ROOT/"src/otitenet"/x).rglob("*.py"))}

def prepare(mode):
    task=TASKS[mode]
    out=QUEUES[mode]
    if out.exists():
        raise RuntimeError("Experiment output exists, refusing overwrite: "+str(out))
    dataset=ROOT/"data"/task
    manifest=dataset/"scenarios.csv"
    scenarios=pd.read_csv(manifest,dtype={"scenario_label":str})
    assert len(scenarios)==30 and scenarios.scenario_label.nunique()==6
    assert set(scenarios.repeat)==set(range(1,6))
    assert set(scenarios.scenario_label)=={"0p0","0p02","0p05","0p1","0p25","0p5"}
    assert all(Path(p).joinpath("infos.csv").exists() for p in scenarios.dataset_path)
    label_set={"Normal","NotNormal","Wax"} if mode=="three" else {"Normal","Otitis","Perforation","Other","Wax"}
    cv_label_counts={}
    for frac,g in scenarios.groupby("scenario_label"):
        assert len(g)==5
        for _,scenario in g.iterrows():
            src=pd.read_csv(Path(scenario.dataset_path)/"infos.csv",keep_default_na=False)
            assert set(src.label)==label_set
            assert src["name"].is_unique
            qc=src[(src.dataset=="inference") & src.group.isin(["train","valid","test"])]
            assert (qc.groupby("subject_id").group.nunique()<=1).all()
            # Verified non-QC images all train.
            assert src[(src.dataset!="inference") & (src.group!="train")].empty
            assert len(src[(src.dataset=="inference") & (src.group=="train")])==scenario.inference_train
            if scenario["repeat"]==1:
                cv_label_counts[frac]={
                    "valid":src[src.group=="valid"].label.value_counts().to_dict(),
                    "test":src[src.group=="test"].label.value_counts().to_dict()
                }
    selected=pd.read_csv(SELECTED,dtype={"fraction":str})
    assert len(selected)==24
    source={r["name"]:r for r in json.loads((OLD/"queue.json").read_text())}
    out.mkdir(parents=True)
    (out/"configs").mkdir()
    (out/"jobs").mkdir()
    jobs=[]
    for _,row in selected.iterrows():
        frac=row["fraction"]
        name=str(row["config"]).removeprefix("V2_CNN_MLP_")+"_P"+frac
        prior=source[name]
        cmd=list(prior["command"])
        oldcfg=Path(cmd[cmd.index("--fixed_hparams")+1])
        cfg=out/"configs"/oldcfg.name
        shutil.copy2(oldcfg,cfg)
        scenario=scenarios[(scenarios.repeat==1)&(scenarios.scenario_label==frac)].iloc[0]
        tag="PF20261102_"+mode.upper()+"_"+("CNN_" if row.family=="cnn" else "SIAM_")+name+"_S42"
        changes={"--task":task,"--exp_id":tag,"--run_tag":tag,
            "--path":scenario.dataset_path,"--repeat_manifest":manifest,"--repeat_label":frac,
            "--n_repeats":5,"--n_trials":1,"--fixed_hparams":cfg,
            "--n_calibration":int(scenario.inference_train),"--seed":42}
        for k,v in changes.items():setflag(cmd,k,v)
        assert cmd[cmd.index("--new_size")+1]=="64"
        assert Path(cmd[cmd.index("--fixed_hparams")+1]).exists()
        assert cmd[cmd.index("--n_trials")+1]=="1"
        jobs.append({"name":name,"tag":tag,"fraction":frac,"family":row.family,
            "category":row.category,"hyperparameters_sha256":digest(cfg),
            "command":cmd,"prior_validation_mcc":float(row.valid_mean),
            "prior_test_mcc":float(row.test_mean),"state":"planned"})
    assert len(jobs)==24 and len({j["tag"] for j in jobs})==24
    (out/"queue.json").write_text(json.dumps(jobs,indent=2,ensure_ascii=False)+"\n")
    with (out/"commands.sh").open("w") as f:
        f.write("#!/usr/bin/env bash\n# Fixed-best command catalog. Not executed by preparation.\n")
        for j in jobs:f.write("# "+j["tag"]+"\n"+shlex.join(j["command"])+"\n")
    (out/"code_hashes.json").write_text(json.dumps(code_digest(),indent=2))
    info={
        "task":task,"mode":"softmax","classes":sorted(label_set),
        "status":"prepared_not_started","prior_best_configs":24,
        "repeats_per_configuration":5,"planned_model_fits":120,
        "new_hpo":False,"clinical_validation_note":"Wax and some 5-class conditions missing from Quebec validation/test folds; do not claim held-out performance for absent classes",
        "class_counts_by_repeat1":cv_label_counts,
        "source":"selected_fixed_configurations_r5.csv","source_queue":str(OLD/"queue.json"),
        "manifest":str(manifest),"training_launched":False}
    (out/"status.json").write_text(json.dumps(info,indent=2,ensure_ascii=False)+"\n")
    print("PREPARED",task,"24 fixed configurations, 120 fits",flush=True)

def execute(mode):
    out=QUEUES[mode]
    if not (out/"queue.json").is_file():raise RuntimeError("Prepare first")
    jobs=json.loads((out/"queue.json").read_text())
    expected=json.loads((out/"code_hashes.json").read_text())
    if code_digest()!=expected:raise RuntimeError("Source files changed after queue preparation")
    env={**os.environ,"PYTHONPATH":str(ROOT/"src")+":"+str(ROOT),
        "PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4","DVC_STUDIO_OFFLINE":"true"}
    for i,j in enumerate(jobs,1):
        marker=out/"jobs"/(j["name"]+".done.json")
        if marker.exists():continue
        cmd=j["command"]
        assert digest(Path(cmd[cmd.index("--fixed_hparams")+1]))==j["hyperparameters_sha256"]
        status={"state":"running","job_index":i,"job_total":len(jobs),"job":j["name"],"time":time.time()}
        (out/"status.json").write_text(json.dumps(status,indent=2))
        with (out/"jobs"/(j["name"]+".log")).open("a") as log:
            log.write("$ "+shlex.join(cmd)+"\n");log.flush()
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:
                print(line,end="",flush=True);log.write(line);log.flush()
            rc=proc.wait()
        completed=False
        ledgers=list((ROOT/"logs/progresses"/TASKS[mode]/"csv").glob(j["tag"]+"*repeat_progress.csv"))
        for ledger in ledgers:
            for row in csv.DictReader(ledger.open()):
                if row.get("event")=="trial_aggregate" and row.get("status")=="completed":
                    try:completed |= len(json.loads(row.get("completed_scores","[]")))==5
                    except (ValueError,TypeError):pass
        if rc!=0 or not completed:
            status.update(state="blocked",returncode=rc,all_five_repeats_complete=completed)
            (out/"status.json").write_text(json.dumps(status,indent=2))
            raise RuntimeError(f"Training aborted on {j['name']}: rc={rc} completed={completed}")
        marker.write_text(json.dumps({"name":j["name"],"tag":j["tag"],"5_repeats":True},indent=2))
    (out/"status.json").write_text(json.dumps({"state":"completed","jobs":len(jobs)}))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["three","five","both"],default="both")
    p.add_argument("--execute",action="store_true",help="Launch training only if explicitly supplied")
    a=p.parse_args()
    if a.execute and a.task=="both":
        raise ValueError("For safety, specify --task three or --task five to launch")
    modes=["three","five"] if a.task=="both" else [a.task]
    for mode in modes:
        execute(mode) if a.execute else prepare(mode)
