#!/usr/bin/env python3
"""Three separate 20-trial Optuna studies for 10%-support holdout size sensitivity.

Within each trial, use the SAME sampled hyperparameters for ALL 5 patient-grouped
repeats. Maximize mean validation MCC. Never select on test. Launch one arm at a time,
starting with 'equal'; preserve original datasets/runs/checkpoints.
"""
import csv, hashlib, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT=Path("/home/simon/otitenet")
BASE=ROOT/"paper_outputs/holdout_size_sensitivity_20261019"
OUT=ROOT/"paper_outputs/holdout_size_optuna20_20261019"
ARMS=("equal","all_valid","all_test")
TRIALS=20
REPEATS=5
EPOCHS=200
EARLY_STOP=12
PYTHON=str(ROOT/".conda/bin/python")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def setflag(cmd,key,value):
    if key in cmd:
        assert cmd.count(key)==1,key
        cmd[cmd.index(key)+1]=str(value)
    else:
        cmd.extend([key,str(value)])

def setup():
    if OUT.exists():
        raise FileExistsError("HPO destination exists: "+str(OUT))
    OUT.mkdir(parents=True)
    old={x["arm"]:x["command"] for x in json.loads((BASE/"queue.json").read_text())}
    assert set(old)==set(ARMS)
    queues=[]
    import pandas as pd
    for arm in ARMS:
        m=BASE/(arm+"_scenarios.csv")
        rows=list(csv.DictReader(m.open()))
        assert len(rows)==REPEATS,(arm,len(rows))
        assert set(r["scenario_label"] for r in rows)=={"0p1"}
        assert [int(r["repeat_seed"]) for r in rows]==[42,43,44,45,46]
        for row in rows:
            np=Path(row["dataset_path"])/"infos.csv"
            op=ROOT/"data/patient_inductive_v2"/np.parent.name/"infos.csv"
            assert np.exists() and op.exists(),(np,op)
            a=pd.read_csv(op,dtype={"subject_id":str})
            b=pd.read_csv(np,dtype={"subject_id":str})
            assert list(a.columns)==list(b.columns)
            for split in (["train","valid"] if arm=="all_test" else ["train"]):
                u=a[a.group.eq(split)].fillna("MISSING").reset_index(drop=True)
                v=b[b.group.eq(split)].fillna("MISSING").reset_index(drop=True)
                assert u.equals(v),(arm,row["repeat"],split)
            assert not b[(b.dataset=="inference") & (b.group=="unused")].shape[0]
        cmd=list(old[arm])
        assert cmd.count("--fixed_hparams")==1
        p=cmd.index("--fixed_hparams")
        del cmd[p:p+2] # CRITICAL: remove fixed parameters so these are 20 UNIQUE hyperparameter trials
        task="holdout_size_hpo20_"+arm+"_20261019"
        tag="HPO20_"+arm+"_ArcFace_P0p1_S42"
        for k,v in [
            ("--task",task),("--run_tag",tag),
            ("--exp_id","HPO20_arcface_fgsm_inverseTriplet_P0p1"),
            ("--n_trials",TRIALS),("--n_repeats",REPEATS),
            ("--n_epochs",EPOCHS),("--early_stop",EARLY_STOP),
            ("--num_workers",4),("--optuna_pruner","none"),
            ("--reset_opt_state",0),("--calibration_preassigned_train",1),
            ("--classif_loss","arcface"),("--dloss","inverseTriplet"),
            ("--fgsm",1),("--normalize","yes"),("--siamese_inference","knn"),
            ("--prototypes_to_use","no"),("--auto_select_k",0),
            ("--n_neighbors",5),("--log_tracking",0),
            ("--log_dvclive",0),("--log_mlflow",0),("--log_comet",0),
            ("--heavy_best_analysis",0),("--run_explainability",0),
            ("--epoch_progress",0),("--force_retrain",0),
        ]:setflag(cmd,k,v)
        assert "--fixed_hparams" not in cmd
        assert cmd[cmd.index("--repeat_manifest")+1]==str(m)
        assert cmd[cmd.index("--n_trials")+1]=="20"
        assert cmd[cmd.index("--n_repeats")+1]=="5"
        assert cmd[cmd.index("--classif_loss")+1]=="arcface"
        assert cmd[cmd.index("--fgsm")+1]=="1"
        assert cmd[cmd.index("--dloss")+1]=="inverseTriplet"
        queues.append({"arm":arm,"task":task,"command":cmd,"manifest_hash":sha(m),
                       "manifest":str(m)})
    (OUT/"queue.json").write_text(json.dumps(queues,indent=2))
    (OUT/"protocol.json").write_text(json.dumps({
      "question":"Does validation/test expansion improve selection stability at fixed 10% train support?",
      "trials_per_arm":TRIALS,"repeats_per_trial":REPEATS,"total_max_fits":TRIALS*REPEATS*len(ARMS),
      "objective":"mean MCC across 5 independent patient-grouped validation folds",
      "family":"ResNet18 + ArcFace + FGSM + inverseTriplet + knn",
      "hpo_parameters":"learning rate, weight decay, smoothing, augmentation count, domain margin, domain gamma, FGSM epsilon, k in kNN",
      "short_budget":{"max_epochs":EPOCHS,"early_stop":EARLY_STOP,"num_workers":4},
      "order":list(ARMS),"baseline":"Original frozen checkpoints and 15 existing fits preserved untouched",
      "reporting":"Report 5-repeat mean and SD of validation/test MCC, ACC, AUC for a single shared config per arm",
      "do_not_use":"Test MCC for trial selection or scenario-selection; record difference in holdout composition",
      "pruning":"disabled: existing 5-repeat engine disables per-repeat pruning correctly; no reliable intermediate aggregated pruning"
    },indent=2))
    print("PREPARED",OUT,flush=True)
    for q in queues:print(q["arm"],q["task"],"20 x 5 repeats",flush=True)

def run():
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=open(OUT/"runner.lock","w")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("HPO runner already active")
    queue=json.loads((OUT/"queue.json").read_text())
    env=dict(os.environ)
    env.update({"PYTHONPATH":str(ROOT/"src")+":"+str(ROOT),
                "PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"2",
                "MKL_NUM_THREADS":"2","DVC_STUDIO_OFFLINE":"true"})
    for job in queue:
        arm=job["arm"]
        status=OUT/(arm+"_status.json")
        if status.exists():
            state=json.loads(status.read_text()).get("state")
            if state=="done":
                print("SKIP COMPLETED",arm,flush=True)
                continue
            if state=="running":
                print("RESUME interrupted",arm,flush=True)
        assert sha(job["manifest"])==job["manifest_hash"],"Manifest changed before "+arm
        running={"arm":arm,"state":"running","trials_requested":TRIALS,"repeats_per_trial":REPEATS,
                 "start_time":time.time()}
        status.write_text(json.dumps(running,indent=2))
        print("START_ARM",arm,job["task"],flush=True)
        with (OUT/(arm+"_train.log")).open("ab") as log:
            proc=subprocess.Popen(job["command"],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            (OUT/(arm+"_pid.txt")).write_text(str(proc.pid))
            rc=proc.wait()
        running.update({"returncode":rc,"finish_time":time.time(),
                         "state":"done" if rc==0 else "failed"})
        status.write_text(json.dumps(running,indent=2))
        print("DONE_ARM",arm,"rc",rc,flush=True)
        if rc:
            raise RuntimeError(f"Stopped after {arm} failed; check {arm}_train.log")
    (OUT/"all_status.json").write_text(json.dumps({"state":"done","time":time.time()},indent=2))
    print("FINISHED_ALL_ARMS",flush=True)

if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ["--setup","--run"]:
        raise SystemExit("Usage: python3 launch_holdout_hpo20.py --setup|--run")
    if sys.argv[1]=="--setup":setup()
    else:run()
