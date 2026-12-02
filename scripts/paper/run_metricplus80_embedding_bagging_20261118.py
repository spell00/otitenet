#!/usr/bin/env python3
"""Bagging on frozen Metric+ 80% fold embeddings. Target: matched 10-fold held-out evaluation."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor,as_completed
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix

ROOT=Path("/home/simon/otitenet")
SRC=ROOT/"paper_outputs/otitenet_v2_hpo_cv10_joint80_corrected153_20261103/binary/0p8"
OUT=ROOT/"paper_outputs/metricplus80_bagging_embeddings_20261118"
OUT.mkdir(parents=True,exist_ok=True)

def load_data(fold):
    p=pd.read_csv(SRC/"trial06_pooled_valid_predictions.csv")
    t=pd.read_csv(SRC/"trial06_pooled_test_predictions.csv")
    vp=p[p.fold==fold].copy();tp=t[t.fold==fold].copy()
    assert len(vp) in (24,25) and len(tp) in (24,25)
    assert vp.source_prediction_csv.nunique()==1 and tp.source_prediction_csv.nunique()==1
    d=Path(vp.source_prediction_csv.iloc[0]).parent
    assert d==Path(tp.source_prediction_csv.iloc[0]).parent
    arr=[]
    for tag,preds in [("train",None),("valid",vp),("test",tp)]:
        with np.load(d/(tag+"_encodings.npz"),allow_pickle=True) as z:
            names=z["names"].astype(str);labels=z["labels"].astype(str);X=z["embeddings"].astype(np.float32)
        if preds is not None:
            assert len(names)==len(preds)==len(set(names))
            assert set(names)==set(preds.name)
            assert all(dict(zip(preds.name,preds.label))[name]==lab for name,lab in zip(names,labels))
        assert X.ndim==2 and X.shape[1]==512
        arr.append((X,labels,names))
    return arr

DATA={f:load_data(f) for f in range(1,11)}
print("LOADED_ALL_FOLDS",[(i, [v[0].shape for v in DATA[i]]) for i in DATA], flush=True)
valid_orig=pd.read_csv(SRC/"trial06_pooled_valid_predictions.csv")
test_orig=pd.read_csv(SRC/"trial06_pooled_test_predictions.csv")
print("ORIGINAL_TRIAL06",matthews_corrcoef(valid_orig.label,valid_orig.pred),matthews_corrcoef(test_orig.label,test_orig.pred),flush=True)

# Configs fixed before evaluation, model selection based solely on pooled validation.
configs=[
 {"name":"bag16_k7_s40_f50","n_estimators":16,"n_neighbors":7,"max_samples":0.40,"max_features":0.50},
 {"name":"bag32_k7_s50_f75","n_estimators":32,"n_neighbors":7,"max_samples":0.50,"max_features":0.75},
 {"name":"bag32_k11_s65_f50","n_estimators":32,"n_neighbors":11,"max_samples":0.65,"max_features":0.50},
]
def fit_fold(config,fold):
    (Xtr,ytr,ntr),(Xv,yv,nv),(Xt,yt,nt)=DATA[fold]
    est=BaggingClassifier(
        estimator=KNeighborsClassifier(n_neighbors=config["n_neighbors"],weights="distance",n_jobs=1),
        n_estimators=config["n_estimators"],max_samples=config["max_samples"],
        max_features=config["max_features"],bootstrap=True,bootstrap_features=False,
        random_state=46000+fold,n_jobs=1
    )
    est.fit(Xtr,ytr)
    pred=[]
    for split,X,y,names in [("valid",Xv,yv,nv),("test",Xt,yt,nt)]:
        proba=est.predict_proba(X)
        ix=list(est.classes_).index("NotNormal")
        df=pd.DataFrame({"fold":fold,"split":split,"name":names,"label":y,
                         "probs_NotNormal":proba[:,ix]})
        df["pred"]=np.where(df.probs_NotNormal>=0.5,"NotNormal","Normal")
        pred.append(df)
    print("DONE",config["name"],fold,flush=True)
    return pd.concat(pred,ignore_index=True)

def stats(df):
    mat=confusion_matrix(df.label,df.pred,labels=["Normal","NotNormal"]).tolist()
    return {"mcc":float(matthews_corrcoef(df.label,df.pred)),
            "accuracy":float(accuracy_score(df.label,df.pred)),
            "confusion_matrix":mat,"n":int(len(df))}
res={}
for config in configs:
    start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fit_fold,config,fold) for fold in range(1,11)]
        frames=[future.result() for future in as_completed(futures)]
    df=pd.concat(frames,ignore_index=True).sort_values(["split","fold","name"])
    assert len(df)==486 and all(len(df[df.split==s])==243 and df[df.split==s].name.is_unique for s in ("valid","test"))
    df.to_csv(OUT/(config["name"]+"_predictions.csv"),index=False)
    res[config["name"]]={"config":config,"valid":stats(df[df.split=="valid"]),
                         "test":stats(df[df.split=="test"]),
                         "fold_valid_mcc":[stats(df[(df.split=="valid")&(df.fold==f)])["mcc"] for f in range(1,11)],
                         "fold_test_mcc":[stats(df[(df.split=="test")&(df.fold==f)])["mcc"] for f in range(1,11)],
                         "elapsed_seconds":round(time.time()-start,2)}
    (OUT/"results_all.json").write_text(json.dumps(res,indent=2))
    print("RESULT",config["name"],"VALID",res[config["name"]]["valid"],"TEST",res[config["name"]]["test"],flush=True)
selected=max(res,key=lambda name:res[name]["valid"]["mcc"])
output={"selection_rule":"Highest pooled validation MCC only; no use of test to select",
"selected_config":selected,"selected":res[selected],
"baseline_trial06":{"validation_mcc":float(matthews_corrcoef(valid_orig.label,valid_orig.pred)),
"test_mcc":float(matthews_corrcoef(test_orig.label,test_orig.pred))},
"results_all":res,
"method":"sklearn BaggingClassifier over frozen ArcFace+inverseTriplet+FGSM 80% embeddings, weighted kNN base learners, bootstrapped training samples and feature subspaces, separate classifier per CV fold"}
(OUT/"summary.json").write_text(json.dumps(output,indent=2))
print("FINAL_SUMMARY",json.dumps(output,indent=2),flush=True)
