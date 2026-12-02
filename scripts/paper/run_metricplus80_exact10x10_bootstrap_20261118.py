#!/usr/bin/env python3
import os,json
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix
R=Path("/home/simon/otitenet")
S=R/"paper_outputs/otitenet_v2_hpo_cv10_joint80_corrected153_20261103/binary/0p8"
OUT=R/"paper_outputs/metricplus80_exact10x10_bootstrap_20261118";OUT.mkdir(parents=True,exist_ok=True)
v0=pd.read_csv(S/"trial06_pooled_valid_predictions.csv")
t0=pd.read_csv(S/"trial06_pooled_test_predictions.csv")
def score(y,p):return float(matthews_corrcoef(y,p))
def stats(df):
 return {"mcc":score(df.label,df.pred),"acc":float(accuracy_score(df.label,df.pred)),
  "cm":confusion_matrix(df.label,df.pred,labels=["Normal","NotNormal"]).tolist(),"n":len(df)}
def foldrun(f):
 V=v0[v0.fold==f];T=t0[t0.fold==f]
 assert V.source_prediction_csv.nunique()==T.source_prediction_csv.nunique()==1
 home=Path(V.source_prediction_csv.iloc[0]).parent
 assert home==Path(T.source_prediction_csv.iloc[0]).parent
 data={}
 for split,source in (("train",None),("valid",V),("test",T)):
  with np.load(home/(split+"_encodings.npz"),allow_pickle=True) as z:
   X=z["embeddings"].astype(np.float32);labels=z["labels"].astype(str);names=z["names"].astype(str)
  if source is not None:
   assert len(names)==len(source) and set(names)==set(source.name)
   assert all(dict(zip(source.name,source.label))[n]==l for n,l in zip(names,labels))
  data[split]=(X,labels,names)
 X,y,_=data["train"]
 rng=np.random.default_rng(20261118+f)
 pp={"valid":[],"test":[]}
 details=[]
 for b in range(10):
  sample=rng.choice(len(y),size=len(y),replace=True)
  model=KNeighborsClassifier(n_neighbors=5,weights="distance",n_jobs=1).fit(X[sample],y[sample])
  item={"fold":f,"learner":b+1,"unique_train_images":int(len(np.unique(sample)))}
  for split in ("valid","test"):
   xx,labels,names=data[split]
   prob=model.predict_proba(xx)[:,list(model.classes_).index("NotNormal")]
   pp[split].append(prob)
   item[split+"_mcc"]=score(labels,np.where(prob>=0.5,"NotNormal","Normal"))
  details.append(item)
 frames=[]
 for split in ("valid","test"):
  xx,labels,names=data[split]
  prob=np.mean(np.vstack(pp[split]),axis=0)
  df=pd.DataFrame({"fold":f,"split":split,"name":names,"label":labels,"prob_NotNormal":prob})
  df["pred"]=np.where(prob>=0.5,"NotNormal","Normal")
  frames.append(df)
 print("DONE_FOLD",f,flush=True)
 return pd.concat(frames,ignore_index=True),details
with ThreadPoolExecutor(max_workers=4) as ex:
 future=[ex.submit(foldrun,f) for f in range(1,11)]
 outcome=[x.result() for x in as_completed(future)]
pred=pd.concat([x[0] for x in outcome],ignore_index=True).sort_values(["split","fold","name"])
ind=pd.DataFrame([v for x in outcome for v in x[1]]).sort_values(["fold","learner"])
assert len(ind)==100
for s in ("valid","test"):
 q=pred[pred.split==s]
 assert len(q)==243 and q.name.is_unique
pred.to_csv(OUT/"ensemble_predictions.csv",index=False)
ind.to_csv(OUT/"individual_learners.csv",index=False)
report={
 "protocol":{"folds":10,"learners_per_fold":10,"total_learners":100,
 "encoder":"frozen Metric+ 80% trial06",
 "bootstrap":"sample with replacement from each fold training encodings, size same as original train",
 "learner":"distance-weighted kNN k=5",
 "ensemble":"average 10 per-model NotNormal probabilities, threshold 0.5",
 "selection":"None; pre-specified settings, no test-based tuning"},
 "original":{"valid":stats(v0),"test":stats(t0)},
 "ensemble":{s:stats(pred[pred.split==s]) for s in ("valid","test")},
 "fold_mcc":{s:[score(g.label,g.pred) for _,g in pred[pred.split==s].groupby("fold")] for s in ("valid","test")},
 "individual_learner_mcc":{s:{"mean":float(ind[s+"_mcc"].mean()),"sd":float(ind[s+"_mcc"].std(ddof=1))} for s in ("valid","test")}
}
for s in ("valid","test"):
 a=np.array(report["fold_mcc"][s])
 report["ensemble_fold_mean_sd_"+s]={"mean":float(a.mean()),"sd":float(a.std(ddof=1))}
(OUT/"summary.json").write_text(json.dumps(report,indent=2))
print("FINAL_SUMMARY",json.dumps(report),flush=True)
