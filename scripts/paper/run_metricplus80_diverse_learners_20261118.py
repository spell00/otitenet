#!/usr/bin/env python3
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import time,json
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix
from sklearn.ensemble import BaggingClassifier,ExtraTreesClassifier,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
R=Path("/home/simon/otitenet")
P=R/"paper_outputs/otitenet_v2_hpo_cv10_joint80_corrected153_20261103/binary/0p8"
O=R/"paper_outputs/metricplus80_diverse_learners_20261118";O.mkdir(parents=True,exist_ok=True)
V=pd.read_csv(P/"trial06_pooled_valid_predictions.csv")
T=pd.read_csv(P/"trial06_pooled_test_predictions.csv")
data={}
for f in range(1,11):
 d=Path(V[V.fold==f].source_prediction_csv.iloc[0]).parent
 sets=[]
 for split,p in (("train",None),("valid",V[V.fold==f]),("test",T[T.fold==f])):
  with np.load(d/(split+"_encodings.npz"),allow_pickle=True) as a:
   x=a["embeddings"].astype(np.float32);y=a["labels"].astype(str);n=a["names"].astype(str)
  if p is not None:
   assert len(n)==len(p) and set(n)==set(p.name)
   assert all(dict(zip(p.name,p.label))[i]==j for i,j in zip(n,y))
  sets.append((x,y,n))
 data[f]=sets
def summary(p):
 return dict(mcc=float(matthews_corrcoef(p.label,p.pred)),
  acc=float(accuracy_score(p.label,p.pred)),
  cm=confusion_matrix(p.label,p.pred,labels=["Normal","NotNormal"]).tolist())
config=[
 ("logreg",lambda seed:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=400,random_state=seed))),
 ("svm_rbf",lambda seed:make_pipeline(StandardScaler(),SVC(C=2,gamma="scale",random_state=seed))),
 ("extra_trees",lambda seed:ExtraTreesClassifier(n_estimators=120,min_samples_leaf=2,max_features=.5,n_jobs=1,random_state=seed)),
 ("random_forest",lambda seed:RandomForestClassifier(n_estimators=120,min_samples_leaf=2,max_features="sqrt",n_jobs=1,random_state=seed)),
 ("boosted_pca64",lambda seed:make_pipeline(StandardScaler(),PCA(n_components=64,random_state=seed),HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,l2_regularization=2,random_state=seed))),
 ("bag_logreg",lambda seed:BaggingClassifier(estimator=LogisticRegression(C=.3,max_iter=400),n_estimators=16,max_samples=.65,max_features=.5,bootstrap=True,n_jobs=1,random_state=seed)),
 ("bag_svm",lambda seed:BaggingClassifier(estimator=SVC(C=2,gamma="scale"),n_estimators=16,max_samples=.65,max_features=.5,bootstrap=True,n_jobs=1,random_state=seed)),
 ("bag_trees",lambda seed:BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=8,min_samples_leaf=5),n_estimators=80,max_samples=.65,max_features=.5,bootstrap=True,n_jobs=1,random_state=seed))]
def run(n,fac,f):
 start=time.monotonic()
 (x,y,_),(v,vy,vn),(t,ty,tn)=data[f]
 c=fac(18000+f);c.fit(x,y)
 print("FOLD",n,f,round(time.monotonic()-start,1),flush=True)
 return pd.concat([pd.DataFrame(dict(split=s,fold=f,name=names,label=l,pred=c.predict(xx))) for s,xx,l,names in (("valid",v,vy,vn),("test",t,ty,tn))],ignore_index=True)
res={}
print("BASELINE",summary(V),summary(T),flush=True)
for n,fac in config:
 start=time.monotonic()
 with ThreadPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(run,n,fac,i) for i in range(1,11)]
  ds=[f.result() for f in as_completed(fs)]
 z=pd.concat(ds,ignore_index=True).sort_values(["split","fold","name"])
 for s in ("valid","test"):
  assert len(z[z.split==s])==243 and z[z.split==s].name.is_unique
 z.to_csv(O/(n+"_predictions.csv"),index=False)
 res[n]=dict(validation=summary(z[z.split=="valid"]),test=summary(z[z.split=="test"]),
  valid_fold_mcc=[summary(z[(z.split=="valid")&(z.fold==f)])["mcc"] for f in range(1,11)],
  test_fold_mcc=[summary(z[(z.split=="test")&(z.fold==f)])["mcc"] for f in range(1,11)],
  elapsed_s=round(time.monotonic()-start,1))
 (O/"partial.json").write_text(json.dumps(res,indent=2))
 print("RESULT",n,res[n]["validation"]["mcc"],res[n]["test"]["mcc"],flush=True)
best=max(res,key=lambda k:res[k]["validation"]["mcc"])
final=dict(baseline=dict(validation=summary(V),test=summary(T)),best_validation_only=best,models=res)
(O/"summary.json").write_text(json.dumps(final,indent=2))
print("FINAL",best,json.dumps(res[best]),flush=True)
