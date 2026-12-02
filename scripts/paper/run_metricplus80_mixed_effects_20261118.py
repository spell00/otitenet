#!/usr/bin/env python3
"""Metric+ 80% frozen embeddings: logistic fixed vs site fixed vs site random intercept."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import sys,time,json,warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix
from scipy.special import expit
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
import scipy.sparse as sp

R=Path("/home/simon/otitenet");S=R/"paper_outputs/otitenet_v2_hpo_cv10_joint80_corrected153_20261103/binary/0p8"
O=R/"paper_outputs/metricplus80_dataset_mixed_effects_20261118";O.mkdir(parents=True,exist_ok=True)
V=pd.read_csv(S/"trial06_pooled_valid_predictions.csv");T=pd.read_csv(S/"trial06_pooled_test_predictions.csv")
def stats(q):
 return {"mcc":float(matthews_corrcoef(q.label,q.pred)),
 "accuracy":float(accuracy_score(q.label,q.pred)),
 "confusion_matrix":confusion_matrix(q.label,q.pred,labels=["Normal","NotNormal"]).tolist(),"n":int(len(q))}
def run_fold(fold):
 start=time.monotonic()
 vv=V[V.fold==fold];tt=T[T.fold==fold]
 d=Path(vv.source_prediction_csv.iloc[0]).parent
 manifest=R/f"data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_0p8/fold{fold:02d}/infos.csv"
 infos=pd.read_csv(manifest).set_index("name")
 assert infos.index.is_unique
 data={}
 for split,expected in (("train",None),("valid",vv),("test",tt)):
  with np.load(d/(split+"_encodings.npz"),allow_pickle=True) as z:
   x=z["embeddings"].astype(np.float64);y=z["labels"].astype(str);names=z["names"].astype(str)
  if expected is not None:
   assert len(names)==len(expected) and set(names)==set(expected.name)
   assert all(dict(zip(expected.name,expected.label))[n]==l for n,l in zip(names,y))
  sites=infos.loc[names,"dataset"].astype(str).to_numpy()
  data[split]=(x,y,names,sites)
 x,y,_,sites=data["train"]
 assert sum(sites=="inference")>=190
 # Fit scaling and PCA on training embeddings only.
 scl=StandardScaler()
 xs=scl.fit_transform(x)
 pca=PCA(n_components=8,random_state=45)
 xx=pca.fit_transform(xs)
 zsc=StandardScaler()
 xx=zsc.fit_transform(xx)
 feat={}
 for split,(xxraw,labels,names,site) in data.items():
  zi=zsc.transform(pca.transform(scl.transform(xxraw))) if split!="train" else xx
  feat[split]=zi
 ybin=(y=="NotNormal").astype(int)
 onehot=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
 onehot.fit(sites[:,None])
 site_mat={s:onehot.transform(dat[3][:,None]) for s,dat in data.items()}
 configs={}
 # Baseline regularized logistic on embeddings.
 plain=LogisticRegression(C=0.3,max_iter=500,random_state=45,solver="lbfgs")
 plain.fit(xx,ybin)
 configs["logistic_pca8"]={s:plain.predict_proba(feat[s])[:,1] for s in ("valid","test")}
 # Fixed effect site intercepts; drop first to avoid collinear intercept.
 fixed=LogisticRegression(C=0.3,max_iter=500,random_state=45,solver="lbfgs")
 fixed.fit(np.column_stack([xx,site_mat["train"][:,1:]]),ybin)
 configs["fixed_site_pca8"]={s:fixed.predict_proba(np.column_stack([feat[s],site_mat[s][:,1:]]))[:,1] for s in ("valid","test")}
 # Bayesian logistic GLMM, random intercept by dataset, shared variance.
 exog=sm.add_constant(xx,has_constant="add")
 exog_vc=sp.csr_matrix(site_mat["train"])
 mod=BinomialBayesMixedGLM(ybin,exog,exog_vc,np.zeros(exog_vc.shape[1],dtype=int),
                          vcp_p=.5,fe_p=2)
 with warnings.catch_warnings(record=True) as ws:
  warnings.simplefilter("always")
  res=mod.fit_vb(fit_method="BFGS",minim_opts={"maxiter":200,"gtol":1e-5})
  warn=[str(w.message) for w in ws]
 vc=np.asarray(res.vc_mean)
 configs["random_site_glmm_pca8"]={s:expit(sm.add_constant(feat[s],has_constant="add")@res.fe_mean+site_mat[s]@vc) for s in ("valid","test")}
 records=[]
 for name,ps in configs.items():
  for split,p in ps.items():
   _,labs,names,site=data[split]
   frame=pd.DataFrame({"fold":fold,"model":name,"split":split,"name":names,"label":labs,"site":site,"prob_NotNormal":p})
   frame["pred"]=np.where(p>=0.5,"NotNormal","Normal")
   records.append(frame)
 out=pd.concat(records,ignore_index=True)
 print("FOLD_DONE",fold,round(time.monotonic()-start,2),"GLMMlogSD",np.asarray(res.vcp_mean).tolist(),"warnings",warn[:2],flush=True)
 return out,{"fold":fold,"glmm_vcp_mean":np.asarray(res.vcp_mean).tolist(),"glmm_random_effects":dict(zip(onehot.categories_[0].tolist(),vc.tolist())),"warnings":warn}
with ThreadPoolExecutor(max_workers=3) as executor:
 futures=[executor.submit(run_fold,i) for i in range(1,11)]
 done=[f.result() for f in as_completed(futures)]
a=pd.concat([d[0] for d in done],ignore_index=True).sort_values(["model","split","fold","name"])
a.to_csv(O/"predictions_all.csv",index=False)
allstats={}
for model,g in a.groupby("model"):
 allstats[model]={}
 for split in ("valid","test"):
  q=g[g.split==split]
  assert len(q)==243 and q.name.is_unique
  folds=[stats(q[q.fold==f])["mcc"] for f in range(1,11)]
  allstats[model][split]={"pooled":stats(q),"fold_mean":float(np.mean(folds)),"fold_sd":float(np.std(folds,ddof=1)),"fold_mcc":folds}
 print("RESULT",model,"VALID",allstats[model]["valid"]["pooled"]["mcc"],"TEST",allstats[model]["test"]["pooled"]["mcc"],flush=True)
best=max(allstats,key=lambda m:allstats[m]["valid"]["pooled"]["mcc"])
report={"baseline":{"valid":stats(V),"test":stats(T)},"models":allstats,"selected_by_validation_only":best,
"protocol":"10-fold frozen Metric+ 80% embeddings, PCA 8 train-only, logistic, regularized dataset fixed intercept, Bayesian binomial dataset random intercept (statsmodels fit_vb); Quebec support in training used for random effect; no validation/test fitting",
"fit_details":[d[1] for d in done]}
(O/"summary.json").write_text(json.dumps(report,indent=2))
print("FINAL",best,json.dumps({"valid":allstats[best]["valid"]["pooled"],"test":allstats[best]["test"]["pooled"]}),flush=True)
