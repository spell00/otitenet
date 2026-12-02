from pathlib import Path
import pandas as pd
from collections import Counter
root=Path("/home/simon/otitenet/data")
tasks={mode:pd.read_csv(root/f"otitenet_clean_cv4x5_20261102_{mode}"/"scenarios.csv") for mode in ["binary","three","five"]}
seen=Counter()
for i in range(20):
 q={}
 for mode,m in tasks.items():
  p=Path(m.iloc[i].dataset_path)/"infos.csv"
  d=pd.read_csv(p,keep_default_na=False)
  v=d[d.dataset=="inference"].set_index("name")
  q[mode]=v
  assert len(d)==(2263 if mode=="five" else 2269)
  assert len(d[d.dataset=="DeepORL"])==68 and len(d[d.dataset=="perforation-CSOM"])==7
  assert (d[d.dataset!="inference"].group=="train").all()
  assert d[d.dataset=="DeepORL"].subject_id.nunique()==68
  assert d[d.dataset=="perforation-CSOM"].subject_id.nunique()==7
 for name,row in q["five"].iterrows():
  assert row.group==q["binary"].loc[name,"group"]==q["three"].loc[name,"group"]
  binary=q["binary"].loc[name,"label"]
  if row.label=="Normal": assert binary=="Normal"
  else:assert binary=="NotNormal"
 for name,row in q["three"].iterrows():
  assert row.group==q["binary"].loc[name,"group"]
  if row.label=="Normal": assert q["binary"].loc[name,"label"]=="Normal"
  else:assert q["binary"].loc[name,"label"]=="NotNormal"
 seen[tuple(q["binary"].group.value_counts().get(x,0) for x in ("train","valid","test"))]+=1
print("CROSS_MODE_VALIDATION_OK",len(tasks["binary"]), "unique_quebec_split_sizes",len(seen), "split_sizes",dict(seen))
