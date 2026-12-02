#!/usr/bin/env python3
"""Near-duplicate image audit against historical OtiteNet sources.
Use pHash and RGB 48x48 jointly. Candidate-only, does not modify training."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib,csv,json,re
import cv2
import numpy as np
R=Path("/home/simon/otitenet")
BASE=R/"data/perforation_v4_20261101"
SRC=R/"data/datasets/external/perforation_candidates_20261101"
histfile=next((R/"data/patient_inductive_v3_cv4x5_4classes").glob("*/infos.csv"))
all_hist=list(csv.DictReader(histfile.open()))
hist_dir=histfile.parent
ext={r["name"]:r for r in csv.DictReader((BASE/"external_manifest.csv").open())}
selected=[r for r in csv.DictReader((BASE/"external_manifest_no_duplicates_candidates_20261102.csv").open())]
assert len(selected)==89
historic=[r for r in all_hist if r["dataset"] in ("Banque_Comert_Turquie_2020_jpg","Banque_Viscaino_Chili_2020","Banque_Calaman_USA_2020_trie_CM","GMFUNL_jan2023","inference")]
assert len(historic)==2194
items=[dict(dataset=r["dataset"],name=r["name"],path=(hist_dir/r["name"]).resolve(),raw_label=r["raw_label"],source_path=str(r["name"])) for r in historic]
items += [dict(dataset=r["dataset"],name=r["name"],path=SRC/r["source_path"],raw_label=r["raw_label"],source_path=r["source_path"]) for r in selected]
assert len(items)==2283
def load(item):
 im=cv2.imread(str(item["path"]),cv2.IMREAD_COLOR)
 if im is None:raise RuntimeError(item["path"])
 sm=cv2.resize(im,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
 D=cv2.dct(small)
 vals=D[:8,:8].reshape(-1); med=np.median(vals[1:])
 bits=np.packbits((vals>med).astype(np.uint8)).tobytes()
 return (sm.reshape(-1),bits,hashlib.sha256(item["path"].read_bytes()).hexdigest(),im.shape[:2])
print("INDEX",len(items),flush=True)
arr=[load(x) for x in items]
X=np.vstack([v[0] for v in arr])
H=np.frombuffer(b"".join(v[1] for v in arr),dtype=np.uint8).reshape(-1,8)
byds=defaultdict(list)
for i,it in enumerate(items):byds[it["dataset"]].append(i)
histidx=np.array([i for i,x in enumerate(items) if x["dataset"] not in ("DeepORL","perforation-CSOM")])
candidx=np.array([i for i,x in enumerate(items) if x["dataset"] in ("DeepORL","perforation-CSOM")])
# cosine? RGB RMS for fixed resized images; exact comparison grayscale and color
A=X[candidx]
B=X[histidx]
# float32 sums and matrix products with chunks to avoid >1GB intermediates
scores=np.zeros((len(candidx),len(histidx)),dtype=np.float32)
bsum=(B*B).sum(1)
for k in range(0,len(candidx),16):
 C=A[k:k+16]
 scores[k:k+len(C)]=np.maximum(0,(C*C).sum(1)[:,None]+bsum[None,:]-2*C@B.T)
scores=np.sqrt(scores/X.shape[1])
pdist=np.unpackbits(np.bitwise_xor(H[candidx,None,:],H[None,histidx,:]),axis=2).sum(2)
results=[]
for k,i in enumerate(candidx):
 j=int(histidx[np.argmin(scores[k])]);best_rgb=float(scores[k].min())
 jj=int(histidx[np.argmin(pdist[k])]);best_hash=int(pdist[k].min())
 # top 1 color and top1 phash, may differ
 results.append(dict(dataset=items[i]["dataset"],image=items[i]["name"],original=items[i]["source_path"],raw_label=items[i]["raw_label"],
           nearest_rgb_dataset=items[j]["dataset"],nearest_rgb_image=items[j]["name"],rgb48_rmse=round(best_rgb,4),
           nearest_phash_dataset=items[jj]["dataset"],nearest_phash_image=items[jj]["name"],phash_hamming=best_hash,
           exact_sha_matches=int(any(arr[i][2]==arr[u][2] for u in histidx)),
           near_duplicate_candidate=bool(best_rgb<=5.0 or (best_hash<=4 and scores[k, np.where(histidx==jj)[0][0]]<=12))))
# Within source and cross-external
intra=[]
for ii,i in enumerate(candidx):
 for j in candidx[ii+1:]:
  a=items[i];b=items[j]
  rgb=float(np.sqrt(np.mean((X[i]-X[j])**2)))
  bits=int(np.unpackbits(np.bitwise_xor(H[i],H[j])).sum())
  if bits<=6 or rgb<=14:
   intra.append(dict(source_a=a["dataset"],image_a=a["name"],source_b=b["dataset"],image_b=b["name"],
                     rgb48_rmse=round(rgb,4),phash_hamming=bits,
                     likely_same_image=bool(rgb<=5 or (bits<=4 and rgb<=12))))
def tocsv(path,rows):
 with path.open("w",newline="") as o:
  w=csv.DictWriter(o,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
tocsv(BASE/"audit_deeporl_csom_vs_historic_20261102.csv",results)
if intra:tocsv(BASE/"audit_deeporl_csom_internal_similarity_20261102.csv",intra)
print("NEAREST_BY_SOURCE")
for ds in ("DeepORL","perforation-CSOM"):
 d=[r for r in results if r["dataset"]==ds]
 print(ds,"N",len(d),"min RGB",min(r["rgb48_rmse"] for r in d),"median",np.median([r["rgb48_rmse"] for r in d]),"nearest pHash",min(r["phash_hamming"] for r in d),
       "suspects",sum(r["near_duplicate_candidate"] for r in d),"exact",sum(r["exact_sha_matches"] for r in d))
 print(" TOP 10",sorted(d,key=lambda x:x["rgb48_rmse"])[:10])
print("INTERNAL",len(intra),"strong",sum(r["likely_same_image"] for r in intra))
print("STRONG internal pairs", [r for r in intra if r["likely_same_image"]][:50])
(BASE/"audit_deeporl_csom_summary_20261102.json").write_text(json.dumps({
 "n_historical":len(histidx),"n_candidate":len(candidx),
 "matches_to_historical":sum(r["near_duplicate_candidate"] for r in results),
 "internal_strong_pairs":sum(r["likely_same_image"] for r in intra),
 "thresholds":{"rgb48_rmse":5,"phash_hamming_with_rgb":4,"rgb_max_for_phash_case":12},
 "report_is_automated":"manual review recommended for borderline matches"},
 ensure_ascii=False,indent=2)+"\n")
