#!/usr/bin/env python3
"""Deduplicate DeepORL within-source and combine with audited 1-frame CSOM.
Retain originals, create versioned candidate manifest and line-level audit."""
from pathlib import Path
import csv,json,re
import cv2,numpy as np
ROOT=Path("/home/simon/otitenet")
BASE=ROOT/"data/perforation_v4_20261101"
SRC=ROOT/"data/datasets/external/perforation_candidates_20261101"
candidates=list(csv.DictReader((BASE/"external_manifest_no_duplicates_candidates_20261102.csv").open()))
deep=[r for r in candidates if r["dataset"]=="DeepORL"]
csom=[r for r in candidates if r["dataset"]=="perforation-CSOM"]
assert (len(deep),len(csom))==(82,7)
pairs=list(csv.DictReader((BASE/"audit_deeporl_sift_internal_20261102.csv").open()))
parent={r["name"]:r["name"] for r in deep}
def find(x):
 while parent[x]!=x:
  parent[x]=parent[parent[x]]
  x=parent[x]
 return x
def union(a,b):
 a,b=find(a),find(b)
 if a!=b:parent[max(a,b)]=min(a,b)
used=[]
for p in pairs:
 if p["label_a"]!=p["label_b"]:continue
 if int(p["affine_inliers"])>=25 and float(p["inlier_fraction"])>=.25:
  union(p["a"],p["b"]);used.append(p)
clusters={}
for row in deep:clusters.setdefault(find(row["name"]),[]).append(row)
chosen=set()
audits=[]
for ix,(key,group) in enumerate(sorted(clusters.items())):
 ranking=[]
 for r in group:
  im=cv2.imread(str(SRC/r["source_path"]))
  g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
  im_small=cv2.resize(g,(256,256))
  # normalized blur metric (lower values = blurrier)
  sharp=float(cv2.Laplacian(im_small,cv2.CV_64F).var())
  ranking.append((sharp,r))
 sharp,best=max(ranking,key=lambda x:x[0]);chosen.add(best["name"])
 for s,r in ranking:
  audits.append({"dataset":"DeepORL","name":r["name"],
                "source_path":r["source_path"],"original_raw_label":r["raw_label"],
                "cluster_id":f"DeepORL_cluster_{ix+1:03d}",
                "cluster_size":len(group),
                "selected":int(r["name"]==best["name"]),
                "sharpness_score":round(s,2),
                "selection_reason":"Representative with highest 256x256 Laplacian variance in SIFT-affine duplicate cluster",
                "clinically_reviewed":"no"})
assert len(audits)==82 and len(chosen)==len(clusters)
out_rows=[r for r in candidates if r["dataset"]=="perforation-CSOM" or r["name"] in chosen]
assert len(out_rows)==len(chosen)+7
def save(path,rows):
 with path.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
save(BASE/"deeporl_internal_dedup_audit_20261102.csv",audits)
save(BASE/"external_manifest_clean_cv4x5_20261102.csv",out_rows)
print("DEEPorl audit: 82 originals",len(clusters),"clusters",len(chosen),"kept","removed",82-len(chosen))
print("Clusters larger than 1:",[(x[0]["raw_label"],len(x),[r["source_path"].split("/")[-1][:35] for r in x]) for x in clusters.values() if len(x)>1])
print("External clean:",len(out_rows),"DeepORL",len(chosen),"CSOM",len(csom))
