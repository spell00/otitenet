#!/usr/bin/env python3
"""Clinical-only source-of-truth overrides for the 2026-11-02 retraction decision.

No mutation of original data or previously evaluated experiment CSVs.
"""
from pathlib import Path
import csv
import json
import hashlib
import pandas as pd

ROOT=Path("/home/simon/otitenet")
OUT=ROOT/"data/perforation_v4_20261101"
DATA={
    "0051-D-13Mars2026.jpeg":("Normal","isolated tympanic retraction"),
    "0075-D-13Mai2026.jpeg":("Normal","isolated tympanic retraction"),
    "0075-G-13Mai2026.jpeg":("Normal","isolated tympanic retraction, originally Normal"),
    "0071-D-04mai2026.jpeg":("Normal","mild tympanic retraction"),
    "0071-G-04mai2026.jpeg":("Normal","mild tympanic retraction"),
    "0088-G-2Juin2026.JPEG":("Normal","mild tympanic retraction"),
    "0127-G-7juillet2026.jpeg":("Normal","mild tympanic retraction"),
    "0120-G-6juillet2026.JPEG":("Normal","postsurgical tympanic retraction/remodeling, no distinct active pathology documented"),
    "0051-G-13Mars2026.jpeg":("Otitis","retraction with documented OME; Otitis takes precedence"),
    "0135-G-8juillet2026.JPEG":("Otitis","retraction with chronic otitis; Otitis takes precedence"),
}
TRACKS={
    "binary":ROOT/"data/patient_inductive_v4_perforation20261101_binary",
    "three":ROOT/"data/otitenet_softmax3_perforation20261102",
    "five":ROOT/"data/otitenet_softmax5_perforation20261102",
}
files={}
rows=[]
for mode,folder in TRACKS.items():
    manifest=None
    if mode=="binary":
        manifest=folder/"scenarios_binary_fixedbest_20261102.csv"
    else:
        manifest=folder/"scenarios.csv"
    scenarios=pd.read_csv(manifest)
    assert len(scenarios)==30
    files[mode]=scenarios.iloc[0].dataset_path
    data=pd.read_csv(Path(files[mode])/"infos.csv")
    for name,(specific,reason) in DATA.items():
        match=data[data.name==name]
        assert len(match)==1,(mode,name,len(match))
        lab= "Normal" if specific=="Normal" else ("Otitis" if mode=="five" else "NotNormal")
        rows.append({"image_name":name,"experiment":mode,"old_label":match.iloc[0]["label"],"new_label":lab,
            "decision":reason,"clinical_source":"MASTER+rapport_de_stage","apply_to_new_25pct_rebuild":True})
path=OUT/"quebec_retraction_label_overrides_20261102.csv"
with path.open("w",newline="") as handle:
    writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
source_sha={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
    [ROOT/"data/datasets/inference/LOG_Entrainement_IA.xlsx",
     ROOT/"data/datasets/inference/Log.IMAGES.TYMPANS.rapport_de_stage (2).xlsx"]}
report={"images":len(DATA),"isolated_normal":8,"concomitant_otitis":2,
        "no_explicit_retractions_in_2775_external_source_labels":True,
        "source_hashes":source_sha,
        "old_trained_scenarios_altered":False,
        "remarks":"All isolated retractions are Normal, independent of mild/severe grade; documented concurrent disease takes priority."}
(OUT/"quebec_retraction_label_policy_20261102.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
for mode in TRACKS:
    changes=[r for r in rows if r["experiment"]==mode and r["old_label"]!=r["new_label"]]
    print(mode,"planned changes for corrected new experiments",len(changes),
          [(r["image_name"],r["old_label"],r["new_label"]) for r in changes])
print("SAVED",path)
