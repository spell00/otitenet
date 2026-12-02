#!/usr/bin/env python3
"""Rebuild OtiteNet corrected patient-grouped CV4x5 datasets, without altering historical runs.

- Quebec 50/25/25 group partitions reused identically across all three modes.
- Clinical labels from audited 243-row table (does not rewrite original classes.csv).
- TFS, Figshare, Zenodo entirely excluded.
- DeepORL clustered into likely distinct images, CSOM one frame per source video.
- External sources train-only. Metadata and audit reports reproducible.
"""
from pathlib import Path
import csv,json,os,collections,hashlib,shutil
import pandas as pd

ROOT=Path("/home/simon/otitenet")
AUDIT=ROOT/"data/perforation_v4_20261101"
SOURCE=ROOT/"data/patient_inductive_v3_cv4x5_4classes"
EXT=pd.read_csv(AUDIT/"external_manifest_clean_cv4x5_20261102.csv",dtype=str,keep_default_na=False)
QC=pd.read_csv(AUDIT/"quebec_labels_corrected_for_cv4x5_20261102.csv",dtype=str,keep_default_na=False).set_index("name")
BASE=pd.read_csv(SOURCE/"scenarios.csv")
assert (len(BASE),len(QC),len(EXT))==(20,243,75)
assert EXT.dataset.value_counts().to_dict()=={"DeepORL":68,"perforation-CSOM":7}
assert set(EXT.dataset)=={"DeepORL","perforation-CSOM"}
tracks={
 "binary":{"name":"otitenet_clean_cv4x5_20261102_binary","valid_labels":{"Normal","NotNormal"},"qc_col":"binary_new_label"},
 "three":{"name":"otitenet_clean_cv4x5_20261102_three","valid_labels":{"Normal","NotNormal","Wax"},"qc_col":"three_new_label"},
 "five":{"name":"otitenet_clean_cv4x5_20261102_five","valid_labels":{"Normal","Otitis","Perforation","Other","Wax"},"qc_col":"five_new_label"}
}
staged={}
for mode,legacy in [("three","otitenet_softmax3_perforation20261102"),("five","otitenet_softmax5_perforation20261102")]:
 first=next((ROOT/"data"/legacy).glob("*/infos.csv"))
 df=pd.read_csv(first,dtype=str,keep_default_na=False)
 hist=df[df.dataset.ne("inference")]
 assert hist.name.is_unique
 staged[mode]=hist.set_index("name").label.to_dict()
def label_of(row,mode):
 ds=row["dataset"];name=row["name"];lab=row["label"]
 if ds=="inference":
  assert name in QC.index,name
  return QC.loc[name,tracks[mode]["qc_col"]]
 if mode=="binary":
  return "Normal" if lab in ("Normal","Tube") else "NotNormal"
 if mode=="three":
  assert name in staged["three"],(mode,ds,name)
  return staged["three"][name]
 return staged["five"].get(name,"")
def ensure_link(link,target):
 if link.is_symlink():
  assert link.resolve()==target.resolve(),(link,target)
 elif link.exists():
  raise RuntimeError(f"Refusing to overwrite preexisting non-symlink file {link}")
 else:
  os.symlink(str(target.resolve()),str(link))
def case_aware_external_name(r):
 return r["subject_id"]

source_manifest_sha=hashlib.sha256((AUDIT/"external_manifest_clean_cv4x5_20261102.csv").read_bytes()).hexdigest()
qc_sha=hashlib.sha256((AUDIT/"quebec_labels_corrected_for_cv4x5_20261102.csv").read_bytes()).hexdigest()
reports=[]
for mode,task in tracks.items():
 output=ROOT/"data"/task["name"]
 assert not output.exists(),f"Refusing to overwrite existing new dataset: {output}"
 output.mkdir(parents=True)
 rows=[]
 baseline=None
 for _,ref in BASE.sort_values("repeat").iterrows():
  oldpath=Path(ref.dataset_path)
  assert oldpath.exists()
  olddf=pd.read_csv(oldpath/"infos.csv",dtype=str,keep_default_na=False)
  assert len(olddf)==2194
  assert set(olddf.dataset)=={"Banque_Calaman_USA_2020_trie_CM","Banque_Comert_Turquie_2020_jpg",
                             "Banque_Viscaino_Chili_2020","GMFUNL_jan2023","inference"}
  assert len(olddf[olddf.dataset=="inference"])==243
  newpath=output/f"repeat{int(ref['repeat']):02d}_partition{int(ref.partition_repeat)}_cv{int(ref.cv_run)}"
  newpath.mkdir()
  cleaned=[]
  dropped=[]
  for row in olddf.to_dict("records"):
   label=label_of(row,mode)
   if not label:
    dropped.append({"dataset":row["dataset"],"name":row["name"],
                    "reason":"Unresolved 5class source label; excluded not guessed"})
    continue
   assert label in task["valid_labels"],(mode,row["name"],label)
   row["label"]=label
   src=oldpath/row["name"]
   assert src.is_file(),src
   ensure_link(newpath/row["name"],src)
   cleaned.append(row)
  for row in EXT.to_dict("records"):
   name=row["name"]
   if mode=="binary":
    label="Normal" if row["label"]=="Normal" else "NotNormal"
   else:
    assert name in staged[mode],(mode,name)
    label=staged[mode][name]
   assert label in task["valid_labels"],(mode,name,label)
   newrow={"dataset":row["dataset"],"name":name,"raw_label":row["raw_label"],
           "label":label,"group":"train","subject_id":case_aware_external_name(row)}
   src=AUDIT/"external_images_64"/name
   assert src.is_file(),src
   ensure_link(newpath/name,src)
   cleaned.append(newrow)
  frame=pd.DataFrame(cleaned,columns=olddf.columns)
  assert frame.name.is_unique
  assert not frame[(frame.dataset!="inference")&(frame.group!="train")].shape[0]
  assert frame[frame.dataset.isin(["tfs_multiclass1","tfs_multiclass2","figshare_eardrum","zenodo_otomatch"])].empty
  assert frame.dataset.value_counts().get("DeepORL")==68
  assert frame.dataset.value_counts().get("perforation-CSOM")==7
  q=frame[frame.dataset=="inference"]
  assert q.subject_id.nunique()==olddf[olddf.dataset=="inference"].subject_id.nunique()
  assert q.groupby("subject_id").group.nunique().max()==1
  assert "unused" not in set(q.group)
  assert set(q.group)=={"train","valid","test"}
  # each split is essentially 50/25/25 image counts. grouped patients drive small variations.
  for role in ("train","valid","test"):
   val=int((q.group==role).sum())
   assert (105<=val<=140 if role=="train" else 50<=val<=70),(mode,role,val)
  frame.to_csv(newpath/"infos.csv",index=False)
  if ref['repeat']==1:
   baseline={"dataset_counts":frame.dataset.value_counts().to_dict(),
             "label_counts":frame.label.value_counts().to_dict(),
             "quebec_group_counts":q.group.value_counts().to_dict(),
             "dropped_first_repeat":dropped}
  m=ref.to_dict()
  m.update(evaluation_protocol=task["name"],dataset_path=str(newpath),
           original_rows=int(len(olddf)),
           new_training_external=int(len(EXT)),
           dropped_labels=int(len(dropped)),
           inference_train=int((q.group=="train").sum()),
           inference_valid=int((q.group=="valid").sum()),
           inference_test=int((q.group=="test").sum()),
           inference_unused=0,
           historical_train=int(((frame.dataset!="inference") & frame.group.eq("train")).sum()))
  rows.append(m)
  if int(ref['repeat'])%4==0:
   print(mode,"completed",int(ref['repeat']),"/20",flush=True)
 assert len(rows)==20
 pd.DataFrame(rows).to_csv(output/"scenarios.csv",index=False)
 # ensure all 5 patient-group rotations use 243 Qc images (242 for one ambiguous 5 class)
 report={"dataset":task["name"],"created_scenarios":len(rows),
         "source_patient_cv":"data/patient_inductive_v3_cv4x5_4classes/scenarios.csv",
         "corrected_quebec_labels":"data/perforation_v4_20261101/quebec_labels_corrected_for_cv4x5_20261102.csv",
         "corrected_quebec_labels_sha256":qc_sha,
         "external_manifest_sha256":source_manifest_sha,
         "new_external_training_images":len(EXT),
         "external_source_counts":EXT.dataset.value_counts().to_dict(),
         "historical_sources_retained":["Calaman_USA","Comert_Turquie","Viscaino_Chili","GMFUNL"],
         "excluded_external_sources":["figshare_eardrum","tfs_multiclass1","tfs_multiclass2","zenodo_otomatch"],
         "base_scenarios_modified":False,
         "source_classes_csv_modified":False,
         "training_launched":False,
         "external_label_qc_warning":"One frame per CSOM video, and conservative near-duplicate clustering within DeepORL; clinical review remains necessary",
         "first_repeat":baseline}
 (output/"preprocessing_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
 reports.append(report)
 print("DONE",mode,baseline["dataset_counts"],"new",len(EXT),flush=True)
(AUDIT/"clean_cv4x5_build_reports_20261102.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2)+"\n")
