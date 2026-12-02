#!/usr/bin/env python3
"""Frozen corrected Quebec clinical label table for future 50/25/25 retraining."""
import pandas as pd
import hashlib
import json
from pathlib import Path
ROOT=Path("/home/simon/otitenet")
base=ROOT/"data/perforation_v4_20261101"
override=pd.read_csv(base/"quebec_retraction_label_overrides_20261102.csv")
folders={"binary":"data/patient_inductive_v4_perforation20261101_binary",
    "three":"data/otitenet_softmax3_perforation20261102",
    "five":"data/otitenet_softmax5_perforation20261102"}
qcs=[]
for mode,loc in folders.items():
    f=next((ROOT/loc).glob("*/infos.csv"))
    data=pd.read_csv(f,dtype=str,keep_default_na=False)
    qc=data[data.dataset.eq("inference")][["name","raw_label","label"]].copy()
    patch=dict(zip(override[override.experiment.eq(mode)].image_name,
                   override[override.experiment.eq(mode)].new_label))
    qc["corrected_label"]=qc["name"].map(patch).fillna(qc.label)
    assert qc["name"].is_unique
    if mode!="five":assert len(qc)==243
    qc=qc.rename(columns={"raw_label":f"{mode}_source_label",
                          "label":f"{mode}_old_label",
                          "corrected_label":f"{mode}_new_label"})
    qcs.append(qc.set_index("name"))
result=qcs[0].join(qcs[1],how="outer").join(qcs[2],how="outer")
assert len(result)==243
assert result.binary_new_label.notna().all() and result.three_new_label.notna().all()
assert set(result.binary_new_label)=={"Normal","NotNormal"}
assert set(result.three_new_label)=={"Normal","NotNormal"}
assert "Wax" not in set(result.three_new_label)
assert result.five_new_label.isna().sum()==1
assert set(result.five_new_label.dropna())=={"Normal","Otitis","Perforation","Other"}
result.reset_index().to_csv(base/"quebec_labels_corrected_for_cv4x5_20261102.csv",index=False)
summary={"total_quebec_images":243,"binary_label_counts":result.binary_new_label.value_counts().to_dict(),
         "three_label_counts":result.three_new_label.value_counts().to_dict(),
         "five_label_counts":result.five_new_label.value_counts().to_dict(),
         "five_unverified_excluded":result.five_new_label.isna().sum(),
         "original_staged_labels_untouched":True,
         "validation_protocol":"50/25/25 grouped by patient, 4 rotation folds x 5 partitions",
         "status":"corrected_labels_prepared; corrected 25pct image scenario directories and queues still require creation"}
(base/"quebec_labels_corrected_for_cv4x5_20261102.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=int))
print(json.dumps(summary,indent=2,ensure_ascii=False,default=int))
