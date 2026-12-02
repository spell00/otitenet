#!/usr/bin/env python3
"""Map uncomplicated tympanostomy tube images to Normal in prepared binary v4 runs.

Restores labels from immutable pre-binarization backups and updates *only*
the 30 new binary v4 scenario CSVs. Does not touch old folds or 4-class runs.
"""
import csv
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("/home/simon/otitenet")
BASE = ROOT / "paper_outputs/otitenet_perforation_binary_fixedbest_20261102"
DATA = ROOT / "data/patient_inductive_v4_perforation20261101_binary"
BACKUPS = BASE / "original_infos"
TUBE_ALIASES = {
    "tube", "earventulation", "tympanostomytubes",
    "aerateur transtympanique",
}
QC_EXCEPTIONS = {"00035-D-4août2025.jpeg", "00035-G-4août2025.jpeg"}

def normalize(value):
    decomp = unicodedata.normalize("NFKD", str(value))
    return "".join(c for c in decomp if not unicodedata.combining(c)).casefold().strip()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    status_path = BASE / "status.json"
    status = json.loads(status_path.read_text())
    assert status["state"] == "prepared_not_started", status["state"]
    assert not list((BASE / "jobs").glob("*.done.json")), "Training has already started"
    assert not list((BASE / "jobs").glob("*.log")), "Training logs exist; do not change data"
    audit = []
    summary = Counter()
    scenarios = sorted(DATA.glob("*/infos.csv"))
    backups = sorted(BACKUPS.glob("*.csv"))
    assert len(scenarios) == len(backups) == 30, (len(scenarios),len(backups))
    for path in scenarios:
        original = BACKUPS / (path.parent.name + ".csv")
        assert original.is_file(), original
        frame = pd.read_csv(original, dtype=str, keep_default_na=False)
        current = pd.read_csv(path, dtype=str, keep_default_na=False)
        assert len(frame)==len(current)==4969
        assert frame.name.tolist() == current.name.tolist()
        aliases = frame.raw_label.map(normalize).isin(TUBE_ALIASES)
        tubes = frame.label.eq("Tube") | aliases
        original_normals = frame.label.eq("Normal")
        mapped = (original_normals | tubes).map({True:"Normal",False:"NotNormal"})
        assert int(tubes.sum())==114, (path, Counter(frame.loc[tubes,"raw_label"]))
        assert (mapped[frame.name.isin(QC_EXCEPTIONS)]=="Normal").all()
        assert (mapped[frame.raw_label.map(normalize).isin({"otitexterna","otitiseksterna"})]=="NotNormal").all()
        assert set(mapped)=={"Normal","NotNormal"}
        assert set(current.label)=={"Normal","NotNormal"}
        # Preserve every existing data field and all group assignments.
        edited=current.copy()
        edited["label"]=mapped
        changes=current.label.ne(edited.label)
        assert changes.sum()==114, (path,changes.sum())
        assert set(current.loc[changes,"raw_label"].map(normalize)).issubset(TUBE_ALIASES)
        assert (current.loc[changes,"label"]=="NotNormal").all()
        assert (edited.loc[changes,"label"]=="Normal").all()
        assert (current.drop(columns=["label"])==edited.drop(columns=["label"])).all().all()
        tmp=path.with_suffix(".tmp.csv")
        edited.to_csv(tmp,index=False)
        tmp.replace(path)
        summary.update(edited.loc[changes,"raw_label"].tolist())
        audit.append({
            "scenario":path.parent.name,"relabeled_tube_images":int(changes.sum()),
            "train_tubes":int((changes & edited.group.eq("train")).sum()),
            "valid_tubes":int((changes & edited.group.eq("valid")).sum()),
            "test_tubes":int((changes & edited.group.eq("test")).sum()),
            "normal_total":int((edited.label=="Normal").sum()),
            "notnormal_total":int((edited.label=="NotNormal").sum()),
            "csv_sha256":sha(path)
        })
    with (BASE/"tube_only_relabel_per_scenario.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(audit[0]))
        writer.writeheader();writer.writerows(audit)
    status["binary_label_policy"]={
        "Normal":"Normal tympanum, uncomplicated tube, or the two Quebec-only external otitis exceptions",
        "NotNormal":"Any other source label, including Wax, chronic/perforation, otitis media and historical external otitis",
        "tube_only_source_count_per_scenario":dict(Counter(summary).items()),
        "tube_only_images_changed_per_scenario":114,
        "scenario_count":len(audit),
        "all_prior_experiments_untouched":True,
        "training_launched":False
    }
    status_path.write_text(json.dumps(status,indent=2,ensure_ascii=False)+"\n")
    preflight=BASE/"preflight_validation.json"
    if preflight.exists():
        p=json.loads(preflight.read_text())
        p.update({"tube_only_normal":True,"tube_only_relabels_per_scenario":114,
                  "total_scenarios":30, "training_launched":False})
        preflight.write_text(json.dumps(p,indent=2)+"\n")
    print("SCENARIOS",len(audit))
    print("PER_SCENARIO",Counter(a["relabeled_tube_images"] for a in audit))
    print("SOURCE_LABELS",dict(summary))
    print("EXAMPLE",audit[0])
    print("DONE")

if __name__=="__main__":
    main()
