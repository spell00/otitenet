#!/usr/bin/env python3
"""Build versioned 3-way and 5-way softmax datasets from OtiteNet's 4-class staging.
No training; never edit old v3/v4 or the existing binary experiment.
"""
from __future__ import annotations

import collections
import csv
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import openpyxl

ROOT = Path("/home/simon/otitenet")
BASE = ROOT / "data/patient_inductive_v4_perforation20261101_4classes"
OLD_SCENARIOS = ROOT / "data/patient_inductive_v3_rotating5fold_4classes/scenarios.csv"
EXT_MANIFEST = ROOT / "data/perforation_v4_20261101/external_manifest.csv"
OUT_ROOT = ROOT / "data"
TRACKS = {
    "three": ("otitenet_softmax3_perforation20261102", ["Normal","NotNormal","Wax"]),
    "five": ("otitenet_softmax5_perforation20261102", ["Normal","Otitis","Perforation","Other","Wax"]),
}
FILE_NAME_RE = re.compile(r"^0*(\d+)-([DG])",re.I)
RF_RE = re.compile(r"\.rf\.[^.]+$", re.I)

def norm(text):
    decomposed=unicodedata.normalize("NFKD",str(text or ""))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold().strip()

def source_key(name):
    return RF_RE.sub("",Path(name).stem).casefold().replace(" ","_")

def infer_patient(name):
    m=FILE_NAME_RE.match(name)
    return (int(m.group(1)),m.group(2).upper()) if m else None

def clinical_sources():
    book=ROOT/"data/datasets/inference/LOG_Entrainement_IA.xlsx"
    w=openpyxl.load_workbook(book,read_only=True,data_only=True)
    source={}
    for row in list(w["MASTER"].values)[7:]:
        for image_index,diag_index,comment_index in [(2,4,5),(3,6,7)]:
            filename=str(row[image_index] or "").strip()
            match=FILE_NAME_RE.match(filename)
            if not match: continue
            k=(int(match.group(1)),match.group(2).upper())
            source[k]=dict(diagnosis=str(row[diag_index] or ""),comment=str(row[comment_index] or ""),source="MASTER")
    stage=ROOT/"data/datasets/inference/Log.IMAGES.TYMPANS.rapport_de_stage (2).xlsx"
    w=openpyxl.load_workbook(stage,read_only=True,data_only=True)
    for row in list(w["Feuil1"].values)[2:]:
        for image_index,diag_index,comment_index in [(2,3,4),(5,6,7)]:
            filename=str(row[image_index] or "").strip()
            match=FILE_NAME_RE.match(filename)
            if not match:continue
            k=(int(match.group(1)),match.group(2).upper())
            diag=str(row[diag_index] or "")
            comment=str(row[comment_index] or "")
            if diag.strip() or comment.strip():
                source[k]=dict(diagnosis=diag,comment=comment,source="rapport_de_stage")
    return source

def clinical_label(row, clinical):
    """Return (five_class, confidence_tag, evidence) for a Quebec row."""
    if row["label"]=="Normal":
        return "Normal","original_normal_or_quebec_exception",""
    k=infer_patient(row["name"])
    info=clinical.get(k)
    if not info:
        return None,"unverified_clinical_subtype","no clinical entry found"
    diag=norm(info["diagnosis"])
    comment=norm(info["comment"])
    s=diag+" "+comment
    evidence=info["source"]+": "+info["diagnosis"]+" | "+info["comment"]
    if "perfor" in s:return "Perforation","explicit_perforation",evidence
    if "tube" in s and ("eczema" in s or "otite" in s or "perfor" in s):
        return "Other","tube_with_other_disease",evidence
    if "otite externe" in s and not any(v in s for v in ["perfor","otite moyenne","otite chronique"]):
        return "Normal","quebec_otitis_externa_exception",evidence
    if ("legere retraction" in s or "leger retraction" in s) and not any(v in s for v in ["ome","otite","perfor"]):
        return "Normal","mild_retraction_previously_normal",evidence
    if any(x in s for x in ["otite moyenne","otite chronique","otite sereuse","otite seromuqueuse","otite + myringite","otite +","otite fongique"]) or re.search(r"\bome\b",s):
        if "otite fongique" in s:return "Other","external_fungal_finding",evidence
        return "Otitis","specific_otitis_description",evidence
    if any(x in s for x in ["retraction","cholesteat","corps etrang","polype","saignement","myringosclerose",
                              "tympanoplast","mastoid","eczema","cavite","dysfonction"]):
        return "Other","specific_other_description",evidence
    if "normal" in diag and "anormal" not in diag and not comment.strip():
        return None,"original_label_conflicts_with_clinical_normal",evidence
    return None,"unverified_clinical_subtype",evidence

def tfs_refinements():
    """Preserve TFS2 perforation annotations when the same filename stem was retained from TFS1."""
    base=ROOT/"data/datasets/external/perforation_candidates_20261101/tfs_multiclass2"
    stem_labels=collections.defaultdict(set)
    for f in base.glob("*/_classes.csv"):
        with f.open() as h:
            for row in csv.DictReader(h):
                classes={k for k,v in row.items() if k!="filename" and v.strip()=="1"}
                stem_labels[source_key(row["filename"])].update(classes)
    return stem_labels

PERFORATION={"perforation-csom","perforation tympanique","perforated_tm|perforation_area","perforation_area"}
OTITIS={"effusion","aom","chornic","chronic otitis media","csom",
        "otitis_media_kronis","otitis_media_supuratif_kronik","otite moyenne aigue",
        "otite seromuqueuse"}
OTHER={"otitexterna","otitiseksterna","foreign","pseduomembran","tympanoskleros",
       "myringosclerosis","miringoskleroz","anormal","myringosclerose",
       "aspect post tympanoplastie","cholesteatome","corps etrangers oreille",
       "otomycose","tumeur glomique"}
TUBE={"tube","earventulation","tympanostomytubes","aerateur transtympanique"}

def classify(row, mode, clinical, tfs_ann):
    raw=norm(row["raw_label"])
    label=row["label"]
    qc=row["dataset"]=="inference"
    if qc:
        clinical5,reason,evidence=clinical_label(row,clinical)
        if mode=="three":
            if label=="Wax":return "Wax",reason,evidence
            # Quebec external otitis / confirmed mild retractions are normal.
            if clinical5=="Normal":return "Normal",reason,evidence
            return ("Normal" if label in ("Normal","Tube") else "NotNormal"),reason,evidence
        return clinical5,reason,evidence
    if label=="Normal" or label=="Tube" or raw in TUBE:return "Normal","tube_only_or_normal",""
    if label=="Wax":return "Wax","explicit_wax",""
    if mode=="three":return "NotNormal","non_normal_non_wax",""
    if row["dataset"]=="tfs_multiclass1":
        annotations=tfs_ann.get(source_key(row["source_path"]),set())
        if {"perforated_tm","perforation_area"} & annotations:
            if "normal_tm" in annotations:
                return None,"conflicting_tfs2_normal_perforation",";".join(sorted(annotations))
            return "Perforation","tfs2_specific_perforation_annotation",";".join(sorted(annotations))
    if raw in PERFORATION or raw.startswith("perforated_tm"):
        return "Perforation","explicit_perforation",""
    if raw in OTITIS:return "Otitis","explicit_otitis",""
    if raw in OTHER:
        # Ambiguous general abnormal cohorts have no defensible subtype.
        if raw=="anormal":return None,"unspecified_abnormal_subtype",""
        return "Other","explicit_other",""
    return None,"unmapped_source_subtype",raw

def main():
    original=pd.read_csv(OLD_SCENARIOS)
    assert len(original)==30
    manifest=pd.read_csv(EXT_MANIFEST,keep_default_na=False)
    ext_source={r["name"]:r["source_path"] for _,r in manifest.iterrows()}
    clinical=clinical_sources()
    tfs_ann=tfs_refinements()
    report={}
    for mode,(task,classes) in TRACKS.items():
        target=OUT_ROOT/task
        if target.exists():
            assert mode == "three" and not (target / "scenarios.csv").exists(), target
        else:
            target.mkdir(parents=True)
        all_scenarios=[]
        exclusions=[]
        audit_rows=[]
        counts=collections.Counter()
        for _,ref in original.sort_values(["repeat","scenario_fraction"]).iterrows():
            inpath=BASE/Path(ref.dataset_path).name.replace("v3_rotating5fold","v4_perforation20261101")
            src=pd.read_csv(inpath/"infos.csv",dtype=str,keep_default_na=False)
            assert len(src)==4969
            newname=inpath.name.replace("v4_perforation20261101_4classes",task)
            newdir=target/newname
            if newdir.exists():
                assert (newdir / "infos.csv").is_file(), newdir
            else:
                newdir.mkdir()
            newrows=[]
            for _,r in src.iterrows():
                row=r.to_dict()
                row["source_path"]=ext_source.get(row["name"],"")
                lab,reason,evidence=classify(row,mode,clinical,tfs_ann)
                if lab is None:
                    excluded={"scenario":newname,"name":row["name"],"dataset":row["dataset"],
                        "previous_label":row["label"],"raw_label":row["raw_label"],
                        "group":row["group"],"reason":reason,"evidence":evidence}
                    exclusions.append(excluded)
                    continue
                assert lab in classes
                if row["label"]!=lab and ref["repeat"]==1 and ref["scenario_label"]=="0p0":
                    audit_rows.append({"name":row["name"],"dataset":row["dataset"],"old_label":row["label"],
                        "new_label":lab,"raw_label":row["raw_label"],"reason":reason,"evidence":evidence})
                row["label"]=lab
                del row["source_path"]
                newrows.append(row)
                image_source=inpath/row["name"]
                assert image_source.exists(),image_source
                if not (newdir/row["name"]).exists():
                    (newdir/row["name"]).symlink_to(image_source.resolve())
            frame=pd.DataFrame(newrows,columns=list(src.columns))
            assert frame["name"].is_unique
            assert set(frame["label"])==set(classes),(task,ref.scenario_label,frame.label.value_counts())
            assert not frame[(frame["dataset"]!="inference") & (frame["group"]!="train")].shape[0]
            assert not frame[(frame["name"].str.startswith("ext_")) & (frame["group"]!="train")].shape[0]
            qc_active=frame[(frame.dataset=="inference")&frame.group.isin(["train","valid","test"])]
            if len(qc_active):
                assert qc_active.groupby("subject_id").group.nunique().max()<=1
            frame.to_csv(newdir/"infos.csv",index=False)
            out=ref.to_dict()
            out["evaluation_protocol"]=task
            out["dataset_path"]=str(newdir)
            for role in ["train","valid","test","unused"]:
                out["inference_"+role]=int(((frame.dataset=="inference") & (frame.group==role)).sum())
            out["historical_train"]=int(((frame.dataset!="inference") & (frame.group=="train")).sum())
            all_scenarios.append(out)
            if ref["repeat"]==1 and ref["scenario_label"]=="0p0":
                counts.update(frame[frame.group=="train"].label.value_counts().to_dict())
        if mode=="five":
            with (target/"excluded_uncertain_labels.csv").open("w",newline="") as h:
                w=csv.DictWriter(h,fieldnames=list(exclusions[0]))
                w.writeheader();w.writerows(exclusions)
        with (target/"relabel_audit.csv").open("w",newline="") as h:
            w=csv.DictWriter(h,fieldnames=list(audit_rows[0]))
            w.writeheader();w.writerows(audit_rows)
        pd.DataFrame(all_scenarios).to_csv(target/"scenarios.csv",index=False)
        qc=collections.Counter(e["reason"] for e in exclusions)
        result={"task":task,"classes":classes,"softmax":True,"source_rows_per_scenario":4969,
            "scenarios":len(all_scenarios),"training_label_counts_first_repeat_zero_support":dict(counts),
            "exclusions_total_across_30_scenarios":len(exclusions),"exclusion_reasons":dict(qc),
            "all_new_images_training_only":True,
            "tube_only_normal":True,"wax_requires_reexamination_not_abnormal_tympanum":True,
            "clinical_ambiguous_no_fabricated_subtypes":True,
            "tfs2_perforation_labels_merged_by_original_stem":mode=="five",
            "note":"Softmax assumes mutually exclusive primary finding; 5-way priority: Wax when unvisualized; perforation overrides concomitant otitis.",
            "models_launched":False}
        (target/"preparation_report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
        report[mode]=result
        print(mode,json.dumps(result,ensure_ascii=False),flush=True)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    main()
