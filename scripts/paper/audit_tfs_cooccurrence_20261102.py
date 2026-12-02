#!/usr/bin/env python3
from pathlib import Path
import csv,re,json,collections
R=Path("/home/simon/otitenet")
S=R/"data/datasets/external/perforation_candidates_20261101"
OUT=R/"data/perforation_v4_20261101"
def key(x):
 return re.sub(r"\.rf\.[^.]+$","",Path(x).stem,flags=re.I).casefold().replace(" ","_")
t1=list(r for r in csv.DictReader((OUT/"external_manifest.csv").open()) if r["dataset"]=="tfs_multiclass1")
t2=list(r for r in csv.DictReader((OUT/"external_manifest.csv").open()) if r["dataset"]=="tfs_multiclass2")
all2=collections.defaultdict(list)
for f in (S/"tfs_multiclass2").glob("*/_classes.csv"):
 with f.open() as ff:
  for r in csv.DictReader(ff):
   present={k for k,v in r.items() if k!="filename" and str(v).strip()=="1"}
   all2[key(r["filename"])].append({"filename":r["filename"],"subset":f.parent.name,
       "classes":present})
map_t1={key(x["source_path"]):x for x in t1}
def evidence1(row):
 hits=all2.get(key(row["source_path"]),[])
 perf=any(bool(h["classes"] & {"perforated_tm","perforation_area"}) for h in hits)
 otitis=any(bool(h["classes"] & {"Otitis_Media_Kronis","Otitis_Media_Supuratif_Kronik"}) for h in hits)
 normal=any("normal_tm" in h["classes"] for h in hits)
 t1ot=row["raw_label"].startswith("Otitis_Media_")
 status=("TFS1 otite, TFS2 perforation : diagnostics par versions différentes, coexistence non confirmée"
         if t1ot and perf else
         "Otite (TFS1), pas de perforation annotée dans TFS2" if t1ot else
         "Normal (TFS1), perforation TFS2 : conflit à revoir" if perf else
         "Normal (TFS1)")
 return {"name":row["name"],"source_path":row["source_path"],"tfs1_label":row["raw_label"],
    "tfs2_perforation_any":int(perf),"tfs2_otitis_any":int(otitis),"tfs2_normal_any":int(normal),
    "tfs2_versions":len(hits),"otitis_tfs1_perforation_tfs2":int(t1ot and perf),
    "both_in_single_tfs2_row":int(any((h["classes"]&{"perforated_tm","perforation_area"}) and
       (h["classes"]&{"Otitis_Media_Kronis","Otitis_Media_Supuratif_Kronik"}) for h in hits)),
    "evidence":status}
a=[evidence1(x) for x in t1]
b=[]
for row in t2:
 hits=all2[key(row["source_path"])]
 t1row=map_t1.get(key(row["source_path"]))
 t1ot=bool(t1row and t1row["raw_label"].startswith("Otitis_Media_"))
 local=next((h for h in hits if h["filename"]==Path(row["source_path"]).name),None)
 assert local
 perf=bool(local["classes"]&{"perforated_tm","perforation_area"})
 otitis=bool(local["classes"]&{"Otitis_Media_Kronis","Otitis_Media_Supuratif_Kronik"})
 b.append({"name":row["name"],"source_path":row["source_path"],"tfs1_original_otitis":int(t1ot),
    "tfs2_perforation":int(perf),"tfs2_otitis":int(otitis),
    "same_image_source_across_versions":int(t1row is not None),
    "both_annotated_same_row":int(perf and otitis),
    "evidence":("TFS1 otite / TFS2 perforation : possible co-occurrence, pas confirmée simultanément"
     if t1ot and perf else
     "TFS2 perforation seulement" if perf else
     "TFS2 otite seulement" if otitis else "Vérification")})
def savecsv(name,data):
 with (OUT/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
savecsv("tfs1_tfs2_crossannotation_audit_20261102.csv",a)
savecsv("tfs2_tfs1_crossannotation_audit_20261102.csv",b)
for x,name in ((a,"tfs1"),(b,"tfs2")):
 with (OUT/(name+"_cooccurrence_sheet.jsonl")).open("w") as f:
  for row in x:f.write(json.dumps(row,ensure_ascii=False)+"\n")
summary={
 "tfs1_in_import":len(t1),"tfs2_in_import":len(t2),
 "tfs1_original_otitis_tfs2_perforation":sum(x["otitis_tfs1_perforation_tfs2"] for x in a),
 "tfs1_with_tfs2_perforation":sum(x["tfs2_perforation_any"] for x in a),
 "tfs1_with_tfs2_otitis":sum(x["tfs2_otitis_any"] for x in a),
 "tfs1_where_tfs2_has_both_annotations_across_separate_files":sum(x["tfs2_perforation_any"] and x["tfs2_otitis_any"] for x in a),
 "tfs1_merged_single_row_both":sum(x["both_in_single_tfs2_row"] for x in a),
 "tfs2_import_both_same_row":sum(x["both_annotated_same_row"] for x in b),
 "important":"No image in either raw TFS dataset has both otitis and perforation flags in the same row. Same source in separate versions with different labels is not proof of clinical coexistence."
}
(OUT/"tfs_crossannotation_summary_20261102.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
print(json.dumps(summary,indent=2))
