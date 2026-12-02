#!/usr/bin/env python3
import openpyxl,pandas as pd,re,collections,os,json,zlib,base64
from pathlib import Path
from sklearn.metrics import matthews_corrcoef,confusion_matrix,accuracy_score

R=Path("/home/simon/otitenet")
STAGE=R/"data/perforation_v4_20261101"
qc=pd.read_csv(STAGE/"quebec_labels_corrected_for_cv4x5_20261102.csv",keep_default_na=False,dtype=str).fillna("")
assert len(qc)==243 and qc["name"].is_unique
w1=openpyxl.load_workbook(R/"data/datasets/inference/LOG_Entrainement_IA.xlsx",read_only=True,data_only=True)
w2=openpyxl.load_workbook(R/"data/datasets/inference/Log.IMAGES.TYMPANS.rapport_de_stage (2).xlsx",read_only=True,data_only=True)
master={}
stage={}
def key(s):
 m=re.match(r"0*(\d+)-([DG])",str(s or "").strip(),re.I)
 return (int(m.group(1)),m.group(2).upper()) if m else None
for row in list(w1["MASTER"].values)[7:]:
 for side,p,dx,note,q in [("G",2,4,5,9),("D",3,6,7,10)]:
  k=key(row[p])
  if k:
   master[k]={"Master_ID_patient":str(row[1] or ""), "Master_ID_image":str(row[p] or ""),
             "Master_Diagnostic":str(row[dx] or ""), "Master_Commentaire_oreille":str(row[note] or ""),
             "Master_Commentaire_general":str(row[8] or ""), "Master_Qualite":str(row[q] or ""),
             "Master_Rediscussion_ORL":str(row[13] or "")}
for row in list(w2["Feuil1"].values)[2:]:
 for side,p,dx,note in [("D",2,3,4),("G",5,6,7)]:
  k=key(row[p])
  if k:
   stage[k]={"Stage_ID_image":str(row[p] or ""), "Stage_Inclusion":str(row[1] or ""),
           "Stage_Diagnostic":str(row[dx] or ""), "Stage_Commentaire":str(row[note] or "")}

names=qc["name"].tolist()
master_fields=["Master_ID_patient","Master_ID_image","Master_Diagnostic","Master_Commentaire_oreille","Master_Commentaire_general","Master_Qualite","Master_Rediscussion_ORL"]
stage_fields=["Stage_ID_image","Stage_Inclusion","Stage_Diagnostic","Stage_Commentaire"]
image_rows=[]
for _,r in qc.iterrows():
 n=r["name"];k=key(n)
 a=master.get(k,{})
 b=stage.get(k,{})
 orig_raw=str(r["binary_source_label"])
 record={"Image":n,"Patient_code":str(r["binary_source_label"]), "Sujet": ("patient_"+str(k[0]) if k else ""),"Oreille":k[1] if k else "",
         "Date_dans_nom":n.split("-",2)[2].rsplit(".",1)[0] if "-" in n else "",
         "Label_source":orig_raw,
         "Binaire_avant":r["binary_old_label"],"Binaire_corrige":r["binary_new_label"],
         "3_classes_avant":r["three_old_label"],"3_classes_corrige":r["three_new_label"],
         "5_classes_avant":r["five_old_label"],"5_classes_corrige":r["five_new_label"],
         "Changement_binaire":"Oui" if r["binary_old_label"]!=r["binary_new_label"] else "Non",
         "Changement_3cl":"Oui" if r["three_old_label"]!=r["three_new_label"] else "Non",
         "Changement_5cl":"Oui" if r["five_old_label"]!=r["five_new_label"] else "Non",
         "5cl_annotation_ambigue":"Oui" if not r["five_new_label"] else "Non",
         "Source_MASTER":"Oui" if a else "Non","Source_Stage":"Oui" if b else "Non"}
 record["Patient_code"]=a.get("Master_ID_patient","") or (str(k[0]).zfill(5) if k else "")
 for f in master_fields+stage_fields:
  record[f]=a.get(f,"") if f.startswith("Master") else b.get(f,"")
 record["Discordance_diagnostic"]="Oui" if a.get("Master_Diagnostic") and b.get("Stage_Diagnostic") and a["Master_Diagnostic"].strip().lower()!=b["Stage_Diagnostic"].strip().lower() else "Non"
 image_rows.append(record)

# 25pct splits (the correct patient-grouped CV4x5 layout)
manifest=pd.read_csv(R/"data/patient_inductive_v3_cv4x5_4classes/scenarios.csv")
roles={}
cv_stats=[]
for _,r in manifest.iterrows():
 d=pd.read_csv(Path(r.dataset_path)/"infos.csv",keep_default_na=False)
 d=d[d.dataset=="inference"][["name","group","subject_id"]]
 assert d.name.is_unique and len(d)==243
 cv=int(r["repeat"])
 roles[cv]=dict(zip(d.name,d.group))
 role_counts=d.group.value_counts().to_dict()
 cv_stats.append({"CV":cv,"Partition":int(r["partition_repeat"]),"Rotation":int(r["cv_run"]),"Seed":int(r["repeat_seed"]),
       "N_train":int(role_counts.get("train",0)),"N_valid":int(role_counts.get("valid",0)),"N_test":int(role_counts.get("test",0)),
       "N_unused":int(role_counts.get("unused",0)),
       "Valid_fold":int(r["valid_fold"]),"Test_fold":int(r["test_fold"])})
assert len(roles)==20

# Previous stopped CNN 20pct/20pct; exact saved best-epoch predictions
pred_rows=[]
old_metrics=[]
base=R/"logs/otitenet_perforation_binary_fixedbest_20261102/cnn_mlp_compare"
label_map={r["Image"]:r for r in image_rows}
for run in range(1,6):
 fs=list(base.glob(f"*R{run}_CV1_P0p0_S42/*/cnn_transfer/valid_predictions.csv"))
 ts=list(base.glob(f"*R{run}_CV1_P0p0_S42/*/cnn_transfer/test_predictions.csv"))
 if not fs or not ts:continue
 for role,p in [("valid",fs[0]),("test",ts[0])]:
  raw=pd.read_csv(p,keep_default_na=False)
  assert raw.name.is_unique
  rows=[]
  for _,r in raw.iterrows():
   orig=r["true_label"]
   cor=label_map[r["name"]]["Binaire_corrige"]
   guess=r["pred_label"]
   rows.append({"R":run,"Ensemble":role,"Image":r["name"],"Patient":label_map[r["name"]]["Patient_code"],
       "Vrai_avant":orig,"Vrai_corrige":cor,"Predit":guess,
       "Prob_NotNormal":float(r["probs_NotNormal"]),"Prob_Normal":float(r["probs_Normal"]),
       "Erreur_avant":"Correct" if orig==guess else ("FN" if orig=="NotNormal" else "FP"),
       "Erreur_corrige":"Correct" if cor==guess else ("FN" if cor=="NotNormal" else "FP")})
  pred_rows.extend(rows)
  y=[x["Vrai_avant"] for x in rows]
  yc=[x["Vrai_corrige"] for x in rows]
  yp=[x["Predit"] for x in rows]
  cm=confusion_matrix(y,yp,labels=["Normal","NotNormal"])
  cmc=confusion_matrix(yc,yp,labels=["Normal","NotNormal"])
  tn,fp,fn,tp=map(int,cm.ravel())
  tnc,fpc,fnc,tpc=map(int,cmc.ravel())
  old_metrics.append({"R":run,"Ensemble":role,"Images":len(rows),"NotNormal_avant":sum(x=="NotNormal" for x in y),
          "NotNormal_corrige":sum(x=="NotNormal" for x in yc),
          "MCC_avant":round(float(matthews_corrcoef(y,yp)),6),
          "MCC_corrige_meme_predictions":round(float(matthews_corrcoef(yc,yp)),6),
          "Delta_MCC":round(float(matthews_corrcoef(yc,yp)-matthews_corrcoef(y,yp)),6),
          "Accuracy_avant":round(float(accuracy_score(y,yp)),6),
          "Accuracy_corrige":round(float(accuracy_score(yc,yp)),6),
          "TN_avant":tn,"FP_avant":fp,"FN_avant":fn,"TP_avant":tp,
          "TN_corrige":tnc,"FP_corrige":fpc,"FN_corrige":fnc,"TP_corrige":tpc,
          "Statut":"Provisoire" if not list(p.parent.parent.glob("comparison_summary.csv")) else "Termine",
          "Protocole":"ANCIEN 20/20, ne pas comparer directement au futur 25/25"})
payload={"images":image_rows,"splits":[{"Image":n,"Sujet":str(next(r for r in image_rows if r["Image"]==n)["Sujet"]),
                              **{f"CV{c:02d}":roles[c][n] for c in range(1,21)}} for n in names],
         "cv_stats":cv_stats,"predictions":pred_rows,"metrics":old_metrics,
         "meta":{"total_images":len(image_rows),"unique_subjects":len(set(x["Sujet"] for x in image_rows)),
                 "old_20_20_stopped":True,"new_25_25_corrected_label_table":str(STAGE/"quebec_labels_corrected_for_cv4x5_20261102.csv"),
                 "source_master":"data/datasets/inference/LOG_Entrainement_IA.xlsx",
                 "source_stage":"data/datasets/inference/Log.IMAGES.TYMPANS.rapport_de_stage (2).xlsx",
                 "data_scope":"inference Quebec images only; coded IDs; no personal names",
                 "predictions_note":"MCC recalculated on unchanged saved predictions; not retraining or 25/25 results"}}
out=R/"data/perforation_v4_20261101/qc_excel_payload_20261102.json"
out.write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":"),default=str))
comp=base64.b64encode(zlib.compress(out.read_bytes(),9)).decode()
txt=R/"data/perforation_v4_20261101/qc_excel_payload_20261102.b64"
txt.write_text(comp)
print("PAYLOAD",out.stat().st_size,"COMPRESSED_B64",len(comp),"COUNTS", {k:len(payload[k]) for k in ["images","splits","cv_stats","predictions","metrics"]})
print("WROTE",txt)
