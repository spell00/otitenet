#!/usr/bin/env python3
"""Export NotNormal-vs-rest scores and every saved validation/test prediction."""
from pathlib import Path
from collections import defaultdict
import argparse, csv, gzip, hashlib, json, math, statistics, datetime, re, os
import numpy as np
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score, confusion_matrix

ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/notnormal_vs_rest_20261021'
TASKS=['patient-v2-full-20260916','four_classes_table1_20261017','four_classes_full_20261019',
 'binary_wax_normal_full_20261019','binary_wax_normal_full_20261020','binary_wax_normal_exhaustive_20261020',
 'patient_inductive_v3_cv4x5_4classes','patient_inductive_v3_cv4x5_binary',
 'patient_inductive_v3_cv4x5_binary_aucroc','patient_inductive_v3_rotating5fold_binary',
 'holdout_size_equal_20261019','holdout_size_all_valid_20261019','holdout_size_all_test_20261019',
 'holdout_size_hpo20_equal_20261019','holdout_size_hpo20_all_valid_20261019','holdout_size_hpo20_all_test_20261019']
def rows(p):
 if not p.exists():return []
 with p.open(newline='') as h:return list(csv.DictReader(h))
def obj(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def nn(x):return str(x).lower().replace('_','').replace(' ','')=='notnormal'
def write_csv(p, data):
 if not data:return
 keys=list(dict.fromkeys(k for row in data for k in row))
 tmp=p.with_suffix(p.suffix+'.tmp')
 with tmp.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(data)
 tmp.replace(p)
def metrics(y,p):
 tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
 return {'accuracy':float(accuracy_score(y,p)),'mcc':float(matthews_corrcoef(y,p)),
         'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
         'sensitivity':float(tp/(tp+fn)) if tp+fn else None,
         'specificity':float(tn/(tn+fp)) if tn+fp else None}
def process():
 OUT.mkdir(exist_ok=True)
 global_subject={}
 sample_infos=ROOT/'data/four_classes_table1_20261017/patient_inductive_v2_r1_cv1_train0p1_seed42/infos.csv'
 for row in rows(sample_infos):
  if row.get('subject_id'):global_subject[row['name']]=row['subject_id']
 info_cache={}
 allmetrics=[];issues=[];coverage=[];counts={};selected_predictions=[]
 fields=['task','configuration','trial','repeat','seed','run_dir','split','image_name','subject_id',
  'dataset','raw_label','reference_label','predicted_class','prob_Normal','prob_NotNormal','prob_Wax','prob_Tube',
  'nn_probability','true_notnormal','pred_nn_threshold_0p5','pred_nn_argmax',
  'correct_nn_threshold_0p5','correct_nn_argmax']
 for task in TASKS:
  ledgerdir=ROOT/'logs/progresses'/task/'csv'
  ledgerfiles=sorted(ledgerdir.glob('*repeat_progress.csv'))
  taskrows=0;taskruns=0
  tmppath=OUT/(task+'_predictions.csv.gz.tmp')
  with gzip.open(tmppath,'wt',newline='',compresslevel=6) as h:
   writer=csv.DictWriter(h,fieldnames=fields);writer.writeheader()
   for ledger in ledgerfiles:
    events={}
    for row in rows(ledger):
     if row.get('event')=='repeat_completed' and row.get('run_dir'):
      events[(row.get('trial_index'),row.get('repeat_index'))]=row
    config=ledger.name.removesuffix('_'+task+'_repeat_progress.csv').removesuffix('_S42')
    for (trial,repeat),ev in events.items():
     run=ROOT/ev['run_dir'];meta=obj(run/'run_metadata.json');args=meta.get('args',{})
     if not args:args=obj(run/'run_config.json').get('args',obj(run/'run_config.json'))
     dp=args.get('path','')
     infopath=Path(dp)/'infos.csv' if dp else None
     if infopath and infopath.exists():
      key=str(infopath)
      if key not in info_cache:info_cache[key]={r['name']:r for r in rows(infopath)}
      infos=info_cache[key]
     else:infos={}
     predroot=run
     if not (predroot/'valid_predictions.csv').exists():
      candidates=[p.parent for p in run.glob('*/valid_predictions.csv')]
      if len(candidates)==1:predroot=candidates[0]
      else:
       issues.append({'task':task,'configuration':config,'trial':trial,'repeat':repeat,'issue':'prediction path missing or ambiguous','run_dir':str(run)})
       continue
     pending=[];metrics_pending=[];ok=True
     for split in ['valid','test']:
      fp=predroot/(split+'_predictions.csv');data=rows(fp)
      for record in data:
       if 'label' not in record:record['label']=record.get('true_label',record.get('true_cat',''))
       if 'pred' not in record:record['pred']=record.get('pred_label',record.get('prediction',''))
      membership=rows(run/'splits'/(split+'.csv'))
      if not membership:membership=rows(predroot/'splits'/(split+'.csv'))
      if not data or not membership:
       issues.append({'task':task,'configuration':config,'trial':trial,'repeat':repeat,'split':split,'issue':'predictions or split membership absent','run_dir':str(run)});ok=False;break
      names=[r.get('name','') for r in data];expected=[r.get('name','') for r in membership]
      if len(names)!=len(set(names)) or len(names)!=len(expected) or set(names)!=set(expected):
       issues.append({'task':task,'configuration':config,'trial':trial,'repeat':repeat,'split':split,'issue':'prediction and split membership mismatch','n_predictions':len(names),'n_expected':len(expected),'run_dir':str(run)});ok=False;break
      probkey=next((k for k in data[0] if k.startswith('probs_') and nn(k[6:])),None)
      if probkey is None:
       issues.append({'task':task,'configuration':config,'trial':trial,'repeat':repeat,'split':split,'issue':'NotNormal probability missing','run_dir':str(run)});ok=False;break
      y=np.array([nn(r['label']) for r in data],dtype=int)
      pr=np.array([float(r[probkey]) for r in data])
      if not np.isfinite(pr).all() or np.min(pr)<-1e-6 or np.max(pr)>1+1e-6:
       issues.append({'task':task,'configuration':config,'trial':trial,'repeat':repeat,'split':split,'issue':'invalid probabilities'});ok=False;break
      arg=np.array([nn(r.get('pred',r.get('prediction',''))) for r in data],dtype=int)
      pred=(pr>=0.5).astype(int)
      bas={'task':task,'configuration':config,'trial':int(trial),'repeat':int(repeat),'seed':int(ev.get('repeat_seed') or 0),'run_dir':str(run),'split':split,'n_images':len(data),'n_notnormal':int(y.sum())}
      met={**bas,'auc':float(roc_auc_score(y,pr)) if len(set(y))==2 else None,'brier':float(np.mean((pr-y)**2))}
      for rule,predv in [('threshold_0p5',pred),('argmax',arg)]:
       met.update({rule+'_'+k:v for k,v in metrics(y,predv).items()})
      met['multiclass_accuracy']=float(accuracy_score([r['label'] for r in data],[r.get('pred',r.get('prediction','')) for r in data]))
      met['multiclass_mcc']=float(matthews_corrcoef([r['label'] for r in data],[r.get('pred',r.get('prediction','')) for r in data]))
      subjects=set()
      for i,row in enumerate(data):
       info=infos.get(row['name'],{});sid=info.get('subject_id') or global_subject.get(row['name'],'')
       if sid:subjects.add(sid)
       record={k:bas[k] for k in ['task','configuration','trial','repeat','seed','run_dir','split']}
       record.update(image_name=row['name'],subject_id=sid,dataset=info.get('dataset',''),raw_label=info.get('raw_label',''),
        reference_label=row['label'],predicted_class=row.get('pred',row.get('prediction','')),
        nn_probability=pr[i],true_notnormal=int(y[i]),pred_nn_threshold_0p5=int(pred[i]),pred_nn_argmax=int(arg[i]),
        correct_nn_threshold_0p5=int(pred[i]==y[i]),correct_nn_argmax=int(arg[i]==y[i]))
       for label in ['Normal','NotNormal','Wax','Tube']:record['prob_'+label]=row.get('probs_'+label,'')
       pending.append(record)
      met['n_patients']=len(subjects);met['n_missing_subject_id']=sum(not r['subject_id'] for r in pending if r['split']==split)
      metrics_pending.append(met)
     if not ok:continue
     writer.writerows(pending);allmetrics.extend(metrics_pending)
     taskrows+=len(pending);taskruns+=1
     for m in metrics_pending:coverage.append({k:m[k] for k in ['task','configuration','trial','repeat','split','n_images','n_patients','n_missing_subject_id']})
     if task=='four_classes_table1_20261017':selected_predictions.extend(pending)
  tmppath.replace(OUT/(task+'_predictions.csv.gz'))
  counts[task]={'runs':taskruns,'prediction_rows':taskrows}
  print(task,counts[task],flush=True)
 write_csv(OUT/'scores_per_repeat.csv',allmetrics)
 write_csv(OUT/'coverage.csv',coverage);write_csv(OUT/'unavailable_runs.csv',issues)
 groups=defaultdict(list)
 for m in allmetrics:groups[tuple(m[k] for k in ['task','configuration','trial','split'])].append(m)
 summaries=[]
 metricnames=['auc','brier','threshold_0p5_accuracy','threshold_0p5_mcc','argmax_accuracy','argmax_mcc','multiclass_accuracy','multiclass_mcc']
 for key,v in groups.items():
  s=dict(zip(['task','configuration','trial','split'],key));s['n_repeats']=len(set(x['repeat'] for x in v));s['complete_five_repeats']=s['n_repeats']==5
  for metric in metricnames:
   vals=[x[metric] for x in v if x.get(metric) is not None];s[metric+'_mean']=statistics.mean(vals) if vals else None;s[metric+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
  summaries.append(s)
 write_csv(OUT/'scores_summary.csv',summaries)
 write_csv(OUT/'table1_four_output_notnormal_vs_rest.csv',[r for r in summaries if r['task']=='four_classes_table1_20261017'])
 write_csv(OUT/'table1_four_output_predictions.csv',selected_predictions)
 manifest={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task_counts':counts,'n_runs':sum(v['runs'] for v in counts.values()),'prediction_rows':sum(v['prediction_rows'] for v in counts.values()),'unavailable_run_count':len(issues),
  'definition':'NotNormal is positive. Other reference labels are negative. Image-level accuracy/MCC are computed using a fixed p(NotNormal)>=0.5 rule and separately using the saved multiclass argmax collapsed to NotNormal/rest. No threshold was fitted.',
  'patient_handling':'Every image is retained and linked to its patient ID. Images are not aggregated into patient predictions. Repeated predictions retain task/configuration/trial/repeat/split keys.',
  'summary':'Arithmetic mean and sample SD across repeats; partial configurations are explicitly marked. Only complete five-repeat configurations are eligible for a five-repeat comparison. Test scores do not select models.',
  'coverage':'Each retained run requires exact equality of unique image names between saved predictions and valid/test split membership.'}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
 print('FINAL',json.dumps(manifest),flush=True)
if __name__=='__main__':process()
