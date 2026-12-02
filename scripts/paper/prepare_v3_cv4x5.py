from pathlib import Path
import sys,hashlib,json,copy,importlib.util
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
R=Path('/home/simon/otitenet');sys.path[:0]=[str(R),str(R/'src')]
from otitenet.data.labels import normalize_label
src=R/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p5_seed42'
original=pd.read_csv(src/'infos.csv')
inference=original[original.dataset.eq('inference')].copy()
assert len(inference)==243
spec=importlib.util.spec_from_file_location('launcher',R/'scripts/paper/launch_patient_v2_full.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
jobs_src=json.loads((R/'paper_outputs/four_classes_table1_20261017/queue.json').read_text())
models={'binary':'Rank01_C02_arcface_fgsm_inverse_triplet_P0p1','4classes':'Rank07_C02_support_any_fgsm_inverse_triplet_P0p5'}
for variant,model in models.items():
 task='patient_inductive_v3_cv4x5_'+variant
 dest=R/'data'/task;out=R/'paper_outputs'/task
 if dest.exists() or out.exists():raise RuntimeError('Refusing overwrite '+task)
 dest.mkdir();out.mkdir();(out/'configs').mkdir();(out/'jobs').mkdir()
 source_job=next(j for j in jobs_src if j['name']==model)
 fraction=model.rsplit('_P',1)[-1]
 rows=[];fold_rows=[]
 for rep in range(1,6):
  seed=41+rep
  patients=sorted(inference.subject_id.unique())
  rng=__import__('numpy').random.default_rng(seed)
  shuffled=rng.permutation(patients)
  mapped={p:i for i,p in enumerate(shuffled)}
  group_ids=inference.subject_id.map(mapped)
  skf=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed)
  fold_map={}
  for f,(_,idx) in enumerate(skf.split(inference,inference.label,group_ids),start=1):
   for p in inference.iloc[idx].subject_id.unique():fold_map[p]=f
  for p,f in fold_map.items():fold_rows.append(dict(partition_repeat=rep,subject_id=p,base_fold=f))
  for cv in range(1,5):
   train_folds=[1,2] if cv<=2 else [3,4]
   valid_fold,test_fold=([(3,4),(4,3),(1,2),(2,1)])[cv-1]
   pool=inference[inference.subject_id.map(fold_map).isin(train_folds)]
   if fraction=='0p5':selected=set(pool.subject_id)
   else:
    # deterministic, patient-grouped, class-aware nested selection
    pats=list(pool.subject_id.unique())
    pats.sort(key=lambda p:(not (pool.loc[pool.subject_id.eq(p),'label']=='NotNormal').any(),hashlib.sha256(f'{seed}:{cv//3}:{p}'.encode()).hexdigest()))
    selected=set();n=0;target=round(len(inference)*float(fraction.replace('p','.')))
    for patient in pats:
     size=int(pool.subject_id.eq(patient).sum())
     if abs(n-target)<=abs(n+size-target):break
     selected.add(patient);n+=size
   d=original.copy();idx=d.dataset.eq('inference')
   d.loc[idx,'group']='unused'
   d.loc[idx & d.subject_id.isin(selected),'group']='train'
   d.loc[idx & d.subject_id.map(fold_map).eq(valid_fold),'group']='valid'
   d.loc[idx & d.subject_id.map(fold_map).eq(test_fold),'group']='test'
   if variant=='4classes':d['label']=d.raw_label.map(lambda x:normalize_label(x,scheme='four_class'))
   a=d[idx & d.group.isin(['train','valid','test'])]
   assert a.groupby('subject_id').group.nunique().max()==1
   folder=dest/f'repeat{rep}_cv{cv}_train{fraction}';folder.mkdir()
   d.to_csv(folder/'infos.csv',index=False)
   for name in d.name:(folder/name).symlink_to((src/name).resolve())
   counts=d[idx].group.value_counts()
   rows.append(dict(evaluation_protocol=task,repeat=(rep-1)*4+cv,partition_repeat=rep,cv_run=cv,repeat_seed=seed,scenario_label=fraction,dataset_path=str(folder),inference_train=int(counts.get('train',0)),inference_valid=int(counts.get('valid',0)),inference_test=int(counts.get('test',0)),inference_unused=int(counts.get('unused',0)),valid_fold=valid_fold,test_fold=test_fold))
 manifest=pd.DataFrame(rows)
 assert len(manifest)==20
 for rep,g in manifest.groupby('partition_repeat'):
  for role in ('valid','test'):
   names=[]
   for path in g.dataset_path:
    d=pd.read_csv(Path(path)/'infos.csv')
    names+=d.loc[d.dataset.eq('inference')&d.group.eq(role),'name'].tolist()
   assert len(names)==len(set(names))==len(inference),(task,rep,role)
  assert g.inference_valid.sum()==len(inference)
  assert g.inference_test.sum()==len(inference)
  print(task,'repeat',rep,'audit PASS',flush=True)
 manifest.to_csv(dest/'scenarios.csv',index=False)
 pd.DataFrame(fold_rows).to_csv(dest/'patient_folds.csv',index=False)
 job=copy.deepcopy(source_job);job['tag']=task+'_'+model
 cmd=job['command']
 def setarg(key,v):cmd[cmd.index(key)+1]=str(v)
 config=out/'configs'/Path(cmd[cmd.index('--fixed_hparams')+1]).name
 config.write_bytes(Path(cmd[cmd.index('--fixed_hparams')+1]).read_bytes())
 for key,v in [('--task',task),('--path',manifest.iloc[0].dataset_path),('--repeat_manifest',dest/'scenarios.csv'),('--repeat_label',fraction),('--run_tag',job['tag']),('--fixed_hparams',config),('--n_repeats',20),('--n_calibration',int(manifest.iloc[0].inference_train))]:setarg(key,v)
 (out/'queue.json').write_text(json.dumps([job],indent=2))
 (out/'source_hashes.json').write_text(json.dumps(launcher.digest_sources(),indent=2))
 (out/'status.json').write_text(json.dumps(dict(state='prepared',model=model,cv_runs=20),indent=2))
 print('READY',task,model,flush=True)
