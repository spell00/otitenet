#!/usr/bin/env python3
"""Quebec-only benchmark: 5 patient-grouped rotational holdouts, no historical training images."""
from pathlib import Path
import hashlib,sys,csv,json,copy,importlib.util
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
R=Path('/home/simon/otitenet')
sys.path[:0]=[str(R),str(R/'src')]
from otitenet.utils.experiment_contract import validate_infos
TASK='quebec_only_patient5fold_20261022'
OUT=R/'paper_outputs'/TASK
DATA=R/'data'/TASK
ORIG=R/'data/patient_inductive_v2/patient_inductive_v2_r1_cv1_train0p5_seed42'
def prep():
 if OUT.exists() or DATA.exists():raise RuntimeError('Refusing to overwrite existing outputs.')
 base=pd.read_csv(ORIG/'infos.csv')
 inf=base.loc[base.dataset.eq('inference')].copy()
 assert len(inf)==243 and inf.subject_id.nunique()==138 and inf.name.nunique()==243
 assert set(inf.label)=={'Normal','NotNormal'}
 folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=44)
 assign={}
 for fold,(_,ix) in enumerate(folds.split(inf,inf.label,inf.subject_id),1):
  for pat in inf.iloc[ix].subject_id.unique():
   assert pat not in assign; assign[pat]=fold
 assert len(assign)==138
 fids=inf.subject_id.map(assign)
 print('Fold counts',inf.assign(fold=fids).groupby(['fold','label']).size().to_dict())
 for fold in range(1,6):
  q=inf[fids.eq(fold)]
  assert len(q)>40 and (q.label=='NotNormal').sum()>=5
 DATA.mkdir(parents=True)
 rows=[]
 for repeat in range(1,6):
  vf=repeat;tf=repeat%5+1
  d=inf.copy()
  d['group']='train'
  d.loc[fids.eq(vf),'group']='valid'
  d.loc[fids.eq(tf),'group']='test'
  assert len(d)==243 and d.group.value_counts().sum()==243
  assert not d.groupby('subject_id').group.nunique().gt(1).any()
  assert (d.groupby('group').label.nunique()==2).all()
  assert d.dataset.eq('inference').all()
  validate_infos(d)
  folder=DATA/f'{TASK}_r{repeat}_seed{41+repeat}'
  folder.mkdir()
  d.to_csv(folder/'infos.csv',index=False)
  for filename in d.name:
   image=(ORIG/filename).resolve(strict=True)
   (folder/filename).symlink_to(image)
  c=d.group.value_counts()
  rows.append(dict(evaluation_protocol=TASK,repeat=repeat,repeat_seed=41+repeat,cv_run=repeat,scenario_label='all',scenario_fraction=1.0,seed=41+repeat,group_column='subject_id',dataset_path=str(folder),total_inference=243,inference_train=int(c.train),inference_valid=int(c.valid),inference_test=int(c.test),inference_unused=0,historical_train=0))
 pd.DataFrame(rows).to_csv(DATA/'scenarios.csv',index=False)
 pd.DataFrame([{'subject_id':k,'fold':v} for k,v in assign.items()]).to_csv(DATA/'patient_folds.csv',index=False)
 spec=importlib.util.spec_from_file_location('base',R/'scripts/paper/launch_patient_v2_full.py')
 base_mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(base_mod)
 origin=json.loads((R/'paper_outputs/patient-v2-full-20260916/queue.json').read_text())
 chosen=['C04_cnn_ce_vanilla_P0p0','C02_cnn_ce_vanilla_P0p0','C02_arcface_vanilla_P0p0']
 OUT.mkdir(parents=True)
 (OUT/'configs').mkdir();(OUT/'jobs').mkdir()
 result=[]
 for jname in chosen:
  old=next(j for j in origin if j['name']==jname)
  job=copy.deepcopy(old)
  job['name']='QC_'+jname.rsplit('_P',1)[0]+'_Pall'
  job['tag']='QC_ONLY_'+job['name']
  cmd=job['command']
  def setval(flag,value):
   assert flag in cmd,flag
   cmd[cmd.index(flag)+1]=str(value)
  original_cfg=Path(cmd[cmd.index('--fixed_hparams')+1])
  new_cfg=OUT/'configs'/(job['name']+'.json')
  new_cfg.write_bytes(original_cfg.read_bytes())
  for flag,value in [('--task',TASK),('--exp_id',job['name']),('--run_tag',job['tag']),('--path',rows[0]['dataset_path']),('--repeat_manifest',DATA/'scenarios.csv'),('--repeat_label','all'),('--n_calibration',rows[0]['inference_train']),('--fixed_hparams',new_cfg),('--n_epochs','200'),('--early_stop','20'),('--num_workers','2')]:
   setval(flag,value)
  result.append(job)
 (OUT/'queue.json').write_text(json.dumps(result,indent=2))
 (OUT/'source_hashes.json').write_text(json.dumps(base_mod.digest_sources(),indent=2))
 (OUT/'status.json').write_text(json.dumps({'state':'prepared','jobs':len(result),'fits':len(result)*5},indent=2))
 (OUT/'protocol.json').write_text(json.dumps(dict(name=TASK,question='Quebec-only training baseline',dataset='inference',images=243,patients=138,fold_seed=44,n_folds=5,train_folds=3,valid_folds=1,test_folds=1,selection='validation MCC',test='held-out per fold',historical_training_images=0,models=chosen),indent=2))
 print(pd.DataFrame(rows)[['repeat','inference_train','inference_valid','inference_test']].to_string(index=False))
 print('PREPARED',OUT,'models',chosen,'fits',len(result)*5)
if __name__=='__main__':prep()
