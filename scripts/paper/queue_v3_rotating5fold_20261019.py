import sys,copy,json,hashlib,importlib.util
from pathlib import Path
import pandas as pd
R=Path('/home/simon/otitenet');sys.path[:0]=[str(R),str(R/'src')]
spec=importlib.util.spec_from_file_location('base',R/'scripts/paper/launch_patient_v2_full.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from otitenet.utils.experiment_contract import validate_infos
for task in ['patient_inductive_v3_rotating5fold_binary','patient_inductive_v3_rotating5fold_4classes']:
 data=R/'data'/task
 scenarios=pd.read_csv(data/'scenarios.csv')
 assert len(scenarios)==30
 for fraction,g in scenarios.groupby('scenario_label'):
  assert len(g)==5
  for role in ['valid','test']:
   seen=[]
   for _,row in g.iterrows():
    d=pd.read_csv(Path(row.dataset_path)/'infos.csv');i=d[(d.dataset=='inference') & (d.group==role)]
    seen+=i.name.tolist()
    assert not i.groupby('subject_id').group.nunique().gt(1).any()
   assert len(seen)==len(set(seen))==len(pd.read_csv(g.iloc[0].dataset_path+"/infos.csv").query("dataset == 'inference'")),(task,fraction,role,len(seen),len(set(seen)))
 print(task,'AUDIT pass 5fold rotation, each image exactly once valid and test')
 origin=R/'paper_outputs/four_classes_table1_20261017/queue.json'
 alljobs=json.loads(origin.read_text())
 # Select top validation-ranked candidates: Rank07 and Rank01, same architectures/configs compared on both tasks.
 names=['Rank07_C02_support_any_fgsm_inverse_triplet_P0p5','Rank01_C02_arcface_fgsm_inverse_triplet_P0p1']
 selected=[next(j for j in alljobs if j['name']==n) for n in names]
 out=R/'paper_outputs'/task
 if out.exists():raise RuntimeError('Output already exists '+str(out))
 out.mkdir();(out/'configs').mkdir();(out/'jobs').mkdir()
 jobs=[]
 for old in selected:
  job=copy.deepcopy(old)
  job['name']=old['name']
  job['tag']=task+'_'+old['name']
  cmd=job['command']
  def setval(key,value):cmd[cmd.index(key)+1]=str(value)
  fraction=old['name'].split('_P')[-1]
  r=scenarios[(scenarios.scenario_label==fraction)&(scenarios.repeat==1)].iloc[0]
  original_config=Path(cmd[cmd.index('--fixed_hparams')+1])
  config=out/'configs'/original_config.name
  config.write_bytes(original_config.read_bytes())
  for key,val in [('--task',task),('--exp_id',job['name']),('--run_tag',job['tag']),('--path',r.dataset_path),('--repeat_manifest',data/'scenarios.csv'),('--fixed_hparams',config),('--n_calibration',int(r.inference_train))]:
   setval(key,val)
  jobs.append(job)
 (out/'queue.json').write_text(json.dumps(jobs,indent=2))
 (out/'source_hashes.json').write_text(json.dumps(base.digest_sources(),indent=2))
 (out/'status.json').write_text(json.dumps({'state':'prepared','jobs':len(jobs),'fits':len(jobs)*5},indent=2))
 print('PREPARED',out,'top_models',names)
