from pathlib import Path
import pandas as pd,csv,json,numpy as np
ROOT=Path('/home/simon/otitenet')
for task in ['four_classes_full_20261019','binary_wax_normal_exhaustive_20261020']:
 progress=ROOT/'logs/progresses'/task/'csv'
 rows=[]
 for file in progress.glob('*repeat_progress.csv'):
  events=list(csv.DictReader(file.open()))
  ag=[e for e in events if e['event']=='trial_aggregate' and e['status']=='completed']
  if not ag:continue
  rpts=[e for e in events if e['event']=='repeat_completed' and e['status']=='completed']
  if len(rpts)!=5:continue
  val=[];test=[];vacc=[];tacc=[];good=True
  for r in rpts:
   p=ROOT/r['run_dir']/'run_summary.json'
   if not p.is_file():good=False;break
   d=json.loads(p.read_text());m=d['best_values']
   try:
    val.append(float(m['valid']['mcc']));test.append(float(m['test']['mcc']))
    vacc.append(float(m['valid']['acc']));tacc.append(float(m['test']['acc']))
   except (KeyError,TypeError,ValueError):good=False;break
  if not good:continue
  name=ag[-1]['exp_id'].split('_'+task)[0]
  # exp_id often C01_family_..._<task>, keep job names from run_tag
  name=ag[-1]['run_tag'].split('_',1)[1].rsplit('_S42',1)[0]
  rows.append(dict(config=name,n=len(val),valid_mcc=np.mean(val),valid_sd=np.std(val,ddof=1),
                   test_mcc=np.mean(test),test_sd=np.std(test,ddof=1),
                   valid_acc=np.mean(vacc),test_acc=np.mean(tacc),fraction=name.split('_P')[-1]))
 df=pd.DataFrame(rows).sort_values('valid_mcc',ascending=False)
 out=ROOT/'paper_outputs'/task/'live_validation_ranked_20261022.csv'
 df.to_csv(out,index=False)
 print('\nTASK',task,'N',len(df),'outfile',out)
 print('TOP BY VALID MCC')
 print(df.head(12).round(4).to_string(index=False))
 print('TOP BY TEST MCC (EXPLORATORY, NOT FOR SELECTION)')
 print(df.sort_values('test_mcc',ascending=False).head(5).round(4).to_string(index=False))
