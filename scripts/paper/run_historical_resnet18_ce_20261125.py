from pathlib import Path
import ast,json,os,sys,subprocess,time
import numpy as np,pandas as pd
from sklearn.metrics import matthews_corrcoef,roc_auc_score
R=Path('/home/simon/otitenet')
sys.path.insert(0,str(R/'scripts/paper'))
import run_cnn_enhanced_cv10_corrected153_20261104_fixed as cb
DATA=R/'data/otitenet_historical_only_quebec243_controls_20261111'
OUT=R/'paper_outputs/otitenet_historical_resnet18_ce_20261125'
source=R/'paper_outputs/otitenet_cv10_matched_vanilla_0_80_20261116/cnn/0p8/training.log'
orig=ast.literal_eval(source.open().readline().split('COMMAND=',1)[1])
for s in ['valid_usa','valid_turkey','valid_chile']:
 d=OUT/s; d.mkdir(exist_ok=True)
 if (d/'metrics.json').exists():continue
 tag='HISTCNN_'+s+'_20261125_S45'
 cmd=list(orig)
 for k,v in dict(exp_id='HISTCNN_'+s+'_20261125',run_tag=tag,path=str(DATA/s),repeat_manifest=str(DATA/'manifest.csv'),repeat_label=s,n_repeats=1,n_trials=1,n_calibration=0).items():cb.fs(cmd,k,v)
 (d/'protocol.json').write_text(json.dumps(dict(command=cmd,selection='historical validation only',test='all 243 held-out Quebec images',manifest=str(DATA/'manifest.csv')),indent=2))
 # Reuse an already completed run, preventing unnecessary retraining.
 led_existing=list((R/'logs/progresses'/cb.NEW_TASK['binary']/'csv').glob('*'+tag+'*repeat_progress.csv'))
 completed=False
 if len(led_existing)==1:
  ledger=pd.read_csv(led_existing[0]);completed=(ledger.event=='repeat_completed').sum()==1
 if not completed:
  print('START',s,flush=True)
  with (d/'training.log').open('a') as log:
   log.write('COMMAND='+repr(cmd)+'\n');log.flush()
   r=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONPATH':str(R/'src')+':'+str(R)})
  if r.returncode:raise RuntimeError((s,r.returncode))
 else: print('REUSE_COMPLETED',s,flush=True)
 led=list((R/'logs/progresses'/cb.NEW_TASK['binary']/'csv').glob('*'+tag+'*repeat_progress.csv'))
 assert len(led)==1,led
 f=pd.read_csv(led[0]); reps=f[f.event=='repeat_completed'];assert len(reps)==1,reps
 row=next(reps.itertuples());metrics={}
 for split in ['valid','test']:
  p=cb.prediction_file(row.run_dir,split); x=pd.read_csv(p).rename(columns={'true_label':'label','pred_label':'pred'})
  expected=pd.read_csv(DATA/s/'infos.csv');expected=expected[expected.group==split]
  assert x.name.is_unique and dict(zip(x.name,x.label))==dict(zip(expected.name,expected.label))
  y=x.label.eq('NotNormal');p=x.probs_NotNormal
  metrics[split]=dict(n=len(x),auc=float(roc_auc_score(y,p)),mcc=float(matthews_corrcoef(y,x.pred.eq('NotNormal'))))
  x.to_csv(d/f'{split}_predictions.csv',index=False)
 (d/'metrics.json').write_text(json.dumps(metrics,indent=2));print('DONE',s,metrics,flush=True)
fs=[pd.read_csv(OUT/s/'test_predictions.csv').set_index('name').sort_index() for s in ['valid_usa','valid_turkey','valid_chile']]
assert all(fs[0].index.equals(x.index) and fs[0].label.equals(x.label) for x in fs)
p=np.mean([x.probs_NotNormal.values for x in fs],axis=0);y=fs[0].label.eq('NotNormal')
assert len(y)==243 and y.sum()==28
summary=dict(auc=float(roc_auc_score(y,p)),mcc=float(matthews_corrcoef(y,p>=.5)),n=len(y))
(OUT/'ensemble_three_lodo_metrics.json').write_text(json.dumps(summary,indent=2))
fs[0][['label']].assign(probs_NotNormal=p,pred=np.where(p>=.5,'NotNormal','Normal')).to_csv(OUT/'ensemble_three_lodo_test_predictions.csv')
print('COMPLETE',summary,flush=True)
