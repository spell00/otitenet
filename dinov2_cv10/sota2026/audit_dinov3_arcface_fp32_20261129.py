import sys
from pathlib import Path
# Execute only the immutable setup and inference definitions, never the training loop.
source=Path(__file__).with_name('train_dinov3_arcface_factorial_fp32_20261128.py')
sys.argv=[str(source),'--arch','dinov3_vitb16','--protocol','local0','--blocks','2','--output-tag','audit_setup_20261129']
exec(compile(source.read_text().split("if a.protocol=='historical_source':")[0],str(source),'exec'))
from sklearn.metrics import matthews_corrcoef
import hashlib
results=[]
for folder in sorted((root/'sota2026/results').glob('*fp32arc_20261128')):
 if not folder.is_dir():continue
 pr='local80' if 'local80' in folder.name else 'local0'
 for i in range(1,11):
  csv=folder/f'{pr}_fold{i:02}.csv';pt=csv.with_suffix('.pt');df=pd.read_csv(csv)
  assert df.name.is_unique and df.score.between(0,1).all()
  c=torch.load(pt,map_location='cpu',weights_only=True)
  base,head=make_model()
  assert set(c['base'])=={n for n,p in base.named_parameters() if p.requires_grad}
  base.load_state_dict(c['base'],strict=False);head.load_state_dict(c['head'],strict=True)
  rows=torch.tensor(lookup.get_indexer(df.name),device=a.device)
  assert (rows>=0).all()
  rec={'config':folder.name,'fold':i,'checkpoint_epoch':c['epoch']}
  assert set(df.epoch)=={c['epoch']}
  for g in ['valid','test']:
   mask=df.group.eq(g).to_numpy();score=pred(base,head,rows[mask])
   old=df.loc[mask,'score'].to_numpy();truth=df.loc[mask,'label'].eq('NotNormal').to_numpy()
   rec[g]={'n':len(old),'max_prob_error':float(np.max(abs(score-old))),'class_mismatches':int(np.sum((score>=.5)!=(old>=.5))),'replayed_mcc':float(matthews_corrcoef(truth,score>=.5))}
  results.append(rec)
  print(json.dumps(rec),flush=True)
  (root.parent/'paper_outputs/audit_20261128/dinov3_fp32_replay_20261129.json').write_text(json.dumps(results,indent=2))
  del base,head,c
  torch.cuda.empty_cache()
print('COMPLETE',len(results),flush=True)
