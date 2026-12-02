#!/usr/bin/env python3
"""Compatibility adapter for active in-memory HPO runners.
Makes saved CNN predictions compatible with pooled cross-validation scorer.
No labels, predictions, folds or scores are changed; adds aliases only.
Can exit when all three runner PIDs have exited; safe to restart.
"""
from pathlib import Path
import csv,os,time,tempfile,json,traceback
R=Path('/home/simon/otitenet')
output=R/'paper_outputs/otitenet_cnn_prediction_compatibility_20261104'
output.mkdir(parents=True,exist_ok=True)
root=R/'logs/otitenet_v2_hpo_cv10_binary_corrected153_20261103/cnn_mlp_compare'
prefixes=('C80HPO_T','CZ10_T','CZS_T')
runner_pids=[2715178,2759637,2759639]
checks=0
log=output/'actions.jsonl'
def living(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().split()[2]
  return s not in ('Z','X')
 except FileNotFoundError:return False
for cycle in range(240000):
 n=0
 for f in root.glob('*/**/*_predictions.csv'):
  if not f.name in ('valid_predictions.csv','test_predictions.csv'):continue
  if not any(f.parts[len(root.parts)].startswith(pref) for pref in prefixes):continue
  try:
   st=f.stat()
   if time.time()-st.st_mtime < 0.03:continue
   with f.open(newline='') as src:
    reader=csv.DictReader(src)
    columns=reader.fieldnames or []
    if 'label' in columns and 'pred' in columns:continue
    if not {'name','true_label','pred_label'}.issubset(columns):continue
    rows=list(reader)
   expected=121 if f.name=='valid_predictions.csv' else 122
   if not f.parts[len(root.parts)].startswith('CZS_T'):expected=25
   if len(rows)!=expected or any(not row.get('name') or not row.get('true_label') or not row.get('pred_label') for row in rows):continue
   for row in rows:
    row['label']=row['true_label'];row['pred']=row['pred_label']
   fd,tmp=tempfile.mkstemp(prefix='.compat_',suffix='.csv',dir=f.parent)
   try:
    with os.fdopen(fd,'w',newline='') as dst:
     writer=csv.DictWriter(dst,fieldnames=columns+['label','pred'])
     writer.writeheader();writer.writerows(rows)
    os.chmod(tmp,st.st_mode & 0o777)
    os.replace(tmp,f)
   finally:
    if os.path.exists(tmp):os.unlink(tmp)
   n+=1
   with log.open('a') as dst:
    dst.write(json.dumps({'time':time.time(),'path':str(f),'n':len(rows),'action':'append_identical_label_pred_aliases'})+'\n')
  except Exception as ex:
   with log.open('a') as dst:dst.write(json.dumps({'time':time.time(),'error':str(ex),'path':str(f)})+'\n')
 if n:print('ALIASES_ADDED',n,'cycle',cycle,flush=True)
 if cycle>10 and not any(living(pid) for pid in runner_pids):print('RUNNERS_EXITED',flush=True);break
 time.sleep(0.08)
