import glob,csv,json,os
from pathlib import Path
R=Path('/home/simon/otitenet/paper_outputs')
folders={
'CNN 0%':R/'otitenet_cnn_zero_cv10_corrected153_20261104/binary/0p0',
'CNN 80%':R/'otitenet_cnn_cv10_corrected153_20261104/binary/0p8',
'Metric 0%':R/'otitenet_siamese_support_cv10_optuna10_20261105/binary/0p0',
'Metric 2%':R/'otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02',
'Metric 10%':R/'otitenet_siamese_support_cv10_optuna10_20261105/binary/0p1',
'Metric 25%':R/'otitenet_siamese_support_cv10_optuna10_20261105/binary/0p25',
'Metric 50%':R/'otitenet_siamese_support_cv10_optuna10_20261105/binary/0p5',
}
def mcc(rows):
 tn=fp=fn=tp=0
 for r in rows:
  y=r['label']=='NotNormal';p=r['pred']=='NotNormal'
  if y and p:tp+=1
  elif y:fn+=1
  elif p:fp+=1
  else:tn+=1
 den=((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
 return (tp*tn-fp*fn)/den if den>0 else 0
out={}
for name,p in folders.items():
 result=[]
 for file in p.glob('trial*_pooled_valid_predictions.csv'):
  trial=int(file.name.split('_')[0][5:])
  if trial>10:continue
  rows=list(csv.DictReader(open(file)))
  if len(rows)!=243:continue
  folds=sorted(set(int(x['fold']) for x in rows))
  if len(folds)!=10:continue
  vals=[mcc([r for r in rows if int(r['fold'])==k]) for k in folds]
  testfile=p/f'trial{trial:02d}_pooled_test_predictions.csv'
  testscore=mcc(list(csv.DictReader(open(testfile)))) if testfile.exists() else None
  result.append(dict(trial=trial,min_valid_mcc=min(vals),mean_valid_mcc=sum(vals)/len(vals),pooled_valid_mcc=mcc(rows),pooled_test_mcc=testscore,fold_valid_mcc=vals))
 out[name]=sorted(result,key=lambda x:(x['min_valid_mcc'],x['mean_valid_mcc']),reverse=True)
 for model in out[name][:2]:print(name,model['trial'],round(model['min_valid_mcc'],4),round(model['pooled_valid_mcc'],4),round(model['pooled_test_mcc'] or 0,4),flush=True)
Path('/home/simon/otitenet/paper_outputs/otitenet_min_fold_selection_20261109.json').write_text(json.dumps(out,indent=2))
