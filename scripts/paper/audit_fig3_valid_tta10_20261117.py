#!/usr/bin/env python3
"""Re-audit and finalize frozen x10 TTA validation on unique held-out Québec images.
KNN argmax ties at 0.5 resolve to Normal, matching archived prediction rule.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.metrics import matthews_corrcoef,confusion_matrix
R=Path('/home/simon/otitenet/paper_outputs')
roots={'vanilla':R/'otitenet_fig3_validation_tta10_20261117','enhanced':R/'otitenet_fig3_validation_tta10_enhanced_20261117'}
ref={
 ('vanilla','metric','0p0'):(.8664619170820294,.4485982136636754),
 ('vanilla','metric','0p8'):(.7923902845539198,.47524916943521595),
 ('vanilla','cnn','0p0'):(.6633626688672554,.4106409640185179),
 ('vanilla','cnn','0p8'):(.756512721575475,.5543183164268412),
 ('enhanced','metric','0p0'):(.8212957697131994,.42373626365681005),
 ('enhanced','metric','0p8'):(.7923902845539198,.6225160166850047),
 ('enhanced','cnn','0p0'):(.6872053310626473,.46541597753240915),
 ('enhanced','cnn','0p8'):(.7329204792472398,.5508584068346634),
}
rows=[]
for key,(expected_valid,test) in ref.items():
 variant,family,level=key;d=roots[variant]/family/level
 files=sorted(d.glob('fold*/tta10_valid_predictions.csv'))
 if len(files)!=10:
  print('INCOMPLETE',key,len(files),flush=True);continue
 foldrows=[];fold_metrics=[]
 for path in files:
  df=pd.read_csv(path)
  assert df.name.is_unique
  pred=np.where(df.probs_NotNormal.to_numpy(float)>.5,'NotNormal','Normal')
  base=np.where(df.original_prob_NotNormal.to_numpy(float)>.5,'NotNormal','Normal')
  fold=int(df.fold.iloc[0]);source=json.loads((path.parent/'metrics.json').read_text())['checkpoint']
  source=Path(source)
  arch=pd.read_csv(source.parent/('valid_predictions.csv' if family=='metric' else 'valid_predictions.csv'))
  assert set(arch.name)==set(df.name)
  archive=arch.set_index('name').loc[df.name]
  disagreement=int(np.sum(base!=archive['pred' if family=='metric' else 'pred_label'].to_numpy(str)))
  base_mcc=float(matthews_corrcoef(df.label,base))
  tta_mcc=float(matthews_corrcoef(df.label,pred))
  df['pred']=pred
  df.to_csv(path,index=False)
  fm=json.loads((path.parent/'metrics.json').read_text())
  fm.update(original_mcc=base_mcc,tta10_mcc=tta_mcc,baseline_class_disagreements=disagreement,
    original_confusion=confusion_matrix(df.label,base,labels=['Normal','NotNormal']).tolist(),
    tta10_confusion=confusion_matrix(df.label,pred,labels=['Normal','NotNormal']).tolist())
  (path.parent/'metrics.json').write_text(json.dumps(fm,indent=2)+'\n')
  foldrows.append(df);fold_metrics.append(fm)
 full=pd.concat(foldrows,ignore_index=True)
 assert len(full)==243 and full.name.nunique()==243
 baseline=np.where(full.original_prob_NotNormal.to_numpy(float)>.5,'NotNormal','Normal')
 pooled=float(matthews_corrcoef(full.label,full.pred))
 baseline_mcc=float(matthews_corrcoef(full.label,baseline))
 total_disagreement=sum(m['baseline_class_disagreements'] for m in fold_metrics)
 verified=abs(baseline_mcc-expected_valid)<.00001 and total_disagreement==0
 summary=dict(variant=variant,family=family,support=level,original_pooled_valid_mcc=expected_valid,
  reconstructed_canonical_pooled_mcc=baseline_mcc,tta10_pooled_valid_mcc=pooled,
  unaugmented_test_mcc=test,original_abs_gap=abs(expected_valid-test),
  tta10_abs_gap=abs(pooled-test),n_images=243,n_folds=10,n_views=10,
  baseline_class_disagreements=total_disagreement,baseline_reproduced=verified,
  fold_tta10_mcc=[m['tta10_mcc'] for m in fold_metrics],
  fold_original_mcc=[m['original_mcc'] for m in fold_metrics],
  caveat='Test MCC remains unaugmented; TTA validation vs unaugmented test is not a matched evaluation protocol')
 full.to_csv(d/'pooled_tta10_valid_predictions.csv',index=False)
 (d/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 rows.append(summary)
 print('RESULT',key,'valid_original',expected_valid,'valid_tta',round(pooled,4),
  'test',test,'reproduced',verified,'disagreements',total_disagreement,flush=True)
if rows:
 df=pd.DataFrame(rows)
 out=R/'otitenet_fig3_validation_tta10_20261117'/ 'figure3_tta10_audit_summary.csv'
 df.to_csv(out,index=False)
 print('SUMMARY_CSV',out,'count',len(rows),'all_reproduced',bool(df.baseline_reproduced.all()),flush=True)
