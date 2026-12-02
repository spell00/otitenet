#!/usr/bin/env python3
from pathlib import Path
import pandas as pd,numpy as np,json,math
R=Path('/home/simon/otitenet/paper_outputs/selective_top10_calibration_20261022')
d=pd.read_csv(R/'full_calibration_summary.csv')
d=d[d.policy=='all'].copy()
tasks={
 '4class_new':'four_classes_full_20261019',
 '4class_table1':'four_classes_table1_20261017',
 'binary_wax_new':'binary_wax_normal_exhaustive_20261020',
 'binary_wax_table1':'binary_wax_normal_full_20261019'}
rows=[]
for short,t in tasks.items():
 valid=d[(d.task==t)&(d.split=='valid')&(d.repeats==5)].sort_values('brier_mean')
 test=d[(d.task==t)&(d.split=='test')].set_index('configuration')
 n=len(valid);top=max(1,math.ceil(.10*n))
 kept=valid.head(top)
 # Brier-lowest separately, validation MCC highest among best Brier decile
 for policy,s in [('best_Brier',kept.head(1)),('best_MCC_within_Brier_top10pct',kept.sort_values(['mcc_mean','brier_mean'],ascending=[False,True]).head(1)),('best_MCC_any',valid.sort_values('mcc_mean',ascending=False).head(1))]:
  for _,v in s.iterrows():
   z=test.loc[v.configuration]
   rows.append(dict(group=short,candidates=n,top_n=top,criterion=policy,config=v.configuration,
      valid_brier=v.brier_mean,valid_ece=v.ece_mean,valid_mcc=v.mcc_mean,valid_mcc_sd=v.mcc_sd,valid_acc=v.accuracy_mean,
      test_brier=z.brier_mean,test_ece=z.ece_mean,test_mcc=z.mcc_mean,test_mcc_sd=z.mcc_sd,test_acc=z.accuracy_mean))
 a=valid.head(min(top,7))
 print('\nGROUP',short,'N',n,'Brier top 10%= ',top)
 print('LOWEST VALID BRIER',a[['configuration','brier_mean','mcc_mean','accuracy_mean','ece_mean']].round(4).to_string(index=False))
 x=kept.sort_values(['mcc_mean','brier_mean'],ascending=[False,True]).head(6)
 print('BEST VALID MCC AMONG LOWEST BRIER',x[['configuration','brier_mean','mcc_mean','accuracy_mean','ece_mean']].round(4).to_string(index=False))
res=pd.DataFrame(rows);res.to_csv(R/'VALIDATION_BRIER_TOP10pct_then_MCC_selection.csv',index=False)
print('\nALL_SELECTED\n',res.round(4).to_string(index=False))
