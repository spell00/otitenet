import pandas as pd
from pathlib import Path
for name in ('patient_inductive_v3_cv4x5_binary','patient_inductive_v3_cv4x5_4classes'):
 d=pd.read_csv(Path('/home/simon/otitenet/data')/name/'scenarios.csv')
 signatures=set()
 for rep,g in d.groupby('partition_repeat'):
  frames=[pd.read_csv(Path(p)/"infos.csv").query("dataset == 'inference'") for p in g.sort_values('cv_run').dataset_path]
  get=lambda i,group:set(frames[i].loc[frames[i].group.eq(group),'name'])
  assert get(0,'train')==get(1,'train')
  assert get(2,'train')==get(3,'train')
  for i,j in [(0,1),(2,3)]:
   assert get(i,'valid')==get(j,'test')
   assert get(i,'test')==get(j,'valid')
  sig=tuple(sorted(get(0,'valid')))
  assert sig not in signatures
  signatures.add(sig)
 print(name,'AUDIT PASS: 5 different scenarios, train pairs identical, validation/test swapped')
