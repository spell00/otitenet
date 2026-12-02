#!/usr/bin/env python3
"""Add 80%-Quebec support without touching any existing folds or experiment."""
from pathlib import Path
import pandas as pd, json
ROOT=Path('/home/simon/otitenet')
D=ROOT/'data/otitenet_v2_hpo_cv10_stratified_20261103'
report=[]
for kind in ('binary',):
    original=pd.read_csv(D/kind/'manifest_0p1.csv')
    new=[]
    for row in original.itertuples():
        src=Path(row.dataset_path)
        target=D/kind/'support_0p8'/src.name
        assert not target.exists(),f'Refusing overwrite {target}'
        old=pd.read_csv(src/'infos.csv',dtype=str,keep_default_na=False)
        qc=old.dataset.eq('inference')
        newframe=old.copy()
        newframe.loc[qc & newframe.group.eq('unused'),'group']='train'
        a=old.loc[qc];b=newframe.loc[qc]
        assert len(a)==len(b)==243
        assert a.loc[a.group.eq('valid'), 'name'].tolist()==b.loc[b.group.eq('valid'), 'name'].tolist()
        assert a.loc[a.group.eq('test'), 'name'].tolist()==b.loc[b.group.eq('test'), 'name'].tolist()
        assert b.groupby('subject_id').group.nunique().max()==1
        assert not (b.group=='unused').any()
        assert b.group.eq('train').sum() in (193,194,195)
        target.mkdir(parents=True)
        for file in src.iterdir():
            if file.name=='infos.csv':continue
            (target/file.name).symlink_to(file.resolve())
        newframe.to_csv(target/'infos.csv',index=False)
        record=row._asdict()
        record.update(scenario_label='0p8',scenario_fraction=0.8,dataset_path=str(target),target_inference_train=round(.8*243),inference_train=int(b.group.eq('train').sum()),inference_unused=0,inference_train_positive=int(((b.group=='train')&(b.label=='NotNormal')).sum()))
        new.append(record)
        report.append({'fold':int(row.cv_run),'support':record['inference_train'],'valid':int(b.group.eq('valid').sum()),'test':int(b.group.eq('test').sum())})
    pd.DataFrame(new).to_csv(D/kind/'manifest_0p8.csv',index=False)
(D/'support80_addendum_audit.json').write_text(json.dumps({'fraction':0.8,'definition':'All patient-grouped available training images among the other eight folds, 193-195/243; exact held-out same folds as 10%/50%','folds':report,'labels':'Legacy labels unchanged for direct protocol comparability; 153-D pending correction audit'},indent=2)+'\n')
print('CREATED_80_PERCENT',report,flush=True)
