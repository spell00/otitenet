#!/usr/bin/env python3
"""Prepare clinically curated OtiteNet v2 ten-fold support HPO.

Each of 243 Quebec images and each of 138 patients occurs exactly once in
VALID and exactly once in TEST among the 10 deterministic patient folds.
Any Quebec image assigned to TRAIN is selected only from eight remaining
folds, with a stratified patient-level support budget at each percentage.
All historical samples remain TRAIN, and the 243 original inputs are
preserved. The historical training universe is identical to the prior
curated fixed-model experiments. Data manifests are immutable once created.
"""
from pathlib import Path
from collections import Counter
import hashlib,json,random
import pandas as pd
import numpy as np

ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'data/otitenet_v2_hpo_cv10_20261103'
LEVELS={'0p1':.10,'0p5':.5,'0p0':0.0,'0p02':.02,'0p05':.05,'0p25':.25}
TASKS={'binary':'otitenet_crop_binary_benignwax_tube_20261103',
       'four_classes':'otitenet_crop_4classes_curated_20261103'}
QC=ROOT/'data/perforation_v4_20261101/quebec_targets_binary_benignwax_tube_20261102.csv'
V2=ROOT/'data/quebec_circle_square_v2_20261103/images_512'

def select_patients(qc, fraction, seed):
    train=qc[qc.group=='train']
    if fraction<=0:return set()
    target=round(len(qc)*fraction)
    pos_target=max(1,round(target*29/243))
    patient_groups=[(patient,frame) for patient,frame in train.groupby('subject_id')]
    rng=random.Random(seed)
    rng.shuffle(patient_groups)
    # target size and positives, while patient membership remains indivisible
    chosen=set()
    size=0;positive=0
    while len(chosen)<len(patient_groups):
        candidates=[]
        for i,(patient,frame) in enumerate(patient_groups):
            if patient in chosen:continue
            n=len(frame);p=int((frame.label=='NotNormal').sum())
            next_n=size+n;next_p=positive+p
            score=abs(next_n-target)+2.4*abs(next_p-pos_target)
            # penalize overshooting in early stages
            if next_n>target+2:score+=(next_n-target)*3
            if size==0 and p==0:score+=1.0
            candidates.append((score,rng.random(),patient,n,p))
        if not candidates:break
        _,_,patient,n,p=min(candidates)
        old_score=abs(size-target)+2.4*abs(positive-pos_target)
        new_score=abs(size+n-target)+2.4*abs(positive+p-pos_target)
        if chosen and size>=max(2,target-3) and new_score>=old_score:
            break
        chosen.add(patient);size+=n;positive+=p
        if size>=target+2:break
    if not chosen:raise RuntimeError('No support selected')
    return chosen

def main():
    assert not OUT.exists(),f'Output exists: {OUT}'
    assert len(list(V2.glob('*')))==243
    label_file=pd.read_csv(QC,dtype=str,keep_default_na=False).set_index('image')
    assert len(label_file)==243
    assert label_file.target_binary.value_counts().to_dict()=={'Normal':214,'NotNormal':29}
    OUT.mkdir(parents=True)
    reports=[]
    for kind,orig_task in TASKS.items():
        previous=ROOT/'data'/orig_task/'repeat1_0p1'
        infos=pd.read_csv(previous/'infos.csv',dtype=str,keep_default_na=False)
        historical=infos[infos.dataset!='inference'].copy()
        assert len(historical)==2026
        assert historical.group.eq('train').all()
        assert historical.name.is_unique
        base=ROOT/'data/otitenet_quebec80_10fold_20261103'/kind
        manifest=pd.read_csv(base/'scenarios.csv')
        assert len(manifest)==10
        for level,fraction in LEVELS.items():
            rows=[];q_valid=Counter();q_test=Counter();q_patient_valid=Counter();q_patient_test=Counter()
            for row in manifest.itertuples():
                fold=int(row.fold)
                source=pd.read_csv(Path(row.dataset_path)/'infos.csv',dtype=str,keep_default_na=False)
                assert len(source)==243
                assert set(source.name)==set(label_file.index)
                assert source.label.value_counts().to_dict()=={'Normal':214,'NotNormal':29}
                support=select_patients(source,fraction,seed=45+fold*101+int(fraction*10000))
                selected=source[source.subject_id.isin(support)&source.group.eq('train')]
                if fraction>0 and not (selected.label=='NotNormal').any():
                    raise RuntimeError(f'Missing positive support {kind}/{level}/{fold}')
                if fraction>0 and not (selected.label=='Normal').any():
                    raise RuntimeError(f'Missing normal support {kind}/{level}/{fold}')
                if len(selected)!=sum(source.subject_id.isin(support)&source.group.eq('train')):
                    raise RuntimeError('Patient grouping broken')
                source['group']=source.apply(
                    lambda v: v.group if v.group in ('valid','test') else ('train' if v.subject_id in support else 'unused'),axis=1)
                for patient,subset in source.groupby('subject_id'):
                    assert subset.group.nunique()==1,(patient,kind,level,fold)
                assert source.groupby('group').size().get('valid',0)>=20
                assert source.groupby('group').size().get('test',0)>=20
                folder=OUT/kind/f'support_{level}'/f'fold{fold:02d}'
                folder.mkdir(parents=True)
                full=pd.concat([historical,source],ignore_index=True)
                assert full.name.is_unique
                assert set(full.label)==({'Normal','NotNormal'} if kind=='binary'
                          else {'Normal','NotNormal','Wax','Tube'})
                for r in historical.itertuples():
                    s=(previous/r.name).resolve()
                    assert s.is_file()
                    (folder/r.name).symlink_to(s)
                for r in source.itertuples():
                    s=(V2/r.name).resolve()
                    assert s.is_file()
                    (folder/r.name).symlink_to(s)
                    if r.group=='valid':
                        q_valid[r.name]+=1;q_patient_valid[r.subject_id]+=1
                    if r.group=='test':
                        q_test[r.name]+=1;q_patient_test[r.subject_id]+=1
                full.to_csv(folder/'infos.csv',index=False)
                nr=int((source.group=='train').sum())
                counts=source.groupby('group').size()
                x={
                  'task':kind,'evaluation_protocol':'patient_grouped_10fold_exactly_once',
                  'cv_run':fold,'repeat':fold,'fold':fold,'repeat_seed':45+fold,
                  'scenario_label':level,'scenario_fraction':fraction,
                  'dataset_path':str(folder),'historical_train':len(historical),
                  'total_inference':243,'target_inference_train':round(243*fraction),
                  'inference_train':nr,'inference_valid':int(counts.get('valid',0)),
                  'inference_test':int(counts.get('test',0)),
                  'inference_unused':int(counts.get('unused',0)),
                  'inference_train_positive':int(((source.group=='train')&(source.label=='NotNormal')).sum()),
                  'inference_valid_positive':int(((source.group=='valid')&(source.label=='NotNormal')).sum()),
                  'inference_test_positive':int(((source.group=='test')&(source.label=='NotNormal')).sum())
                }
                rows.append(x)
            assert len(q_valid)==len(q_test)==243
            assert set(q_valid.values())=={1} and set(q_test.values())=={1}
            assert set(q_patient_valid)==set(q_patient_test) and len(q_patient_valid)==138
            # Multi-image patients should have count equal to their image count across valid and test.
            assert q_patient_valid==q_patient_test
            p=OUT/kind/f'manifest_{level}.csv'
            pd.DataFrame(rows).to_csv(p,index=False)
            reports.append({'task':kind,'support':level,'folds':10,'val_images_once':len(q_valid),
                'test_images_once':len(q_test),'unique_patients':138,
                'n_historical_train':len(historical),'support_train_min':min(z['inference_train'] for z in rows),
                'support_train_max':max(z['inference_train'] for z in rows),
                'manifest':str(p)})
            print('READY',kind,level,'10-fold exact valid+test',
                  'support',reports[-1]['support_train_min'],reports[-1]['support_train_max'],flush=True)
    (OUT/'prepare_audit.json').write_text(json.dumps(reports,indent=2)+'\n')
    print('ALL_10FOLD_MANIFESTS_CREATED',len(reports),flush=True)
if __name__=='__main__':main()
