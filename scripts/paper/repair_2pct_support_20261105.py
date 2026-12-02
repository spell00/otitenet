#!/usr/bin/env python3
"""Repair 2% Québec support after clinical label harmonization. Patient-safe, deterministic."""
import argparse, hashlib, json, random, shutil
from pathlib import Path
import pandas as pd

BASE=Path('/home/simon/otitenet/data/otitenet_v2_hpo_cv10_stratified_20261103/binary')
LOG=Path('/home/simon/otitenet/paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105')
SUFFIX='.before_balanced_support_20261105.bak'

def sig(df,group):
    sub=df[(df.dataset=='inference')&(df.group==group)]
    return hashlib.sha256(('|'.join(sorted((str(r.name)+':'+str(r.label)+':'+str(r.subject_id)) for r in sub.itertuples()))).encode()).hexdigest()

def checks(df, count=5):
    q=df[df.dataset=='inference']
    assert len(q)==243 and q.name.is_unique
    assert q.groupby('subject_id').group.nunique().max()==1
    assert (q.group=='train').sum()==count
    s=q[q.group=='train']
    assert s.label.value_counts().to_dict()=={'Normal':4,'NotNormal':1},s.label.value_counts().to_dict()
    for group in ['valid','test']:
        part=q[q.group==group]
        assert len(part) in (24,25)
        assert part.label.nunique()==2

def propose(fold):
    f=BASE/f'support_0p02/fold{fold:02d}/infos.csv'
    df=pd.read_csv(f,dtype=str,keep_default_na=False)
    q=df[df.dataset=='inference']
    support=q[q.group=='train']
    if support.label.nunique()==2:
        return df,None
    assert len(support)==5 and set(support.label)=={'Normal'}
    assert 'patient_153' in set(support.subject_id), (fold,support.subject_id.tolist())
    evicted=support[support.subject_id=='patient_153']
    assert len(evicted)==2 and evicted.label.eq('Normal').all()
    cand=[]
    for patient,sub in q[q.group=='unused'].groupby('subject_id'):
        if len(sub)==2 and (sub.label=='NotNormal').sum()==1 and (sub.label=='Normal').sum()==1:
            cand.append(patient)
    assert cand
    replacement=sorted(cand)[random.Random(20261105+fold).randrange(len(cand))]
    swapped=q[q.subject_id==replacement]
    assert len(swapped)==2 and swapped.group.eq('unused').all()
    old=dict(valid=sig(df,'valid'),test=sig(df,'test'))
    df.loc[(df.dataset=='inference')&(df.subject_id=='patient_153'),'group']='unused'
    df.loc[(df.dataset=='inference')&(df.subject_id==replacement),'group']='train'
    checks(df)
    assert old==dict(valid=sig(df,'valid'),test=sig(df,'test'))
    return df,dict(fold=fold,evicted_patient='patient_153',replacement_patient=replacement,
                   evicted_images=sorted(evicted.name.tolist()),replacement_images=sorted(swapped.name.tolist()),
                   valid_sha256=old['valid'],test_sha256=old['test'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--apply',action='store_true');args=ap.parse_args()
    changes=[]
    for fold in range(1,11):
        df,change=propose(fold)
        if change:changes.append(change)
        elif df[df.dataset.eq('inference')&df.group.eq('train')].label.nunique()<2:raise AssertionError(fold)
    assert [x['fold'] for x in changes]==[2,3,10],changes
    print(json.dumps({'dry_run':not args.apply,'changes':changes},indent=2),flush=True)
    if not args.apply:return
    manifest=BASE/'manifest_0p02.csv'
    original=pd.read_csv(manifest)
    assert len(original)==10 and (original.inference_train==5).all()
    for change in changes:
        fold=change['fold'];f=BASE/f'support_0p02/fold{fold:02d}/infos.csv'
        assert not f.with_name(f.name+SUFFIX).exists()
        shutil.copy2(f,f.with_name(f.name+SUFFIX))
        df,_=propose(fold)
        # Recheck after source backup, before write
        checks(df)
        tmp=f.with_name('infos.csv.balance_tmp')
        df.to_csv(tmp,index=False)
        tmp.replace(f)
    assert not manifest.with_name(manifest.name+SUFFIX).exists()
    shutil.copy2(manifest,manifest.with_name(manifest.name+SUFFIX))
    for i in range(1,11):
        d=pd.read_csv(BASE/f'support_0p02/fold{i:02d}/infos.csv',dtype=str,keep_default_na=False)
        checks(d)
        original.loc[original.cv_run==i,'inference_train_positive']=int(((d.dataset=='inference')&(d.group=='train')&(d.label=='NotNormal')).sum())
    tmp=manifest.with_name('manifest_0p02.csv.balance_tmp')
    original.to_csv(tmp,index=False);tmp.replace(manifest)
    audit={'protocol':'patient_grouped_balanced_2pct_support_20261105','original_validation_test_unchanged':True,'n_folds':10,'support_count_each':5,'support_class_count_each':{'Normal':4,'NotNormal':1},'changes':changes}
    (BASE/'support_0p02_balance_repair_20261105.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('APPLIED_AND_VERIFIED_ALL_TEN_FOLDS',flush=True)
if __name__=='__main__':main()
