#!/usr/bin/env python3
"""Patient-stratified, 10-fold OtiteNet dataset with exact image-level balance.

Uses MILP to assign each of 138 patients to exactly one of ten folds with:
* exactly 9 x 3 and 1 x 2 NotNormal images;
* exactly 3 x 25 and 7 x 24 total images;
* no patient split;
* every sample appears once in valid and once in test;
* identical splits for binary and four-class targets.
"""
from pathlib import Path
from collections import Counter
import json,random
import numpy as np,pandas as pd
from scipy.sparse import lil_matrix
from scipy.optimize import milp,Bounds,LinearConstraint

ROOT=Path('/home/simon/otitenet')
SRC=ROOT/'data/otitenet_v2_hpo_cv10_20261103'
OUT=ROOT/'data/otitenet_v2_hpo_cv10_stratified_20261103'
V2=ROOT/'data/quebec_circle_square_v2_20261103/images_512'
LEVELS={'0p1':.10,'0p5':.5,'0p0':0.0,'0p02':.02,'0p05':.05,'0p25':.25}

def assign_patient_folds(sample):
    from scipy.optimize import milp,Bounds,LinearConstraint
    subjects=sample.groupby('subject_id').agg(n=('name','count'),pos=('label',lambda x:(x=='NotNormal').sum())).sort_index()
    n=len(subjects)
    assert n==138 and int(subjects.n.sum())==243 and int(subjects.pos.sum())==29
    names=list(subjects.index)
    counts=subjects.n.to_numpy();positives=subjects.pos.to_numpy()
    target_size=np.array([25]*3+[24]*7)
    target_pos=np.array([3]*9+[2])
    assert target_size.sum()==243 and target_pos.sum()==29
    # Patient every fold exactly one, fold total size and fold positives.
    A=lil_matrix((n+20,n*10),dtype=np.float64)
    for i in range(n):
        for f in range(10):
            A[i,i*10+f]=1
            A[n+f,i*10+f]=counts[i]
            A[n+10+f,i*10+f]=positives[i]
    b=np.concatenate([np.ones(n),target_size,target_pos])
    rng=np.random.default_rng(4503)
    cost=rng.random(n*10)*1e-4
    result=milp(c=cost,integrality=np.ones(n*10,dtype=np.uint8),
                bounds=Bounds(0,1),constraints=LinearConstraint(A.tocsr(),b,b),
                options={'time_limit':90.0,'mip_rel_gap':0.01})
    if result.x is None or result.status not in (0,1):
        raise RuntimeError('Failed exact stratification MILP: '+str(result.message))
    binary=np.rint(result.x).astype(int).reshape(n,10)
    assert np.all(binary.sum(axis=1)==1)
    fold=binary.argmax(axis=1)
    assert all(sum(counts[fold==f])==target_size[f] for f in range(10))
    assert all(sum(positives[fold==f])==target_pos[f] for f in range(10))
    return dict(zip(names,fold)),subjects

def select_support(q,rate,seed):
    # Select from 8 train-eligible folds only. Patient-grouped, balanced support.
    if rate<=0:return set()
    eligible=q[q.group=='train']
    n_target=round(243*rate)
    p_target=max(1,round(n_target*29/243))
    rng=random.Random(seed)
    groups=[(str(patient), len(group), int((group.label=='NotNormal').sum()))
              for patient,group in eligible.groupby('subject_id')]
    rng.shuffle(groups)
    chosen=set()
    n=p=0
    while True:
        remaining=[(subject,nsub,npos) for subject,nsub,npos in groups if subject not in chosen]
        if not remaining:break
        score0=abs(n-n_target)+2.4*abs(p-p_target)
        best=None
        for subject,nsub,npos in remaining:
            nnew=n+nsub;pnew=p+npos
            error=abs(nnew-n_target)+2.4*abs(pnew-p_target)
            if nnew>n_target+2:error+=(nnew-n_target)*3
            if not chosen and pnew==0:error+=1.0
            score=(error,rng.random())
            if best is None or score<best[0]:
                best=(score,subject,nsub,npos)
        _,subject,nsub,npos=best
        if chosen and n>=max(2,n_target-3) and abs(n+nsub-n_target)+2.4*abs(p+npos-p_target)>=score0:
            break
        chosen.add(subject);n+=nsub;p+=npos
        if n>=n_target+2:break
    if not chosen:raise RuntimeError('Empty support')
    return chosen

def main():
    assert not OUT.exists(),'Refusing overwrite '+str(OUT)
    assert (SRC/'prepare_audit.json').exists()
    assert len(list(V2.iterdir()))==243
    qc=pd.read_csv(SRC/'binary/support_0p1/fold01/infos.csv',dtype=str,keep_default_na=False)
    qc=qc[qc.dataset=='inference'].copy()
    assert len(qc)==243 and qc.name.is_unique
    fold_of,subjects=assign_patient_folds(qc)
    qc['assignment']=qc.subject_id.map(fold_of)
    assert qc.assignment.notna().all()
    qc.to_csv('/tmp/otitenet_stratification_patient_assignment_20261103.csv',index=False)
    OUT.mkdir(parents=True)
    reports=[]
    for kind in ('binary','four_classes'):
        first=SRC/kind/'support_0p1/fold01/infos.csv'
        infos=pd.read_csv(first,dtype=str,keep_default_na=False)
        hist=infos[infos.dataset!='inference'].copy()
        assert len(hist)==2026 and hist.group.eq('train').all()
        assert hist.name.is_unique
        for level,rate in LEVELS.items():
            validnames=Counter();testnames=Counter();validpatients=Counter();testpatients=Counter()
            rows=[]
            for i in range(10):
                base=qc.copy()
                base['group']=np.where(base.assignment==i,'valid',
                        np.where(base.assignment==(i+1)%10,'test','train'))
                support=select_support(base,rate,seed=45+100*i+int(rate*1000))
                base.loc[(base.group=='train')&(~base.subject_id.isin(support)),'group']='unused'
                assert base.groupby('subject_id').group.nunique().max()==1
                assert (base.group=='valid').sum() in (24,25)
                assert (base.group=='test').sum() in (24,25)
                assert ((base.group=='valid')&(base.label=='NotNormal')).sum() in (2,3)
                assert ((base.group=='test')&(base.label=='NotNormal')).sum() in (2,3)
                qout=base.drop(columns=['assignment'])
                f=OUT/kind/f'support_{level}'/f'fold{i+1:02d}'
                f.mkdir(parents=True)
                full=pd.concat([hist,qout],ignore_index=True)
                assert full.name.is_unique
                for obj in hist.itertuples():
                    target=(SRC/kind/'support_0p1/fold01'/obj.name).resolve()
                    assert target.is_file(),target
                    (f/obj.name).symlink_to(target)
                for obj in qout.itertuples():
                    target=(V2/obj.name).resolve()
                    assert target.is_file(),target
                    (f/obj.name).symlink_to(target)
                    if obj.group=='valid':
                        validnames[obj.name]+=1;validpatients[obj.subject_id]+=1
                    if obj.group=='test':
                        testnames[obj.name]+=1;testpatients[obj.subject_id]+=1
                full.to_csv(f/'infos.csv',index=False)
                counts=qout.group.value_counts().to_dict()
                rec={'task':kind,'evaluation_protocol':'patient_stratified_cv10_pooled',
                    'scenario_label':level,'scenario_fraction':rate,
                    'cv_run':i+1,'repeat':i+1,'fold':i+1,'repeat_seed':45+i,
                    'dataset_path':str(f),'historical_train':2026,
                    'total_inference':243,'target_inference_train':round(243*rate),
                    'inference_train':counts.get('train',0),
                    'inference_valid':counts.get('valid',0),
                    'inference_test':counts.get('test',0),
                    'inference_unused':counts.get('unused',0),
                    'inference_valid_positive':int(((qout.group=='valid')&(qout.label=='NotNormal')).sum()),
                    'inference_test_positive':int(((qout.group=='test')&(qout.label=='NotNormal')).sum()),
                    'inference_train_positive':int(((qout.group=='train')&(qout.label=='NotNormal')).sum())}
                rows.append(rec)
            assert len(validnames)==len(testnames)==243
            assert set(validnames.values())==set(testnames.values())=={1}
            assert len(validpatients)==len(testpatients)==138
            assert validpatients==testpatients
            assert sorted(r['inference_valid_positive'] for r in rows)==[2]+[3]*9
            assert sorted(r['inference_test_positive'] for r in rows)==[2]+[3]*9
            assert sorted(r['inference_valid'] for r in rows)==[24]*7+[25]*3
            assert sorted(r['inference_test'] for r in rows)==[24]*7+[25]*3
            manifest=OUT/kind/f'manifest_{level}.csv'
            pd.DataFrame(rows).to_csv(manifest,index=False)
            print('DONE',kind,level,
                  'positive_valid',[r['inference_valid_positive'] for r in rows],
                  'positive_test',[r['inference_test_positive'] for r in rows],
                  'support',[r['inference_train'] for r in rows],flush=True)
            reports.append({'task':kind,'support':level,'manifest':str(manifest),
                'exact_valid_243':True,'exact_test_243':True,
                'patient_disjoint':True,'fold_positive_9x3_1x2':True,
                'fold_size_7x24_3x25':True,'historical_train':2026})
    (OUT/'prepare_audit.json').write_text(json.dumps(reports,indent=2)+'\n')
    (OUT/'patient_fold_map.json').write_text(json.dumps(fold_of,indent=2)+'\n')
    print('READY_ALL_120_STRATIFIED_SPLITS',flush=True)
if __name__=='__main__':main()
