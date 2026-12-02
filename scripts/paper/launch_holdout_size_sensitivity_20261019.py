#!/usr/bin/env python3
"""Preserve the original 10% reference; launch three five-repeat allocation arms."""
from pathlib import Path
import csv, copy, hashlib, json, os, random, shutil, subprocess, time
import pandas as pd
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/holdout_size_sensitivity_20261019'
DATA=ROOT/'data/holdout_size_sensitivity_20261019'
BASE=ROOT/'paper_outputs/patient-v2-full-20260916'
ARMS=['equal','all_valid','all_test']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def setarg(cmd,k,v):
    assert cmd.count(k)==1,k
    cmd[cmd.index(k)+1]=str(v)
def prepare():
    assert not OUT.exists() and not DATA.exists()
    OUT.mkdir(); DATA.mkdir()
    shutil.copy2(__file__,OUT/Path(__file__).name)
    manifest=ROOT/'data/patient_inductive_v2/patient_inductive_v2_seed42_repeats5_scenarios.csv'
    src=pd.read_csv(manifest); src=src[src.scenario_label.eq('0p1')].sort_values('repeat')
    assert len(src)==5
    job=next(j for j in json.loads((BASE/'queue.json').read_text()) if j['name']=='C02_arcface_fgsm_inverse_triplet_P0p1')
    cfg=Path(job['command'][job['command'].index('--fixed_hparams')+1]); shutil.copy2(cfg,OUT/cfg.name)
    source_hashes={str(f):sha(f) for f in (ROOT/'src/otitenet').rglob('*.py')}
    audit=[]; queues=[]; frozen=[]
    # The original archived checkpoint predictions remain a descriptive size-only control.
    preds=pd.read_csv(ROOT/'paper_outputs/drive_review_20261017/binary/predictions_all_target_images.csv',dtype={'subject_id':str})
    for arm in ARMS:
        armrows=[]
        for row in src.to_dict('records'):
            rep=int(row['repeat']); oldpath=Path(row['dataset_path']); old=pd.read_csv(oldpath/'infos.csv',dtype={'subject_id':str})
            source_hashes[str(oldpath/'infos.csv')]=sha(oldpath/'infos.csv')
            target=old[old.dataset.eq('inference')]; unused=target[target.group.eq('unused')]
            assert len(target)==243 and not target.groupby('subject_id').group.nunique().gt(1).any()
            groups=unused.groupby('subject_id').size().to_dict(); keys=sorted(groups); random.Random(8000+rep).shuffle(keys)
            if arm=='equal':
                possible={0:[]}
                for k in keys:
                    for n,chosen in list(possible.items())[::-1]:
                        if n+groups[k] not in possible: possible[n+groups[k]]=chosen+[k]
                n=min(possible,key=lambda n:(abs(2*n-len(unused)),n))
                valid_patients=set(possible[n])
                assert abs(2*n-len(unused))<=max(groups.values())
            else: valid_patients=set(keys) if arm=='all_valid' else set()
            new=old.copy(); mask=new.dataset.eq('inference') & new.group.eq('unused')
            new.loc[mask,'group']=new.loc[mask,'subject_id'].map(lambda x:'valid' if x in valid_patients else 'test')
            assert old.loc[old.group.eq('train')].equals(new.loc[new.group.eq('train')])
            assert old.loc[old.group.isin(['valid','test'])].equals(new.loc[old.group.isin(['valid','test'])])
            assert not new[new.dataset.eq('inference')].group.eq('unused').any()
            assert not new[new.dataset.eq('inference')].groupby('subject_id').group.nunique().gt(1).any()
            dest=DATA/arm/oldpath.name;dest.mkdir(parents=True)
            for f in oldpath.iterdir():
                if f.name not in ['infos.csv','scenario_summary.json']: (dest/f.name).symlink_to(f.resolve())
            new.to_csv(dest/'infos.csv',index=False)
            newtarget=new[new.dataset.eq('inference')]
            r=copy.deepcopy(row);r['dataset_path']=str(dest)
            for split in ['train','valid','test','unused']:
                r['inference_'+split]=int(newtarget.group.eq(split).sum())
                r['inference_'+split+'_subjects']=int(newtarget.loc[newtarget.group.eq(split),'subject_id'].nunique())
            r['infos_sha256']=sha(dest/'infos.csv')
            r['split_manifest_sha256']=r['infos_sha256']
            armrows.append(r)
            counts={'arm':arm,'repeat':rep,'original_unused':len(unused),'original_valid':int(target.group.eq('valid').sum()),'original_test':int(target.group.eq('test').sum())}
            for split in ['train','valid','test']:
                part=newtarget[newtarget.group.eq(split)]
                counts[split+'_n']=len(part);counts[split+'_patients']=part.subject_id.nunique()
                counts[split+'_NotNormal']=int(part.label.eq('NotNormal').sum())
            audit.append(counts)
            pr=preds[preds.repeat.eq(rep)].copy();roles=dict(zip(newtarget.name,newtarget.group))
            assert set(pr.name)==set(newtarget.name)
            pr['sensitivity_role']=pr.name.map(roles);pr['allocation_arm']=arm
            frozen.append(pr)
        man=OUT/f'{arm}_scenarios.csv';pd.DataFrame(armrows).to_csv(man,index=False)
        command=copy.deepcopy(job['command']);task='holdout_size_'+arm+'_20261019'
        for k,v in [('--task',task),('--exp_id','C02_arcface_fgsm_inverse_triplet_P0p1'),('--run_tag','SIZE_'+arm+'_C02_P0p1_S42'),('--repeat_manifest',man),('--path',armrows[0]['dataset_path']),('--fixed_hparams',OUT/cfg.name),('--num_workers',2)]:setarg(command,k,v)
        queues.append({'arm':arm,'task':task,'command':command})
    pd.DataFrame(audit).to_csv(OUT/'allocation_counts.csv',index=False)
    pd.concat(frozen).to_csv(OUT/'frozen_checkpoint_allocation_predictions.csv',index=False)
    shutil.copy2(manifest,OUT/'REFERENCE_original_scenarios.csv')
    shutil.copy2(ROOT/'paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv',OUT/'REFERENCE_original_selected_configurations.csv')
    (OUT/'source_hashes.json').write_text(json.dumps(source_hashes,indent=2))
    (OUT/'queue.json').write_text(json.dumps(queues,indent=2))
    (OUT/'protocol.json').write_text(json.dumps({'reference':'Original 10%-support five-repeat model, unchanged. S8 expansion also retained separately.','configuration':job['name'],'arms':ARMS,'fits':15,'fixed_train_support':True,'patient_groups_preserved':True,'label_mapping':'Original binary: Wax and Tube -> NotNormal','early_stopping':'validation MCC within each enlarged validation arm','selection':'No HPO or test-based configuration selection','diagnostic':'Frozen checkpoint reassignment is separate from the newly trained arms. It isolates scoring-set changes but inherits archived/recomputed prediction discrepancies.','caution':'Same cohort and repeated patients; this does not establish external generalization. Allocation changes patient mix as well as size.'},indent=2))
    print(pd.DataFrame(audit).to_string(index=False),flush=True)
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT),'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','DVC_STUDIO_OFFLINE':'true'}
    for arm in ARMS:
        log=(OUT/f'{arm}_runner.log').open('ab')
        proc=subprocess.Popen([str(ROOT/'.conda/bin/python'),str(OUT/Path(__file__).name),'--arm',arm],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/f'{arm}_runner_pid.txt').write_text(str(proc.pid));print('LAUNCHED',arm,proc.pid,flush=True)
def execute(arm):
    job=next(j for j in json.loads((OUT/'queue.json').read_text()) if j['arm']==arm)
    hashes=json.loads((OUT/'source_hashes.json').read_text())
    assert all(sha(Path(p))==h for p,h in hashes.items()),'Source code or reference manifests changed'
    p=OUT/f'{arm}_status.json';p.write_text(json.dumps({'state':'running','arm':arm,'fits_expected':5,'started':time.time()}))
    code=subprocess.run(job['command'],cwd=ROOT).returncode
    ledgers=list((ROOT/'logs/progresses'/job['task']/'csv').glob('*repeat_progress.csv'))
    complete=False
    for f in ledgers:
        for r in csv.DictReader(f.open()):
            if r.get('event')=='trial_aggregate' and r.get('status')=='completed' and len(json.loads(r.get('completed_scores','[]')))==5:complete=True
    p.write_text(json.dumps({'state':'done' if code==0 and complete else 'blocked','returncode':code,'complete_five_repeats':complete,'arm':arm,'time':time.time()}))
    if code or not complete:raise RuntimeError(f'{arm} failed: {code}, complete={complete}')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS);a=p.parse_args()
    if a.arm:execute(a.arm)
    else:prepare()
