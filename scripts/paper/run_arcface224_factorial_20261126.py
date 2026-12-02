#!/usr/bin/env python3
"""Controlled resolution ablation, fixed 2%-trial08 ArcFace hyperparameters.

Input sources in the current fold manifests differ in stored resolution:
most historical images are already 64x64; Quebec images are often 512x512.
Direct224 therefore preserves more detail for Quebec, but cannot restore
detail to historical images. The 64->224 variant equalizes information
resolution before the ResNet18 encoder.
"""
from pathlib import Path
import argparse, json, os, sys, subprocess, time, traceback
import pandas as pd
from sklearn.metrics import matthews_corrcoef

R = Path('/home/simon/otitenet')
sys.path.insert(0, str(R/'scripts/paper'))
import run_siamese_cv10_supports_10trials_20261105_balanced as base

OUT = R/'paper_outputs/otitenet_arcface224_factorial_20261126'
HP = R/'paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary/0p02/configs/trial08.json'
LEVELS = ['0p0', '0p8']
VARIANTS = {'AF': (224, 0), 'AF_IT': (224, 0), 'AF_FGSM': (224, 0)}

def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)

def run_one(variant, level, choice):
    size, base_size = VARIANTS[variant]
    d = OUT/variant/'binary'/level
    d.mkdir(parents=True, exist_ok=True)
    if (d/'pooled_valid_predictions.csv').exists() and (d/'pooled_test_predictions.csv').exists() and (d/'metrics.json').exists():
        print('SKIP_COMPLETE', variant, level, flush=True)
        return
    manifest = base.assert_complete_10fold('binary', level)
    assert HP.is_file()
    cmd = list(choice['command'])
    assert base.fget(cmd, 'classif_loss') == 'arcface'
    assert base.fget(cmd, 'dloss') == 'inverseTriplet'
    assert base.fget(cmd, 'fgsm') == '1'
    tag = f'AF224FACT_{variant}_{level}_S45_20261126'
    args = dict(task=base.NEW_TASK['binary'],
                exp_id=f'AF224FACT_{variant}_{level}_20261126',
                run_tag=tag, path=str(manifest.iloc[0].dataset_path),
                repeat_manifest=str(base.D/'binary'/f'manifest_{level}.csv'),
                repeat_label=level, n_repeats=10, n_trials=1, seed=45,
                n_calibration=int(manifest.iloc[0].inference_train),
                fixed_hparams=str(HP), new_size=size,
                base_resize_size=base_size, num_workers=4,
                amp=1, amp_dtype='bf16', log_mlflow=0,
                auto_select_k=1, n_neighbors=5, fgsm=int(variant=='AF_FGSM'), dloss='inverseTriplet' if variant=='AF_IT' else 'no')
    for k, v in args.items(): base.fs(cmd, k, v)
    atomic_json(d/'protocol.json', dict(variant=variant, support=level,
        new_size=size, base_resize_size=base_size, source_hparams=str(HP),
        source_hparams_json=json.loads(HP.read_text()), folds=10, seed=45,
        command=cmd, status='planned', note='Fixed hyperparameters; no optimization. Validation/test patients identical to prior fixed baseline.'))
    atomic_json(d/'status.json', dict(status='running', started=time.time(), folds_complete=0))
    print('START', variant, level, 'new_size', size, 'base_resize', base_size, flush=True)
    with (d/'training.log').open('a') as log:
        log.write('COMMAND='+repr(cmd)+'\n'); log.flush()
        result = subprocess.run(cmd, cwd=R, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'PYTHONPATH':str(R/'src')+':'+str(R)})
    if result.returncode:
        atomic_json(d/'status.json', dict(status='failed', exit_code=result.returncode, updated=time.time()))
        print('FAILED', variant, level, result.returncode, flush=True)
        return
    matches=list((R/'logs/progresses'/base.NEW_TASK['binary']/'csv').glob('*'+tag+'*repeat_progress.csv'))
    if len(matches)!=1:
        atomic_json(d/'status.json', dict(status='failed', error='nonunique progress', matches=[str(x) for x in matches]))
        print('FAILED_PROGRESS', variant, level, len(matches), flush=True)
        return
    frame=pd.read_csv(matches[0])
    reps=frame[frame.event=='repeat_completed']
    if len(reps)!=10:
        atomic_json(d/'status.json', dict(status='failed', error='incomplete folds', folds_complete=len(reps)))
        print('FAILED_FOLDS', variant, level, len(reps), flush=True)
        return
    scores={}
    for split in ('valid','test'):
        scores[split]=base.pool_saved_predictions(reps, manifest, split, d/f'pooled_{split}_predictions.csv')
    fold_mcc={}
    for split in ('valid','test'):
        fold_mcc[split]=[float(matthews_corrcoef(f.label, f.pred))
                         for row in reps.sort_values('repeat_index').itertuples()
                         for f in [pd.read_csv(base.prediction_file(row.run_dir,split))]]
    atomic_json(d/'metrics.json', dict(variant=variant,support=level,pooled_valid=scores['valid'],
                                      pooled_test=scores['test'],fold_mcc=fold_mcc))
    atomic_json(d/'status.json', dict(status='complete', folds_complete=10,
                                     pooled_valid_mcc=scores['valid']['pooled_mcc'],
                                     pooled_test_mcc=scores['test']['pooled_mcc'],updated=time.time()))
    print('COMPLETE',variant,level,scores['valid']['pooled_mcc'],scores['test']['pooled_mcc'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--only-first', action='store_true')
    p.add_argument('--variant', choices=list(VARIANTS))
    p.add_argument('--level', choices=LEVELS)
    args=p.parse_args()
    selection=base.prior_winners()['0p02']
    choice=selection['choice']
    # User requested 80% first. At each support compare direct224 vs 64->224.
    plan=[(v, l) for l in LEVELS for v in VARIANTS]
    if args.variant:plan=[(v,l) for v,l in plan if v==args.variant]
    if args.level:plan=[(v,l) for v,l in plan if l==args.level]
    if args.only_first:plan=plan[:1]
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'study_plan.json',dict(plan=plan, source=str(HP),
                baseline=str(R/'paper_outputs/otitenet_fixed2pct_trial08_transfer_cv10_20261109'),
                interpretation='Existing historical images are already 64px, so direct224 does not restore their original resolution.',
                model='ResNet18 ArcFace+kNN factorial: AF, AF+IT, AF+FGSM; full AF+IT+FGSM control already complete', selection='fixed hyperparameters, no test selection'))
    for v,l in plan:
        run_one(v,l,choice)
    print('PLAN_FINISHED',flush=True)

if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc()
        sys.exit(10)
