#!/usr/bin/env python3
"""Run the full historical candidate grid with four distinct class outputs.

The original binary-selected 24-candidate pass is kept separately. This task
repeats all 1,710 planned configurations with unchanged five patient splits,
fixed hyperparameters per configuration, MCC checkpoint selection, and no
test-based selection. Large model artifacts go to the spacious /mnt volume.
"""
import argparse
import csv
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import subprocess
import time
from pathlib import Path

ROOT = Path('/home/simon/otitenet')
TASK = 'four_classes_full_20261019'
OUT = ROOT / 'paper_outputs' / TASK
MANIFEST = ROOT / 'data/four_classes_table1_20261017/scenarios.csv'
STORAGE = OUT / 'artifacts'
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
spec = importlib.util.spec_from_file_location('full_grid_base', ROOT / 'scripts/paper/launch_patient_v2_full.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.TASK, base.OUT, base.MANIFEST = TASK, OUT, MANIFEST
original_digest = base.digest_sources


def digest_sources():
    import pandas as pd
    result = original_digest()
    paths = [MANIFEST]
    paths.extend(Path(p) / 'infos.csv' for p in pd.read_csv(MANIFEST).dataset_path)
    for path in paths:
        result[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


base.digest_sources = digest_sources


def setarg(command, key, value):
    assert command.count(key) == 1, key
    command[command.index(key) + 1] = str(value)


def prepare():
    import pandas as pd
    from otitenet.data.labels import label_scheme_for_task
    from otitenet.utils.experiment_contract import validate_infos

    assert not OUT.exists(), f'Refusing to overwrite {OUT}'
    assert label_scheme_for_task(TASK) == 'four_class'
    scenarios = pd.read_csv(MANIFEST)
    assert len(scenarios) == 30
    audit = []
    for _, scenario in scenarios.iterrows():
        infos = Path(scenario.dataset_path) / 'infos.csv'
        frame = pd.read_csv(infos)
        check = validate_infos(frame)
        assert set(frame.label) == {'Normal', 'NotNormal', 'Wax', 'Tube'}
        assert check['support_count'] == scenario.inference_train
        target = frame[frame.dataset.eq('inference')]
        assert set(target.label).issubset({'Normal', 'NotNormal'})
        audit.append({'scenario': str(scenario.dataset_path), 'sha256': hashlib.sha256(infos.read_bytes()).hexdigest(),
                      'label_counts': {str(k): int(v) for k, v in frame.label.value_counts().items()},
                      'target_label_counts': {str(k): int(v) for k, v in target.label.value_counts().items()}})

    original = json.loads((ROOT / 'paper_outputs/patient-v2-full-20260916/queue.json').read_text())
    assert len(original) == 1710
    OUT.mkdir(parents=True)
    (OUT / 'configs').mkdir()
    (OUT / 'jobs').mkdir()
    STORAGE.mkdir(parents=True, exist_ok=False)
    (STORAGE / 'logs').mkdir()
    loglink = ROOT / 'logs' / TASK
    assert not loglink.exists()
    loglink.symlink_to(STORAGE / 'logs', target_is_directory=True)
    jobs = []
    for item in original:
        job = copy.deepcopy(item)
        command = job['command']
        source_config = Path(command[command.index('--fixed_hparams') + 1])
        config = OUT / 'configs' / source_config.name
        if not config.exists():
            shutil.copy2(source_config, config)
        assert config.read_bytes() == source_config.read_bytes()
        row = scenarios[(scenarios.scenario_label == job['fraction']) & (scenarios.repeat == 1)]
        assert len(row) == 1
        job['tag'] = 'FOURFULL_' + job['name'] + '_S42'
        for key, value in [('--task', TASK), ('--exp_id', job['name']), ('--run_tag', job['tag']),
                           ('--path', row.iloc[0].dataset_path), ('--repeat_manifest', MANIFEST),
                           ('--fixed_hparams', config)]:
            setarg(command, key, value)
        assert command[command.index('--n_repeats') + 1] == '5'
        jobs.append(job)
    (OUT / 'queue.json').write_text(json.dumps(jobs, indent=2))
    hashes = digest_sources()
    (OUT / 'source_hashes.json').write_text(json.dumps(hashes, indent=2))
    (OUT / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    for relative in original_digest():
        path = ROOT / relative
        target = STORAGE / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(Path(__file__), OUT / Path(__file__).name)
    (OUT / 'experiment.json').write_text(json.dumps({
        'task': TASK, 'classes': ['Normal', 'NotNormal', 'Wax', 'Tube'],
        'jobs': len(jobs), 'repeats_per_configuration': 5, 'fits': len(jobs) * 5,
        'hyperparameter_templates': 5, 'support_proportions': ['0p0', '0p02', '0p05', '0p1', '0p25', '0p5'],
        'source_grid': str(ROOT / 'paper_outputs/patient-v2-full-20260916/queue.json'),
        'manifest': str(MANIFEST), 'checkpoint_selection': 'validation MCC',
        'calibration_selection': 'Not introduced; diagnostic review pending. Test never selects candidates.',
        'same_configuration_across_repeats': True,
        'large_artifact_storage': str(STORAGE / 'logs'),
        'checkpoint_retention': 'Retain union of top 10 validation MCC and top 10 validation four-class Brier candidates per arm/support. All predictions, metadata and scores retained.',
        'limitation': 'Target reference labels currently contain Normal/NotNormal only; Wax/Tube sensitivity is not estimable.',
    }, indent=2))
    (ROOT / 'logs/progresses' / TASK).mkdir(parents=True, exist_ok=True)
    (OUT / 'status.json').write_text(json.dumps({'state': 'prepared', 'jobs': len(jobs), 'fits': len(jobs)*5}, indent=2))
    print(json.dumps({'task': TASK, 'jobs': len(jobs), 'fits': len(jobs)*5, 'log_directory': str(loglink)}, indent=2))


def record_metrics_and_retain(job, new_metadata):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import matthews_corrcoef
    classes = ['Normal', 'NotNormal', 'Wax', 'Tube']
    values = []
    directories = []
    for path in sorted(new_metadata):
        meta = json.loads(path.read_text())
        assert meta['args']['exp_id'].startswith(job['name'])
        directories.append(str(path.parent))
        record = {'seed': int(meta['args']['seed']), 'metadata': str(path)}
        for role in ['valid', 'test']:
            pred = path.parent / f'{role}_predictions.csv'
            if not pred.exists():
                pred = path.parent / 'cnn_transfer' / f'{role}_predictions.csv'
            data = pd.read_csv(pred)
            y = data['label'] if 'label' in data else data['true_label']
            labels = data['pred'] if 'pred' in data else data['pred_label']
            probs = data[[f'probs_{x}' for x in classes]].to_numpy(dtype=float)
            assert np.isfinite(probs).all() and (probs >= 0).all()
            probs = probs/probs.sum(axis=1, keepdims=True)
            truth = np.array([[float(c == label) for c in classes] for label in y])
            record[role+'_mcc'] = float(matthews_corrcoef(y, labels))
            record[role+'_brier_multiclass'] = float(np.mean(np.sum((probs-truth)**2, axis=1)))
        values.append(record)
    assert len(values) == 5 and sorted(x['seed'] for x in values) == [42, 43, 44, 45, 46]
    index_path = OUT / 'candidate_calibration_and_retention.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    arm = ('cnn' if job['family'].startswith('cnn_') else 'embedding') + ('_vanilla' if job['condition']=='vanilla' else '_enhanced')
    item = {'name': job['name'], 'arm': arm, 'fraction': job['fraction'], 'fits': values,
            'run_directories': directories, 'valid_mcc': float(np.mean([v['valid_mcc'] for v in values])),
            'valid_brier_multiclass': float(np.mean([v['valid_brier_multiclass'] for v in values]))}
    index = [x for x in index if x['name'] != job['name']] + [item]
    retained = set()
    for key in {(x['arm'], x['fraction']) for x in index}:
        group = [x for x in index if (x['arm'], x['fraction']) == key]
        retained.update(x['name'] for x in sorted(group, key=lambda x: (-x['valid_mcc'], x['name']))[:10])
        retained.update(x['name'] for x in sorted(group, key=lambda x: (x['valid_brier_multiclass'], x['name']))[:10])
    disposable = {'model.pth', 'model.pt', 'metric_loss.pth', 'optimizer.pth', 'optimizer.pt',
                  'prototypes.pkl', 'train_encodings.npz', 'sample_weights.pkl'}
    deleted = 0
    for candidate in index:
        candidate['checkpoints_retained'] = candidate['name'] in retained
        if candidate['checkpoints_retained']:
            continue
        for directory in candidate['run_directories']:
            parent = Path(directory)
            assert parent.resolve().is_relative_to(STORAGE.resolve())
            for path in parent.rglob('*'):
                if path.is_file() and path.name in disposable:
                    deleted += path.stat().st_size
                    path.unlink()
    index_path.write_text(json.dumps(index, indent=2))
    print(f'CALIBRATION RECORDED {job["name"]}; newly freed bytes={deleted}', flush=True)


def execute():
    os.chdir(ROOT)
    jobs = json.loads((OUT/'queue.json').read_text())
    hashes = json.loads((OUT/'source_hashes.json').read_text())
    env = {**os.environ, 'PYTHONPATH': str(ROOT/'src')+':'+str(ROOT), 'PYTHONUNBUFFERED':'1',
           'OMP_NUM_THREADS':'2', 'MKL_NUM_THREADS':'2', 'DVC_STUDIO_OFFLINE':'true'}
    logroot = ROOT/'logs'/TASK
    for i, job in enumerate(jobs, 1):
        marker = OUT/'jobs'/f'{job["name"]}.done.json'
        if marker.exists():
            continue
        if digest_sources() != hashes:
            raise RuntimeError('Training code or manifests changed; refusing to mix versions')
        if shutil.disk_usage(OUT).free < 15*1024**3:
            (OUT/'status.json').write_text(json.dumps({'state':'blocked', 'reason':'Less than 15 GiB free', 'job':i}))
            raise RuntimeError('Insufficient free disk for the next configuration')
        status = {'state':'running', 'job':i, 'total':len(jobs), 'name':job['name'], 'fits_expected':len(jobs)*5, 'time':time.time()}
        (OUT/'status.json').write_text(json.dumps(status, indent=2))
        before = set(logroot.rglob('run_metadata.json'))
        print(f'JOB {i}/{len(jobs)} {job["name"]}', flush=True)
        with (OUT/'jobs'/f'{job["name"]}.log').open('a') as log:
            code = subprocess.run(job['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        complete = False
        for ledger in (ROOT/'logs/progresses'/TASK/'csv').glob(job['tag']+'*repeat_progress.csv'):
            for event in csv.DictReader(ledger.open()):
                if event.get('event') == 'trial_aggregate' and event.get('status') == 'completed' and len(json.loads(event.get('completed_scores','[]'))) == 5:
                    complete = True
        if code or not complete:
            status.update(state='blocked', returncode=code, complete_repeats=complete)
            (OUT/'status.json').write_text(json.dumps(status, indent=2))
            raise RuntimeError(f'{job["name"]} did not finish all five repeats')
        record_metrics_and_retain(job, set(logroot.rglob('run_metadata.json'))-before)
        status['state'] = 'completed'
        marker.write_text(json.dumps(status, indent=2))
    (OUT/'status.json').write_text(json.dumps({'state':'done','jobs':len(jobs),'fits':len(jobs)*5}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        import fcntl
        with (OUT / 'runner.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute()
    else:
        prepare()
