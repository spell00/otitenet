"""Repeat identity comes from the trial ledger, never from a ranked/deduped table."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate_probabilities(outputs, method='mean_probability'):
    if not outputs or any(not p for p in outputs):
        raise ValueError('Every repeat must return class probabilities')
    labels = sorted(outputs[0])
    if any(set(p) != set(labels) for p in outputs):
        raise ValueError('Repeat models have incompatible class labels')
    matrix = np.array([[p[k] for k in labels] for p in outputs], dtype=float)
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix.sum(axis=1) <= 0).any():
        raise ValueError('Invalid repeat probabilities')
    matrix /= matrix.sum(axis=1, keepdims=True)
    if method == 'mean_probability':
        result = matrix.mean(axis=0)
    elif method == 'highest_confidence':
        result = matrix[int(matrix.max(axis=1).argmax())]
    else:
        raise ValueError(f'Unknown aggregation: {method}')
    return dict(zip(labels, map(float, result)))


def ledger_repeat_rows(selected, root='.'):
    root = Path(root).resolve()
    identities = []
    for key in ('Source Run Path','source_run_log_path','Artifact Log Path','Log Path','log_path','Best Model Dir'):
        value = selected.get(key)
        if value is not None and str(value).strip() not in ('','nan','None'):
            path = Path(str(value))
            identities.append((root/path).resolve() if not path.is_absolute() else path.resolve())
    task = selected.get('Task',selected.get('task'))
    if not identities or not task:
        return pd.DataFrame()
    for ledger in sorted((root/'logs/progresses'/str(task)/'csv').glob('*repeat_progress.csv')):
        with ledger.open() as handle:
            events = list(csv.DictReader(handle))
        completed = [e for e in events if e.get('event') == 'repeat_completed']
        for event in completed:
            run = (root/event['run_dir']).resolve()
            matches = [p for p in identities if p == run or run in p.parents]
            if not matches:
                continue
            suffix = max(matches, key=lambda p: len(p.parts)).relative_to(run)
            peers = [e for e in completed if e['trial_index'] == event['trial_index']]
            rows = []
            for peer in peers:
                peer_run = (root/peer['run_dir']).resolve()
                metadata = json.loads((peer_run/'run_metadata.json').read_text())
                params = {**metadata.get('args',{}), **metadata.get('optimized_params',{})}
                artifact = peer_run/suffix
                if not any((artifact/name).is_file() for name in ('model.pth','best_model.pth')):
                    continue
                row = dict(params)
                row.update({'Task':str(task),'Trial':peer['trial_index'],
                    '_ensemble_repeat':int(float(peer['repeat_index'])),
                    'Repeat':int(float(peer['repeat_index'])),
                    'Model Name':params.get('model_name'), 'Path':params.get('path'),
                    'Artifact Log Path':str(artifact),'Log Path':str(artifact),
                    'Source Run Path':str(peer_run),'Best Model Dir':str(artifact),
                    'Run Tag':params.get('run_tag'), 'Registry ID':None})
                rows.append(row)
            return pd.DataFrame(rows).drop_duplicates('_ensemble_repeat',keep='last') if rows else pd.DataFrame()
    return pd.DataFrame()
