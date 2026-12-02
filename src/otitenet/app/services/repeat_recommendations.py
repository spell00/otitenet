"""Validation-only recommendations with explicit complete repeat membership."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def _collect_comparisons_cached(root: str, task: str):
    """Parse all repeat ledgers once and share candidates/rejections across the app."""
    from otitenet.app.services.experiment_comparison import collect_comparisons
    return collect_comparisons(Path(root), task)


def clear_repeat_recommendation_cache() -> None:
    _collect_comparisons_cached.clear()



def rank_models(frame, root='.'):
    if frame is None or frame.empty:
        return frame

    root_path = Path(root)
    task_indexes = {}
    task_has_repeat_ledgers = {}

    def _task_index(task):
        task = str(task)
        if task in task_indexes:
            return task_indexes[task]
        trials = _collect_comparisons_cached(str(root), task)[0]
        path_index = {}
        for _, trial in trials.iterrows():
            suffix = {'CNN transfer':'cnn_transfer','CNN scratch':'cnn_scratch','MLP':'mlp'}.get(trial['model'])
            try:
                run_dirs = json.loads(trial['run_dirs'])
            except (TypeError, json.JSONDecodeError):
                run_dirs = []
            for run_dir in run_dirs:
                target = Path(run_dir).resolve()
                if suffix:
                    target = target / suffix
                path_index[str(target)] = trial
        task_indexes[task] = path_index
        task_has_repeat_ledgers[task] = any(
            (root_path/'logs/progresses'/task/'csv').glob('*repeat_progress.csv')
        )
        return path_index

    rows = []
    seen = set()
    for _, original in frame.iterrows():
        row = original.to_dict()
        task = row.get('Task', row.get('task'))
        if not task:
            rows.append(row)
            continue

        path_index = _task_index(task)
        match = None
        for key in ('Source Run Path','Artifact Log Path','Log Path','Best Model Dir'):
            value = row.get(key)
            if value is None or str(value) in ('','nan','None'):
                continue
            path = Path(str(value)).resolve()
            for candidate in (path, *path.parents):
                match = path_index.get(str(candidate))
                if match is not None:
                    break
            if match is not None:
                break

        if match is None:
            # A repeated study must not suggest its incomplete/single best member.
            if task_has_repeat_ledgers.get(str(task), False):
                continue
            rows.append(row)
            continue

        identity = (task, match['study'], match['trial'], match['model'])
        if identity in seen:
            continue
        seen.add(identity)
        row.update({'Valid MCC':match['valid_mcc_mean'], 'MCC':match['valid_mcc_mean'],
                    'Test MCC':match['test_mcc_mean'], 'Repeat SD':match['valid_mcc_sd'],
                    'Valid AUC':np.nan, 'Test AUC':np.nan,
                    'Repeat Count':int(match['repeats']), 'Repeat Group':str(identity),
                    'Recommendation Basis':'mean validation MCC across all repeats'})
        rows.append(row)

    if not rows:
        return frame.iloc[:0].copy()
    result = pd.DataFrame(rows)
    return result.sort_values('Valid MCC', ascending=False, na_position='last').reset_index(drop=True)


def aggregate_heads(member_heads):
    """Require the exact head+n_aug in every member; never use test or max repeat."""
    if not member_heads or any(not entries for entries in member_heads):
        return []
    indexed = [{(str(e['config']), str(e.get('n_aug'))): e for e in entries} for entries in member_heads]
    common = set(indexed[0]).intersection(*(set(m) for m in indexed[1:]))
    result = []
    for key in sorted(common):
        entries = [m[key] for m in indexed]
        scores = [e.get('valid_mcc') for e in entries]
        try:
            values = np.array(scores, dtype=float)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(values).all():
            continue
        result.append(dict(entries[0], valid_mcc=float(values.mean()), mcc=float(values.mean()),
                           repeat_scores=values.tolist(), repeats=len(values),
                           details=f'{len(values)} repeats; validation mean ± SD {values.mean():.4f} ± {values.std(ddof=1):.4f}'))
    return sorted(result, key=lambda e: (-e['valid_mcc'], str(e['config']), str(e.get('n_aug'))))


def required_repeats(args):
    path = Path(str(getattr(args, 'log_path', '') or '.'))
    for directory in (path, path.parent):
        metadata = directory/'run_metadata.json'
        if metadata.is_file():
            record = json.loads(metadata.read_text())
            return int(record.get('args', {}).get('n_repeats', 1))
    return 1


def repeat_members(args):
    from otitenet.app.services.repeat_ensemble import ledger_repeat_rows
    return ledger_repeat_rows({'Task':getattr(args,'task',None), 'Artifact Log Path':getattr(args,'log_path',None)})


def heads_for_repeats(args, enumerate_one, include_all_n_aug=False):
    from otitenet.app.services.inference_results_service import args_from_inference_row
    members = repeat_members(args)
    if members.empty:
        return [] if required_repeats(args) > 1 else None
    expected = int(members.iloc[0].get('n_repeats', 5))
    if set(members['_ensemble_repeat']) != set(range(1, expected+1)):
        return []
    all_heads = []
    for _, row in members.iterrows():
        member_args = args_from_inference_row(args, row.to_dict())
        entries = enumerate_one(member_args, True)
        artifact = Path(row['Log Path'])
        try:
            from otitenet.app.services.experiment_comparison import _score
            if (artifact/'metrics.json').exists():
                metrics = json.loads((artifact/'metrics.json').read_text())
                config = 'trained_cnn'
                score = _score(artifact, 'valid', metrics['valid_mcc'])
            else:
                metrics = json.loads((artifact/'run_summary.json').read_text())
                mode = str(getattr(member_args, 'siamese_inference', 'knn'))
                if mode.startswith('matching'):
                    entries = [e for e in entries if str(e['config']).startswith('matching')]
                config = {'linearsvc':'baseline_linear_svc', 'logisticregression':'baseline_logreg',
                          'knn':str(getattr(member_args, 'n_neighbors', 1))}.get(mode, mode)
                score = _score(artifact, 'valid', metrics['best_values']['valid']['mcc'])
            # Trained head is always available even before post-hoc head optimization.
            if not any(str(e['config'])==config and str(e.get('n_aug'))==str(member_args.n_aug) for e in entries):
                entries.append(dict(config=config, label='Training-validated head: '+config,
                                    valid_mcc=score, mcc=score, n_aug=member_args.n_aug))
        except (OSError, KeyError, ValueError, AttributeError):
            pass
        all_heads.append(entries)
    heads = aggregate_heads(all_heads)
    if include_all_n_aug:
        return heads
    seen = set()
    return [h for h in heads if not (h['config'] in seen or seen.add(h['config']))]


def run_repeat_upload(filename, content, args, cursor, conn, method='mean_probability', **kwargs):
    from otitenet.app.analysis import run_analysis_on_file
    from otitenet.app.services.inference_results_service import args_from_inference_row
    from otitenet.app.services.repeat_ensemble import aggregate_probabilities
    from otitenet.app.display_metrics import _set_classifier_head_on_args_global
    members = repeat_members(args)
    if members.empty and required_repeats(args) > 1:
        raise ValueError('Repeat-validated model has no loadable repeat group; refusing single-model fallback')
    if members.empty:
        return run_analysis_on_file(filename, content, args, cursor, conn, **kwargs)
    expected = int(members.iloc[0].get('n_repeats', 5))
    if set(members['_ensemble_repeat']) != set(range(1,expected+1)):
        raise ValueError(f'All {expected} repeat checkpoints are required; found {len(members)}')
    outputs = []
    for _, member in members.iterrows():
        member_args = args_from_inference_row(args, member.to_dict())
        head = getattr(args,'classifier_head_config',getattr(args,'best_classifier_config',None))
        if head is not None:
            _set_classifier_head_on_args_global(member_args, head)
        member_args.n_aug = getattr(args, 'n_aug', getattr(member_args, 'n_aug', 1))
        member_args.require_class_probabilities = True
        result = run_analysis_on_file(filename, content, member_args, cursor, conn,
                                      **dict(kwargs, generate_gradcam=False))
        outputs.append(result[5] if len(result)>5 else {})
    scores = aggregate_probabilities(outputs, getattr(args, "repeat_aggregation", method))
    prediction = max(scores, key=scores.get)
    # An ensemble has no single-checkpoint Grad-CAM or cached result identity.
    return prediction, scores[prediction], None, False, None, scores
