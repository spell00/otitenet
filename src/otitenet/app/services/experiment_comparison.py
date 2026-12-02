"""Auditable repeat comparisons. Test metrics never participate in selection."""
from pathlib import Path
import csv
import hashlib
import json
import re
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef

CONFIG_KEYS = ('model_name','classif_loss','dloss','fgsm','gamma','epsilon','normalize',
               'n_aug','lr','wd','label_smoothing','smoothing','optimizer_type','bs',
               'new_size','base_resize_size','embedding_version','siamese_inference',
               'matching_temperature','matching_metric','prototypes_to_use','margin',
               'dmargin','dist_fct','weighted_sampler','support_final_epochs','support_triplet_mode')


def _json(path):
    return json.loads(path.read_text())


def condition(params):
    dloss = str(params.get('dloss','')).lower()
    fgsm = str(params.get('fgsm','')).lower()
    if dloss in ('no','none') and fgsm in ('0','0.0','false'):
        return 'vanilla'
    if fgsm in ('1','1.0','true') or dloss not in ('','no','none'):
        return '+'.join(x for x in ('FGSM' if fgsm in ('1','1.0','true') else '',
                                   dloss if dloss not in ('','no','none') else '') if x)
    return 'unknown — metadata missing'


def _family(variant, params):
    if variant != 'siamese':
        return {'cnn_transfer':'CNN transfer','cnn_scratch':'CNN scratch','mlp':'MLP'}[variant]
    head = params.get('siamese_inference','unknown')
    loss = params.get('classif_loss','unknown')
    if loss in ('ce','hinge'):
        return f'CNN classifier ({loss}; Siamese trainer)'
    if str(head).startswith('matching'):
        return 'Matching episodic' if loss == 'matching_nll' else 'Matching attention (metric-trained)'
    mode = params.get('support_triplet_mode','') if params.get('support_final_epochs',0) else ''
    return f'Siamese {loss} / {head}' + (f' / {mode}' if mode else '')


def _score(root, split, fallback):
    path = root / f'{split}_predictions.csv'
    if path.exists():
        frame = pd.read_csv(path)
        if {'label','pred'} <= set(frame):
            return float(matthews_corrcoef(frame['label'],frame['pred']))
        if {'y_true','y_pred'} <= set(frame):
            return float(matthews_corrcoef(frame['y_true'],frame['y_pred']))
    value = float(fallback)
    if not np.isfinite(value):
        raise ValueError(f'{split} score is missing or nonfinite')
    return value


def collect_comparisons(repo_root, task):
    """Return complete single-model trial rows plus explicit rejected-trial diagnostics.

    Legacy compare_all runs are split into distinct model families. Every row
    uses all repeats from one trial/config and its own saved validation-selected
    checkpoints, never the maximum across architectures or test scores.
    """
    root=Path(repo_root); output=[]; rejected=[]
    for ledger in sorted((root/'logs/progresses'/str(task)/'csv').glob('*repeat_progress.csv')):
        with ledger.open() as handle:
            events=list(csv.DictReader(handle))
        trials={r['trial_index'] for r in events if r.get('event')=='trial_aggregate'
                and str(r.get('status','')).startswith('completed')}
        for trial in sorted(trials, key=float):
            try:
                group=[r for r in events if r['trial_index']==trial]
                aggregates=[r for r in group if r.get('event')=='trial_aggregate']
                aggregate=aggregates[-1]
                expected=len(json.loads(aggregate['completed_scores']))
                repeats={int(float(r['repeat_index'])):r for r in group if r.get('event')=='repeat_completed'}
                if expected < 2 or sorted(repeats) != list(range(1,expected+1)):
                    raise ValueError('Incomplete repeat coverage')
                by_variant={}
                for repeat,event in sorted(repeats.items()):
                    run=Path(event['run_dir']);run=run if run.is_absolute() else root/run
                    metadata=_json(run/'run_metadata.json'); args=metadata.get('args',{})
                    if not str(metadata.get('run_status','')).startswith('completed'):
                        raise ValueError('Repeat did not complete')
                    params={**args,**metadata.get('optimized_params',{})}
                    fraction=re.search(r'_P(0p\d+)',str(args.get('run_tag',event.get('run_tag',''))))
                    if not fraction:
                        raise ValueError('Missing fraction provenance')
                    contract=run/'evaluation_contract.json'
                    protocol=_json(contract).get('evaluation_protocol','legacy_unverified') if contract.exists() else 'legacy_filename_split/unverified'
                    paths=[run/v/'metrics.json' for v in ('cnn_transfer','cnn_scratch','mlp') if (run/v/'metrics.json').exists()]
                    if not paths:
                        paths=[run/'run_summary.json']
                    for path in paths:
                        metrics=_json(path)
                        variant=path.parent.name if path.name=='metrics.json' else 'siamese'
                        modelroot=path.parent
                        if variant=='siamese':
                            valid=metrics.get('best_values',{}).get('valid',{}).get('mcc')
                            test=metrics.get('best_values',{}).get('test',{}).get('mcc')
                        else:
                            valid=metrics.get('valid_mcc');test=metrics.get('test_mcc')
                        vscore=_score(modelroot,'valid',valid);tscore=_score(modelroot,'test',test)
                        if not np.isfinite([vscore,tscore]).all():
                            raise ValueError('Nonfinite split scores')
                        config={k:params[k] for k in CONFIG_KEYS if k in params}
                        # Parameter-free Matching does not have a KNN hyperparameter.
                        signature=hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode()).hexdigest()[:16]
                        info={'model':_family(variant,params),'condition':condition(params),
                              'fraction':fraction.group(1),'protocol':protocol,'config_id':signature,
                              'params':json.dumps(config,sort_keys=True,default=str),
                              'run_dir':str(run),'repeat':repeat,'valid':vscore,'test':tscore}
                        by_variant.setdefault(variant,[]).append(info)
                for variant,rr in by_variant.items():
                    if len(rr)!=expected or len({(r['config_id'],r['protocol'],r['fraction']) for r in rr})!=1:
                        rejected.append({'ledger':str(ledger),'trial':trial,'reason':f'{variant}: incomplete or mixed configuration/protocol'})
                        continue
                    valid=[r['valid'] for r in rr];test=[r['test'] for r in rr]
                    first=rr[0]
                    output.append({k:first[k] for k in ('model','condition','fraction','protocol','config_id','params')} |
                        {'trial':int(float(trial)), 'study':ledger.stem,'repeats':expected,
                         'valid_mcc_mean':float(np.mean(valid)),'valid_mcc_sd':float(np.std(valid,ddof=1)),
                         'test_mcc_mean':float(np.mean(test)),'test_mcc_sd':float(np.std(test,ddof=1)),
                         'valid_scores':json.dumps(valid),'test_scores':json.dumps(test),
                         'run_dirs':json.dumps([r['run_dir'] for r in rr]),'selection_split':'valid'})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                rejected.append({'ledger':str(ledger),'trial':trial,'reason':str(exc)})
    return pd.DataFrame(output), pd.DataFrame(rejected)


def select_comparisons(candidates, mode='tuned', anchor_fraction='0p02'):
    """Validation-only selection; matched mode freezes an anchor-selected config."""
    if candidates.empty:
        return candidates.copy()
    groups=['protocol','model','condition']
    ranked=candidates.sort_values(['valid_mcc_mean','study','trial'],ascending=[False,True,True])
    if mode=='tuned':
        return ranked.drop_duplicates(groups+['fraction']).sort_values(groups+['fraction'])
    if mode!='matched':
        raise ValueError('Comparison mode must be tuned or matched')
    anchors=ranked[ranked['fraction'].eq(anchor_fraction)].drop_duplicates(groups)
    selected=ranked.merge(anchors[groups+['config_id']],on=groups+['config_id'],how='inner')
    return selected.drop_duplicates(groups+['fraction']).sort_values(groups+['fraction'])


def comparison_wide(selected):
    if selected.empty:
        return pd.DataFrame()
    rows=selected.copy()
    rows['experiment']=rows['model']+' ['+rows['condition']+']'
    return rows.pivot(index=['protocol','fraction'],columns='experiment',
                      values=['valid_mcc_mean','test_mcc_mean']).reset_index()
