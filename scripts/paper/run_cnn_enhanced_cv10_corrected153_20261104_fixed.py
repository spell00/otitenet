#!/usr/bin/env python3
"""OtiteNet v2: 20-trial Optuna across ten disjoint patient-grouped folds.

Select ONE family per support by its PRIOR mean validation MCC, independently
of the updated v2 data (earlier five repeated fold experiments). The same
chosen family is used for binary / four-class, because no comparable earlier
four-class model rankings exist for the revised labels. Hyperparameter study
is 20 genuine variable trials on validation, baseline enrolled first.
Every trial trains a fresh model from scratch on each of 10 folds, and the
best trial is chosen on the mean ten validation MCC values.

The original trainer computes test scores while training, but test data
never informs this Optuna objective, model-family choice, or candidate order.
For ArcFace/triplet models, online k-search is 5..20 every epoch using
validation only, and the current epoch's valid MCC reflects chosen k.
No kNN search for CNN/matching models.
"""
from pathlib import Path
from collections import Counter
from sklearn.metrics import matthews_corrcoef, accuracy_score, confusion_matrix
import argparse,csv,json,subprocess,copy,time,traceback
import optuna
import pandas as pd

R=Path('/home/simon/otitenet')
D=R/'data/otitenet_v2_hpo_cv10_stratified_20261103'
OUT=R/'paper_outputs/otitenet_cnn_cv10_corrected153_20261104'
OLD_QUEUE=R/'paper_outputs/otitenet_perforation_v1_fixedbest_20261102/queue.json'
LEVEL_ORDER=['0p1','0p5','0p02','0p05','0p25','0p0']
TASK_ORDER=['binary','four_classes']
ORIG_TASK={'binary':'otitenet_crop_binary_benignwax_tube_20261103',
           'four_classes':'otitenet_crop_4classes_curated_20261103'}
NEW_TASK={'binary':'otitenet_v2_hpo_cv10_binary_corrected153_20261103',
          'four_classes':'otitenet_v2_hpo_cv10_four_classes_stratified_20261103'}

def fs(cmd,key,val):
    flag='--'+key
    if flag in cmd:cmd[cmd.index(flag)+1]=str(val)
    else:cmd.extend([flag,str(val)])

def fget(cmd,key,default=None):
    return cmd[cmd.index('--'+key)+1] if '--'+key in cmd else default

def prior_winners():
    q=json.loads(OLD_QUEUE.read_text())
    best={}
    for level in LEVEL_ORDER:
        candidates=[]
        for entry in q:
            if entry['fraction']!=level:continue
            tag=fget(entry['command'],'run_tag',entry.get('tag'))
            files=list((R/'logs/progresses/patient-v2-full-20260916/csv').glob('*'+tag+'*repeat_progress.csv'))
            if len(files)!=1:
                files=list((R/'logs/progresses/patient-v2-full-20260916/csv').glob('*'+entry['name']+'_S42_*repeat_progress.csv'))
            if len(files)!=1:
                raise RuntimeError(f'Missing prior ranking file for {entry["name"]}')
            frame=pd.read_csv(files[0])
            done=frame[frame.event=='repeat_completed']
            if len(done)!=5:raise RuntimeError(f'Incomplete prior results {entry["name"]}')
            score=float(done.repeat_score.mean())
            candidates.append((score,entry))
        assert len(candidates)==4
        score,choice=max(candidates,key=lambda item:item[0])
        best[level]={'score':score,'choice':choice,
          'all_prior_validation_scores':{x['name']:v for v,x in candidates}}
    return best

def assert_complete_10fold(kind,level):
    f=D/kind/f'manifest_{level}.csv'
    assert f.exists(),f
    m=pd.read_csv(f,dtype={'scenario_label':str})
    assert len(m)==10 and list(m.cv_run)==list(range(1,11))
    assert set(m.scenario_label)=={level}
    # Exact patient-level and image-level validation/test across all 10 folds
    images_val=[];images_test=[];patients_val={};patients_test={}
    for row in m.itertuples():
        frame=pd.read_csv(Path(row.dataset_path)/'infos.csv',dtype=str,keep_default_na=False)
        qc=frame[frame.dataset=='inference']
        assert len(qc)==243 and set(qc.group)<=set(('train','valid','test','unused'))
        assert qc.groupby('subject_id').group.nunique().max()==1
        for g in ('valid','test'):
            selected=qc[qc.group==g]
            assert selected.label.nunique()>=2
            if g=='valid':
                images_val.extend(selected.name)
                for patient,group in selected.groupby('subject_id'):
                    assert patient not in patients_val
                    patients_val[patient]=set(group.name)
            else:
                images_test.extend(selected.name)
                for patient,group in selected.groupby('subject_id'):
                    assert patient not in patients_test
                    patients_test[patient]=set(group.name)
    assert len(images_val)==len(images_test)==243
    assert len(set(images_val))==len(set(images_test))==243
    assert len(patients_val)==len(patients_test)==138
    assert patients_val==patients_test
    return m

def prediction_file(rep_dir,group):
    p=Path(rep_dir)
    if not p.is_absolute():p=R/p
    direct=p/(group+'_predictions.csv')
    cnn=p/'cnn_transfer'/(group+'_predictions.csv')
    candidates=[f for f in (direct,cnn) if f.is_file()]
    if len(candidates)!=1:
        raise RuntimeError(f'Expected one saved {group} prediction CSV under {rep_dir}, got {candidates}')
    return candidates[0]

def pool_saved_predictions(reps,manifest,group='valid',save_path=None):
    """MCC for exactly 243 unique Québec images, validation or test, no fold averaging."""
    assert set(reps.repeat_index.astype(int))==set(range(1,11))
    rows=[]
    for row in reps.itertuples():
        fold=int(row.repeat_index)
        p=prediction_file(row.run_dir,group)
        preds=pd.read_csv(p,dtype={'name':str,'label':str,'pred':str,'true_label':str,'pred_label':str},keep_default_na=False)
        if {'true_label','pred_label'}.issubset(preds.columns) and not {'label','pred'}.issubset(preds.columns):
            preds=preds.rename(columns={'true_label':'label','pred_label':'pred'})
        if not {'name','label','pred'}.issubset(preds.columns):
            raise RuntimeError(f'Prediction CSV missing required columns: {p}')
        expected=pd.read_csv(Path(manifest.iloc[fold-1].dataset_path)/'infos.csv',
                             dtype=str,keep_default_na=False)
        expected=expected[(expected.dataset=='inference')&(expected.group==group)]
        if (len(preds)!=len(expected) or not preds.name.is_unique or
            set(preds.name)!=set(expected.name)):
            raise RuntimeError(f'Prediction vs split mismatch {group}, fold={fold}, file={p}')
        reference=expected.set_index('name').label.to_dict()
        if any(reference[name]!=label for name,label in zip(preds.name,preds.label)):
            raise RuntimeError(f'Incorrect labels in {p}')
        preds['fold']=fold
        preds['source_prediction_csv']=str(p)
        rows.append(preds)
    pooled=pd.concat(rows,ignore_index=True)
    if len(pooled)!=243 or not pooled.name.is_unique:
        raise RuntimeError(f'Expected exactly 243 unique {group} predictions, got {len(pooled)}')
    assert (pooled.label=='NotNormal').sum()==28
    assert (pooled.label=='Normal').sum()==215
    if save_path:pooled.to_csv(save_path,index=False)
    mcc=float(matthews_corrcoef(pooled.label,pooled.pred))
    result={'pooled_mcc':mcc,'pooled_accuracy':float(accuracy_score(pooled.label,pooled.pred)),
            'n':243,'n_normal':215,'n_notnormal':28,
            'classes':sorted(set(pooled.label)|set(pooled.pred))}
    result['confusion_matrix']=confusion_matrix(pooled.label,pooled.pred,labels=result['classes']).tolist()
    return result

def make_params(trial,base,cmd):
    hp=copy.deepcopy(base)
    # Tune only parameters active in the chosen model; preserve its objective,
    # backbone, domain kind and support adaptation policy.
    hp['lr']=trial.suggest_float('lr',1e-6,3e-4,log=True)
    hp['wd']=trial.suggest_float('wd',1e-6,1e-2,log=True)
    loss=str(fget(cmd,'classif_loss',base['classif_loss']))
    domain=str(fget(cmd,'dloss','no'))
    fgsm=int(fget(cmd,'fgsm',0))
    if loss in ('ce','hinge'):
        hp['label_smoothing']=trial.suggest_float('label_smoothing',0.,0.2)
    if loss in ('softmax_contrastive','inverse_softmax_contrastive'):
        hp['smoothing']=trial.suggest_float('smoothing',0.03,0.3)
    if loss in ('triplet','triplet_mlp'):
        hp['margin']=trial.suggest_float('margin',0.3,3.)
    if domain in ('inverseTriplet','DANN'):
        hp['gamma']=trial.suggest_float('gamma',0.01,1.,log=True)
    if domain=='inverseTriplet':
        hp['dmargin']=trial.suggest_float('dmargin',0.1,1.)
    if fgsm:
        hp['epsilon']=trial.suggest_float('epsilon',0.001,0.05,log=True)
    return hp

def enqueue_defaults(study,base,cmd):
    p={'lr':base['lr'],'wd':base['wd']}
    loss=str(fget(cmd,'classif_loss',base['classif_loss']))
    domain=str(fget(cmd,'dloss','no'))
    if loss in ('ce','hinge'):p['label_smoothing']=base['label_smoothing']
    if loss in ('softmax_contrastive','inverse_softmax_contrastive'):p['smoothing']=base['smoothing']
    if loss in ('triplet','triplet_mlp'):p['margin']=base['margin']
    if domain in ('inverseTriplet','DANN'):p['gamma']=base['gamma']
    if domain=='inverseTriplet':p['dmargin']=base['dmargin']
    if int(fget(cmd,'fgsm',0)):p['epsilon']=base['epsilon']
    study.enqueue_trial(p,skip_if_exists=True)

def run_one(kind,level,selection,trials=20):
    manifest=assert_complete_10fold(kind,level)
    choice=selection['choice'];base_cmd=list(choice['command'])
    base_hparams=json.loads(Path(fget(base_cmd,'fixed_hparams')).read_text())
    jobdir=OUT/kind/level
    (jobdir/'configs').mkdir(parents=True,exist_ok=True)
    (jobdir/'logs').mkdir(parents=True,exist_ok=True)
    (jobdir/'database').mkdir(parents=True,exist_ok=True)
    summary={'kind':kind,'support':level,'selected_previous_model':choice['name'],
      'selected_prior_mean_valid_mcc':selection['score'],
      'all_previous_candidates':selection['all_prior_validation_scores'],
      'n_optuna_trials':20,'n_folds_each_trial':10,
      'total_fits_planned':200,
      'scope':'CNN enhanced hinge+FGSM+inverseTriplet selected using prior validation only; 80% support concurrent with ArcFace',
      'clinical_labels':'corrected 153 left and right both Normal; current CV10 labels',
      'preprocessing':'quebec_circle_square_v2_20261103',
      'kNN':'not applicable to CNN classifier; direct CNN logits' ,
      'validation':'POOLED MCC on 243 unique validation images, across 10 patient-stratified folds, never arithmetic mean',
      'testing':'test not used in Optuna objective or model selection; post-selection pooled MCC once per winning hyperparameter study. Legacy trainer may log test per epoch',
      'parameter_baselines':base_hparams,'fixed_objective':fget(base_cmd,'classif_loss',base_hparams['classif_loss']),
      'fixed_domain_loss':fget(base_cmd,'dloss','no'),
      'training_model':'cnn_transfer / ResNet18 / hinge / inverseTriplet / FGSM',
      'all_10fold_manifests_validated':True}
    (jobdir/'study_config.json').write_text(json.dumps(summary,indent=2)+'\n')
    db=jobdir/'database/optuna.db'
    study=optuna.create_study(study_name='cnn_enhanced_v2_cv10_fixed_'+kind+'_'+level,
        storage='sqlite:///'+str(db),load_if_exists=True,direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=5),
        pruner=optuna.pruners.NopPruner())
    if len(study.trials)==0:enqueue_defaults(study,base_hparams,base_cmd)

    def evaluate(trial):
        config=make_params(trial,base_hparams,base_cmd)
        n=int(trial.number)+1
        trial_config=jobdir/'configs'/f'trial{n:02d}.json'
        trial_config.write_text(json.dumps(config,indent=2)+'\n')
        cmd=list(base_cmd)
        fs(cmd,'task',NEW_TASK[kind])
        fs(cmd,'exp_id',f'CNN80_T{n:02d}')
        fs(cmd,'run_tag',f'C80HPO_T{n:02d}')
        fs(cmd,'path',str(manifest.iloc[0].dataset_path))
        fs(cmd,'repeat_manifest',str(D/kind/f'manifest_{level}.csv'))
        fs(cmd,'repeat_label',level)
        fs(cmd,'n_repeats',10)
        fs(cmd,'n_trials',1)
        fs(cmd,'seed',45)
        fs(cmd,'n_calibration',int(manifest.iloc[0].inference_train))
        fs(cmd,'fixed_hparams',str(trial_config))
        fs(cmd,'optuna_pruner','none')
        fs(cmd,'num_workers',4)
        fs(cmd,'amp',1)
        fs(cmd,'amp_dtype','bf16')
        fs(cmd,'log_mlflow',0)
        if fget(cmd,'siamese_inference')=='knn':
            fs(cmd,'auto_select_k',1)
            fs(cmd,'n_neighbors',5)
        if fget(cmd,'classif_loss') in ('arcface','triplet'):
            assert fget(cmd,'siamese_inference')=='knn'
        else:
            assert fget(cmd,'siamese_inference')!='knn'
        out=jobdir/'logs'/f'trial{n:02d}.log'
        args={'trial':n,'status':'running','task':kind,'support':level,
            'selection_by':'POOLED_243_valid_predictions_MCC',
            'n_folds':10,'n_trials':20,'parameters':config,'started':time.time()}
        (jobdir/'status.json').write_text(json.dumps(args,indent=2)+'\n')
        trial.set_user_attr('config_file',str(trial_config))
        trial.set_user_attr('log_file',str(out))
        with out.open('w') as stream:
            stream.write('Executing selected model training from scratch on 10 verified patient-grouped folds\n')
            stream.write('COMMAND='+repr(cmd)+'\n')
            stream.flush()
            result=subprocess.run(cmd,cwd=R,stdout=stream,stderr=subprocess.STDOUT,
                check=False,env={'PYTHONPATH':str(R/'src')+':'+str(R),**__import__('os').environ})
        if result.returncode!=0:
            raise RuntimeError(f'Failed {kind}/{level}/trial{n} rc={result.returncode}, log={out}')
        task=NEW_TASK[kind]
        folder=R/'logs/progresses'/task/'csv'
        matches=list(folder.glob('*'+fget(cmd,'run_tag')+'*repeat_progress.csv'))
        if len(matches)!=1:
            raise RuntimeError(f'Expected a unique 10fold progress ledger; got {len(matches)}')
        frame=pd.read_csv(matches[0])
        reps=frame[frame.event=='repeat_completed']
        if len(reps)!=10:
            raise RuntimeError(f'Incomplete ten-fold trial: {len(reps)}')
        scores=reps.sort_values('repeat_index').repeat_score.astype(float).to_list()
        if min(scores)<-1:raise RuntimeError('Bad MCC / invalid repeat')
        pooled=pool_saved_predictions(reps,manifest,'valid',
            save_path=jobdir/('trial%02d_pooled_valid_predictions.csv'%n))
        score=float(pooled['pooled_mcc'])
        # Report test metrics for monitoring only. Never use for selection.
        test_pooled=pool_saved_predictions(reps,manifest,'test',
            save_path=jobdir/('trial%02d_pooled_test_predictions.csv'%n))
        test_fold_scores=[]
        for fold_row in reps.sort_values('repeat_index').itertuples():
            fold_predictions=pd.read_csv(prediction_file(fold_row.run_dir,'test'))
            if {'true_label','pred_label'}.issubset(fold_predictions.columns) and not {'label','pred'}.issubset(fold_predictions.columns):
                fold_predictions=fold_predictions.rename(columns={'true_label':'label','pred_label':'pred'})
            if not {'label','pred'}.issubset(fold_predictions.columns):
                raise RuntimeError(f'Prediction CSV missing required columns for fold test: {fold_row.run_dir}')
            test_fold_scores.append(float(matthews_corrcoef(
                fold_predictions.label,fold_predictions.pred)))
        (jobdir/('trial%02d_test_metrics.json'%n)).write_text(json.dumps({
            'trial':n,'monitoring_only':True,'selected_on_test':False,
            'fold_test_mcc':test_fold_scores,**test_pooled},indent=2)+'\n')
        print('MONITOR_ONLY_TEST_POOLED',kind,level,'trial',n,
              test_pooled['pooled_mcc'],'n',test_pooled['n'],flush=True)
        trial.set_user_attr('fold_valid_mcc_diagnostics_only',scores)
        trial.set_user_attr('pooled_valid_mcc',score)
        trial.set_user_attr('progress_file',str(matches[0]))
        args.update({'status':'complete','pooled_valid_mcc':score,
            'pooled_valid_accuracy':pooled['pooled_accuracy'],
            'pooled_valid_confusion':pooled['confusion_matrix'],
            'fold_valid_mcc_diagnostics_only':scores,'completed':time.time()})
        (jobdir/'status.json').write_text(json.dumps(args,indent=2)+'\n')
        print('COMPLETED',kind,level,'trial',n,
              'POOLED_VALID_MCC',score,'n',pooled['n'],flush=True)
        return score

    n_left=max(0,trials-sum(t.state.name != "WAITING" for t in study.trials))
    if BASELINE_ONLY:
        n_left=min(n_left,max(0,1-sum(t.state.name != 'WAITING' for t in study.trials)))
    if n_left:
        print('START_STUDY',kind,level,'old_best',choice['name'],
              'old_valid',round(selection['score'],4),'trials_left',n_left,flush=True)
        study.optimize(evaluate,n_trials=n_left,catch=(RuntimeError,),show_progress_bar=False)
    if study.best_trials:
        best=study.best_trial
        (jobdir/'best_trial.json').write_text(json.dumps({
            'trial':best.number+1,'pooled_valid_mcc':best.value,
            'params':best.params,'fold_valid_mcc':best.user_attrs.get('fold_valid_mcc'),
            'selected_on_test':False},indent=2)+'\n')
    # Test is evaluated only for the chosen winning hyperparameters, after
    # Optuna finished selecting from pooled validation MCC.
    if len(study.trials)>=trials and study.best_trials:
        winner=study.best_trial
        name=winner.user_attrs.get('progress_file')
        if name:
            frame=pd.read_csv(name)
            repeats=frame[frame.event=='repeat_completed'].sort_values('repeat_index')
            if len(repeats)==10:
                tested=pool_saved_predictions(repeats,manifest,'test',
                    save_path=jobdir/'winner_pooled_test_predictions.csv')
                (jobdir/'winner_pooled_test_metrics.json').write_text(
                    json.dumps(tested,indent=2)+'\n')
                print('FINAL_WINNER_POST_SELECTION_POOLED_TEST',kind,level,
                    winner.number+1,tested['pooled_mcc'],flush=True)
    return len(study.trials)

def main():
    p=argparse.ArgumentParser()
    global BASELINE_ONLY
    p.add_argument('--baseline_only',action='store_true')
    p.add_argument('--dry_run',action='store_true')
    p.add_argument('--kind',choices=TASK_ORDER,default=None)
    p.add_argument('--support',choices=LEVEL_ORDER+['0p8'],default=None)
    p.add_argument('--trials',type=int,default=20)
    a=p.parse_args()
    BASELINE_ONLY=a.baseline_only
    if a.trials!=20 and not a.dry_run:raise ValueError('Production protocol requires 20 trials')
    best=prior_winners()
    # Explicit validation-derived CNN family, not selected using test performance.
    queue=json.loads(OLD_QUEUE.read_text())
    name='C02_cnn_hinge_fgsm_inverse_triplet_P0p1'
    candidate=next(x for x in queue if x['name']==name)
    assert fget(candidate['command'],'fgsm')=='1'
    assert fget(candidate['command'],'dloss')=='inverseTriplet'
    assert fget(candidate['command'],'variant')=='cnn_transfer'
    assert json.loads(Path(fget(candidate['command'],'fixed_hparams')).read_text())['classif_loss']=='hinge'
    best['0p8']={'score':0.7050,'choice':candidate,
      'all_prior_validation_scores':{'CNN_hinge_FGSM_inverseTriplet_0p1':0.7050,'CNN_CE_vanilla_0p1':0.6671,'CNN_hinge_inverseTriplet_0p5':0.6924,'CNN_CE_vanilla_0p5':0.6561}}
    # Preserve independent Optuna study and trial artifacts for parallel CNN comparison.
    OUT.mkdir(parents=True,exist_ok=True)
    audit=[{'level':lv,'model':best[lv]['choice']['name'],
            'previous_validation_MCC':best[lv]['score']} for lv in LEVEL_ORDER]
    (OUT/'previous_best_per_support.json').write_text(json.dumps(audit,indent=2)+'\n')
    if a.dry_run:
        for kind in ['binary']:
            if a.kind and a.kind!=kind:continue
            for lv in ['0p8']:
                if a.support and a.support!=lv:continue
                m=assert_complete_10fold(kind,lv)
                print('PREFLIGHT_OK',kind,lv,best[lv]['choice']['name'],
                    'prior_valid',round(best[lv]['score'],4),
                    '10fold',len(m),'trials',a.trials,flush=True)
        return
    for lv in ['0p8']:
        if a.support and a.support!=lv:continue
        for kind in ['binary']:
            if a.kind and a.kind!=kind:continue
            run_one(kind,lv,best[lv],trials=a.trials)
    print('ALL_REQUESTED_HPO_STUDIES_COMPLETED',flush=True)
if __name__=='__main__':main()
