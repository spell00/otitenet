#!/usr/bin/env python3
"""Audit saved OtiteNet patient predictions: abstention by class confidence 0.8/0.9.

All models, labels and splits fixed. MCC/accuracy and binary Brier computed per
repeat, independently on validation and test. Selection by validation only.
Four-class training keeps four outputs; binary scoring is NotNormal versus rest.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path('/home/simon/otitenet')
SOURCE=ROOT/'paper_outputs/notnormal_vs_rest_20261021'
OUT=ROOT/'paper_outputs/confidence_cutoffs_20261021'
OUT.mkdir(parents=True,exist_ok=True)
THRESHOLDS=[0.,.8,.9]
CATEGORIES=['Normal','NotNormal','Wax','Tube']


def prepare(df,task):
    df=df.copy()
    required={'configuration','repeat','split','image_name','subject_id',
              'true_notnormal','predicted_class','prob_Normal','prob_NotNormal'}
    assert required.issubset(df.columns),required-set(df.columns)
    df['task']=task
    y=df['true_notnormal'].astype(int).to_numpy()
    assert np.isin(y,[0,1]).all()
    pnn=df['prob_NotNormal'].astype(float).clip(0,1).to_numpy()
    df['p_notnormal']=pnn
    df['binary_pred_notnormal']=df['predicted_class'].eq('NotNormal').astype(int)
    probcols=['prob_Normal','prob_NotNormal']
    if task=='four_classes_table1_20261017':
        probcols.extend(['prob_Wax','prob_Tube'])
        assert df[['prob_Wax','prob_Tube']].notna().all().all()
    prob=df[probcols].to_numpy(float)
    prob=np.clip(prob,0,1)
    df['predicted_class_confidence']=np.max(prob,axis=1)
    df['binary_brier_component']=(pnn-y)**2
    if task=='four_classes_table1_20261017':
        n=prob.sum(axis=1)
        # Raw softmax probabilities have minor float16 rounding error.
        assert np.max(np.abs(n-1))<.005
        label=df['reference_label'].astype(str).to_numpy()
        assert set(label).issubset(set(CATEGORIES))
        truth=np.column_stack([label==v.removeprefix('prob_') for v in probcols])
        df['fourclass_brier_component']=((prob-truth)**2).sum(axis=1)
    return df


def metrics(df,threshold):
    total=len(df)
    keep=df['predicted_class_confidence'].to_numpy()>=threshold
    filtered=df.loc[keep]
    n=len(filtered)
    t=filtered['true_notnormal'].to_numpy(dtype=int)
    p=filtered['binary_pred_notnormal'].to_numpy(dtype=int)
    tp=int(np.sum((t==1)&(p==1)));tn=int(np.sum((t==0)&(p==0)))
    fp=int(np.sum((t==0)&(p==1)));fn=int(np.sum((t==1)&(p==0)))
    assert tp+tn+fp+fn==n
    denominator=np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
    mcc=float((tp*tn-fp*fn)/denominator) if denominator else (0. if n else np.nan)
    raw={
        'n_total':total,'n_scored':n,'n_abstained':total-n,'coverage':n/total,
        'n_patients_total':df.subject_id.nunique(),
        'n_patients_with_prediction':filtered.subject_id.nunique(),
        'coverage_patient_any':filtered.subject_id.nunique()/df.subject_id.nunique(),
        'mcc':mcc,
        'accuracy':(tp+tn)/n if n else np.nan,
        'brier_binary':float(filtered['binary_brier_component'].mean()) if n else np.nan,
        'tp':tp,'tn':tn,'fp':fp,'fn':fn,
        'n_positive':int(t.sum()),'n_negative':int(n-t.sum()),
    }
    if 'fourclass_brier_component' in filtered.columns:
        raw['brier_fourclass']=float(filtered['fourclass_brier_component'].mean()) if n else np.nan
    return raw


def task_scores(df,task):
    rows=[]
    for (config,repeat,split),group in df.groupby(['configuration','repeat','split'],sort=False):
        for thr in THRESHOLDS:
            row={'task':task,'configuration':config,'repeat':int(repeat),'split':split,'confidence_cutoff':thr}
            row.update(metrics(group,thr));rows.append(row)
    result=pd.DataFrame(rows)
    assert result.groupby(['configuration','split','confidence_cutoff']).size().eq(5).all()
    return result


def summarize(per_repeat):
    rows=[]
    cols=['mcc','accuracy','coverage','coverage_patient_any','brier_binary',
          'brier_fourclass','n_scored','n_abstained','tp','tn','fp','fn']
    for (task,conf,split,thr),grp in per_repeat.groupby(['task','configuration','split','confidence_cutoff'],sort=False):
        assert len(grp)==5 and set(grp.repeat)=={1,2,3,4,5}
        row={'task':task,'configuration':conf,'split':split,'confidence_cutoff':thr,
             'n_repeats':5,'n_all_images':int(grp.n_total.sum())}
        for c in cols:
            if c not in grp: continue
            values=grp[c].to_numpy(dtype=float)
            row[c+'_mean']=float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
            row[c+'_sd']=float(np.nanstd(values,ddof=1)) if np.isfinite(values).sum()>1 else np.nan
            if c in ['n_scored','n_abstained','tp','tn','fp','fn']:
                row[c+'_sum']=int(np.nansum(values))
        rows.append(row)
    return pd.DataFrame(rows)


def joined(summary,task,cutoff):
    d=summary[(summary.task==task)&(summary.confidence_cutoff==cutoff)]
    v=d[d.split=='valid'].drop(columns='split')
    t=d[d.split=='test'].drop(columns='split')
    return v.merge(t,on=['task','configuration','confidence_cutoff','n_repeats'],
                   suffixes=('_valid','_test'),validate='one_to_one')


def select_best(summary,task,metric,better,thr=0.):
    tbl=joined(summary,task,thr)
    if better=='min': tbl=tbl.sort_values([metric+'_mean_valid','configuration'],ascending=[True,True])
    else: tbl=tbl.sort_values([metric+'_mean_valid','configuration'],ascending=[False,True])
    return tbl.iloc[0]['configuration']


def main():
    raw={
        'patient-v2-full-20260916':pd.read_parquet(SOURCE/'patient-v2-full-20260916_predictions.parquet'),
        'four_classes_table1_20261017':pd.read_csv(SOURCE/'table1_four_output_predictions.csv')
    }
    prepared={task:prepare(d,task) for task,d in raw.items()}
    per_repeat=pd.concat([task_scores(df,task) for task,df in prepared.items()],ignore_index=True)
    summary=summarize(per_repeat)
    per_repeat.to_csv(OUT/'all_models_cutoff_scores_by_repeat.csv',index=False)
    summary.to_csv(OUT/'all_models_cutoff_summary.csv',index=False)
    choices=[]
    for task in raw:
        for label,metric,better in [('winner_validation_mcc','mcc','max'),
                                     ('winner_validation_brier','brier_binary','min')]:
            name=select_best(summary,task,metric,better)
            choices.append((task,label,name))
        if task=='four_classes_table1_20261017':
            name='T1FOUR_Rank01_C02_arcface_fgsm_inverse_triplet_P0p1'
            assert name in prepared[task].configuration.unique()
            choices.append((task,'historical_mcc_0p72',name))
        for thr in [.8,.9]:
            for metric,better in [('mcc','max'),('brier_binary','min')]:
                d=joined(summary,task,thr)
                # Never favor an empty / tiny retained subset.
                d=d[d.coverage_mean_valid>=.5]
                if len(d):
                    index=d[metric+'_mean_valid'].idxmax() if better=='max' else d[metric+'_mean_valid'].idxmin()
                    choices.append((task,f'validation_best_{metric}_cutoff_{thr}',d.loc[index,'configuration']))
    detail=[]
    identities=set()
    for task,label,conf in choices:
        for cutoff in THRESHOLDS:
            single=joined(summary,task,cutoff)
            row=single[single.configuration.eq(conf)]
            assert len(row)==1
            record=row.iloc[0].to_dict()
            record['selection']=label
            detail.append(record)
            identities.add((task,conf))
    chosen=pd.DataFrame(detail)
    chosen.to_csv(OUT/'selected_models_comparison.csv',index=False)
    saved=pd.concat([prepared[task][prepared[task].configuration.eq(name)]
                     for task,name in sorted(identities)],ignore_index=True)
    saved['retained_cutoff_0p8']=(saved.predicted_class_confidence>=.8)
    saved['retained_cutoff_0p9']=(saved.predicted_class_confidence>=.9)
    saved.to_csv(OUT/'selected_models_patient_predictions.csv.gz',index=False,compression='gzip')
    audit={
      'sources':{task:{'configurations':int(df.configuration.nunique()),
                       'rows':len(df),'repeats':int(df.repeat.nunique())} for task,df in prepared.items()},
      'thresholds':THRESHOLDS,'confidence_definition':
        'maximum softmax probability of the model original output classes (two for historical binary, four for four-class)',
      'classification_rule':
        'binary NotNormal vs rest; positive if original model predicted NotNormal; rest negative',
      'brier_definition':
        'binary Brier=(p_NotNormal - is_NotNormal)^2, scored only on retained patients. Four-class Brier=sum_k(p_k-y_k)^2 is additionally recorded for the four-class runs.',
      'mcc_definition':'mean of five per-repeat MCC values, not MCC on concatenated predictions',
      'selection':'Validation only. For models selected with cutoff, at least 50% validation coverage required. No test-based selection.',
      'warnings':['Brier uses the true label and cannot be used as an individual-patient rejection score at inference.',
                  'Coverage measured per image; patient-any coverage separately reported.',
                  'A lower Brier after rejecting low-confidence cases does not necessarily imply improved calibration.']
    }
    (OUT/'methodology.json').write_text(json.dumps(audit,indent=2))
    print('AUDIT',json.dumps(audit))
    print('SELECTED_MAIN')
    for (task,label,conf),z in zip(choices,[None]*len(choices)):
        if label not in ('winner_validation_mcc','winner_validation_brier','historical_mcc_0p72'):continue
        print(task,label,conf)
        view=chosen[(chosen.task==task)&(chosen.selection==label)]
        cols=['confidence_cutoff','coverage_mean_valid','mcc_mean_valid','accuracy_mean_valid','brier_binary_mean_valid','coverage_mean_test','mcc_mean_test','accuracy_mean_test','brier_binary_mean_test']
        if 'brier_fourclass_mean_test' in view:cols+=['brier_fourclass_mean_valid','brier_fourclass_mean_test']
        print(view[cols].to_string(index=False))
    print('OUTPUT',OUT)


if __name__=='__main__':main()
