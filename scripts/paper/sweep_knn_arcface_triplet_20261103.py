#!/usr/bin/env python3
"""Validation-only kNN sweep for ArcFace and triplet OtiteNet embeddings.

Scopes exactly to saved Siamese runs with classif_loss in (arcface, triplet)
and siamese_inference=knn. No CNN, matching-network, CE/hinge or perforation
binary experiments. For each configuration, uses five patient-grouped
repeats with SAVED embeddings, trains no new encoder, and selects k=5..20
and metric/weights by mean VALID MCC. Test evaluated once after selection.

Examples:
  python scripts/paper/sweep_knn_arcface_triplet_20261103.py --task otitenet_crop_binary_benignwax_tube_20261103
  python scripts/paper/sweep_knn_arcface_triplet_20261103.py --task otitenet_crop_4classes_curated_20261103
  python scripts/paper/sweep_knn_arcface_triplet_20261103.py --task patient-v2-full-20260916 --name C02_arcface_fgsm_inverse_triplet_P0p1
"""
import argparse, json, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef,accuracy_score,confusion_matrix
from sklearn.metrics.pairwise import euclidean_distances,cosine_distances
from threadpoolctl import threadpool_limits

R=Path('/home/simon/otitenet')
CONFIGS=('arcface','triplet')
PARAMS=[(metric,weights,k) for metric in ('euclidean','cosine')
                         for weights in ('uniform','distance') for k in range(5,21)]
def read_embeddings(folder):
    out={}
    for subset in ('train','valid','test'):
        f=Path(folder)/(subset+'_encodings.npz')
        if not f.exists():return None
        with np.load(f,allow_pickle=True) as data:
            x=np.asarray(data['embeddings'],dtype=np.float32)
            names=np.asarray(data['names']).astype(str)
            labels=np.asarray(data['labels']).astype(str)
        if len(x)!=len(names) or len(x)!=len(labels) or not np.isfinite(x).all():
            raise ValueError('Invalid embedding array '+str(f))
        if len(set(names))!=len(names):raise ValueError('Duplicate names '+str(f))
        out[subset]=(x,names,labels)
    train_names=set(out['train'][1])
    valid_names=set(out['valid'][1])
    test_names=set(out['test'][1])
    assert not train_names.intersection(valid_names)
    assert not train_names.intersection(test_names)
    assert not test_names.intersection(valid_names)
    assert len(out['train'][0])>=20
    return out

def sorted_neighbours(x,y,metric):
    distances=euclidean_distances(y,x) if metric=='euclidean' else cosine_distances(y,x)
    # Stable tie handling by training sample index for reproducibility.
    order=np.argsort(distances,axis=1,kind='stable')[:,:20]
    dist=np.take_along_axis(distances,order,axis=1)
    return order,dist

def predict_bank(train_labels, neighbours, distance, weights,k):
    classes=np.unique(train_labels)
    labels=train_labels[neighbours[:,:k]]
    if weights=='uniform':
        votes=np.stack([(labels==c).sum(axis=1) for c in classes],axis=1)
    else:
        vals=1/np.maximum(distance[:,:k],1e-8)
        # sklearn inverse-distance convention: exact matches alone get vote.
        exact=(distance[:,:k]<=1e-8)
        if exact.any():
            vals=np.where(exact,1.,0.)*exact.any(axis=1,keepdims=True) + vals*(~exact.any(axis=1,keepdims=True))
        votes=np.stack([np.where(labels==c,vals,0).sum(axis=1) for c in classes],axis=1)
    return classes[np.argmax(votes,axis=1)]

def metrics(y,p):
    return {'mcc':float(matthews_corrcoef(y,p)),
      'accuracy':float(accuracy_score(y,p)),
      'confusion':confusion_matrix(y,p,labels=sorted(set(y)|set(p))).tolist()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--task',required=True)
    parser.add_argument('--name',default=None)
    a=parser.parse_args()
    task=a.task
    assert task in {'patient-v2-full-20260916',
                    'otitenet_crop_binary_benignwax_tube_20261103',
                    'otitenet_crop_4classes_curated_20261103'},task
    q=json.loads((R/'paper_outputs'/task/'queue.json').read_text())
    selected=[]
    for job in q:
        if a.name and job['name']!=a.name:continue
        if job['family'] not in ('siamese','arcface','triplet'):continue
        cmd=job['command']
        if '--classif_loss' not in cmd:continue
        objective=cmd[cmd.index('--classif_loss')+1]
        if objective not in CONFIGS:continue
        inference=cmd[cmd.index('--siamese_inference')+1] if '--siamese_inference' in cmd else 'knn'
        if inference!='knn':continue
        selected.append((job,objective))
    assert selected,'No ArcFace/triplet kNN jobs found'
    out=R/'paper_outputs'/('knn_arcface_triplet_sweep_'+task+'_20261103')
    out.mkdir(exist_ok=True)
    for job,objective in selected:
        name=job['name']
        progress_files=list((R/'logs/progresses'/task/'csv').glob('*'+name+'*repeat_progress.csv'))
        if len(progress_files)!=1:
            print('PENDING',name,'progress_logs',len(progress_files),flush=True)
            continue
        p=pd.read_csv(progress_files[0])
        events=p[p.event=='repeat_completed'].sort_values('repeat_index')
        if len(events)!=5:
            print('PENDING',name,'completed_repeats',len(events),flush=True)
            continue
        rows=[]
        for _,event in events.iterrows():
            d=read_embeddings(R/str(event.run_dir))
            if d is None:break
            rows.append((int(event.repeat_index),d))
        if len(rows)!=5:
            print('PENDING',name,'available_encodings',len(rows),flush=True)
            continue
        # Validate first. Each run's embedding bank is fit to its own training split.
        records=[]
        with threadpool_limits(limits=2):
            for metric in ('euclidean','cosine'):
                caches={}
                for rep,fold in rows:
                    tx,tnames,ty=fold['train']
                    vx,vnames,vy=fold['valid']
                    idx,dist=sorted_neighbours(tx,vx,metric)
                    caches[rep]=(ty,vy,idx,dist)
                for weights in ('uniform','distance'):
                    for k in range(5,21):
                        scores=[]
                        for rep,fold in rows:
                            ty,vy,idx,dist=caches[rep]
                            yhat=predict_bank(ty,idx,dist,weights,k)
                            scores.append(metrics(vy,yhat)['mcc'])
                        records.append({'metric':metric,'weights':weights,'k':k,
                              'valid_mcc_mean':float(np.mean(scores)),
                              'valid_mcc_std':float(np.std(scores,ddof=1)),
                              'validation_repeats':json.dumps([round(s,6) for s in scores])})
        frame=pd.DataFrame(records).sort_values(
            ['valid_mcc_mean','valid_mcc_std','k'],ascending=[False,True,True])
        frame.to_csv(out/(name+'_validation_search.csv'),index=False)
        win=frame.iloc[0]
        baseline=frame[(frame.metric=='euclidean')&(frame.weights=='uniform')&(frame.k==5)].iloc[0]
        # Test only selected candidate and original baseline; never use to pick k.
        selected_reports={}
        with threadpool_limits(limits=2):
            for tag,row in [('winner',win),('baseline_k5',baseline)]:
                preds=[];gold=[];test_rows=[]
                for rep,fold in rows:
                    trainx,trainnames,trainy=fold['train']
                    testx,testnames,testy=fold['test']
                    idx,dist=sorted_neighbours(trainx,testx,row.metric)
                    yhat=predict_bank(trainy,idx,dist,row.weights,int(row.k))
                    preds.extend(yhat)
                    gold.extend(testy)
                    for nm,yi,pi in zip(testnames,testy,yhat):
                        test_rows.append({'repeat':rep,'name':nm,'true_label':yi,'pred_label':pi})
                report=metrics(np.array(gold),np.array(preds))
                report['fold_mean_validation_mcc']=float(row.valid_mcc_mean)
                report['selection']={'metric':str(row.metric),'weights':str(row.weights),'k':int(row.k)}
                report['n_test_pred']=len(gold)
                pd.DataFrame(test_rows).to_csv(out/(name+'_'+tag+'_test_predictions.csv'),index=False)
                selected_reports[tag]=report
        summary={'task':task,'job':name,'objective':objective,'inference':'knn',
          'training':'none; posthoc saved representations',
          'validation_protocol':'5 patient-grouped repeats, mean validation MCC used for all candidate selection',
          'candidate_k_range':[5,20],'metrics':['euclidean','cosine'],
          'weights':['uniform','distance'],'test_evaluated_after_k_selection':True,
          'validation_winner':selected_reports['winner'],
          'original_k5_baseline':selected_reports['baseline_k5']}
        (out/(name+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
        print('COMPLETE',name,'VALID_WINNER',round(float(win.valid_mcc_mean),4),
          'k',int(win.k),'metric',win.metric,'weights',win.weights,
          'TEST_MCC',round(selected_reports['winner']['mcc'],4),
          'BASELINE_VALID',round(float(baseline.valid_mcc_mean),4),flush=True)
    print('RESULTS_FOLDER',out,flush=True)

if __name__=='__main__':
    main()
