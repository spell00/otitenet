#!/usr/bin/env python3
"""Fresh, matched-configuration patient-v2 study. Prepare first; execute serially."""
import argparse,csv,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
PYTHON=ROOT/'.conda/bin/python'
TASK='patient-v2-full-20260916'
OUT=ROOT/'paper_outputs'/TASK
MANIFEST=ROOT/'data/patient_inductive_v2/patient_inductive_v2_seed42_repeats5_scenarios.csv'

def digest_sources():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('train','data','models','ml','logging','utils')
            for p in sorted((ROOT/'src/otitenet'/folder).rglob('*.py'))}

def prepare():
    from otitenet.utils.experiment_contract import validate_infos
    if OUT.exists(): raise RuntimeError(f'Queue already exists: {OUT}; refusing to overwrite')
    scenarios=pd.read_csv(MANIFEST)
    assert set(scenarios.evaluation_protocol)=={'patient_inductive_v2'}
    for _,r in scenarios.iterrows():
        checked=validate_infos(pd.read_csv(Path(r.dataset_path)/'infos.csv'))
        assert checked['support_count']==r.inference_train
    OUT.mkdir(parents=True);(OUT/'configs').mkdir();(OUT/'jobs').mkdir()
    families=[('cnn_ce','cnn','ce','',0),('cnn_hinge','cnn','hinge','',0),
       ('triplet','siamese','triplet','knn',0),('contrastive','siamese','softmax_contrastive','knn',0),
       ('arcface','siamese','arcface','knn',0),('matching','siamese','matching_nll','matching_networks',0),
       ('contrastive_attention','siamese','softmax_contrastive','matching_networks',0)]
    families += [(mode,'siamese','triplet','knn',20) for mode in ('support_only','support_anchor','support_any')]
    conditions=[('vanilla',0,'no'),('fgsm',1,'no'),('dann',0,'DANN'),
                ('inverse_triplet',0,'inverseTriplet'),('fgsm_dann',1,'DANN'),('fgsm_inverse_triplet',1,'inverseTriplet')]
    configurations=[('resnet18',1e-4,1e-4,1),('resnet18',3e-5,1e-3,3),
                    ('efficientnet_b0',1e-4,1e-4,1),('densenet121',3e-5,1e-4,3),('resnet18',3e-4,1e-4,5)]
    jobs=[]
    # First complete every vanilla family/fraction at C1, then add adaptation conditions.
    for ci,(backbone,lr,wd,n_aug) in enumerate(configurations,1):
      for condition,fgsm,dloss in conditions:
       for fraction in ('0p0','0p02','0p05','0p1','0p25','0p5'):
        selected=scenarios[scenarios.scenario_label.eq(fraction)].sort_values('repeat')
        assert list(selected.repeat)==[1,2,3,4,5]
        r=selected.iloc[0]
        for family,trainer,loss,head,support_epochs in families:
          if fraction=='0p0' and support_epochs: continue
          name=f'C{ci:02d}_{family}_{condition}_P{fraction}'
          tag=f'V2_{"CNN_MLP" if trainer=="cnn" else "SIAMESE"}_{name}_S42'
          fixed=dict(lr=lr,wd=wd,label_smoothing=.05,smoothing=.1,n_aug=n_aug,
                     optimizer_type='adam',model_name=backbone,classif_loss=loss,normalize='yes',
                     gamma=.1,dist_fct='euclidean',dmargin=.5,margin=1.,epsilon=.01,n_neighbors=5)
          config=OUT/'configs'/f'{name}.json';config.write_text(json.dumps(fixed,indent=2))
          cmd=[str(PYTHON),'-m','otitenet.train.'+('train_cnn_mlp_compare' if trainer=='cnn' else 'train_triplet_new'),
               '--task',TASK,'--exp_id',name,'--run_tag',tag,'--path',str(r.dataset_path),
               '--repeat_manifest',str(MANIFEST),'--repeat_label',fraction,'--n_repeats','5',
               '--n_trials','1','--n_epochs',str(1000-support_epochs),'--early_stop','20','--num_workers','4',
               '--seed','42','--n_calibration',str(int(r.inference_train)),
               '--train_datasets','from_infos_csv','--valid_dataset','from_infos_csv','--test_dataset','from_infos_csv',
               '--groupkfold','1','--model_name',backbone,'--new_size','64','--base_resize_size','0','--bs','32',
               '--fixed_hparams',str(config),'--fgsm',str(fgsm),'--dloss',dloss,'--normalize','yes',
               '--optuna_pruner','none','--log_mlflow','0','--amp','1','--amp_dtype','bf16']
          if trainer=='cnn':cmd+=['--compare_all','0','--variant','cnn_transfer','--optimize_dloss','0','--optimize_fgsm','0']
          else:
            cmd+=['--classif_loss',loss,'--siamese_inference',head,'--prototypes_to_use','no',
                  '--n_positives','1','--n_negatives','1','--auto_select_k','0','--n_neighbors','5',
                  '--calibration_preassigned_train','1','--support_final_epochs',str(support_epochs),
                  '--log_comet','0','--log_dvclive','0','--heavy_best_analysis','0','--run_explainability','0','--epoch_progress','0']
            if support_epochs:cmd+=['--support_triplet_mode',family]
          jobs.append(dict(name=name,tag=tag,config=ci,family=family,condition=condition,fraction=fraction,command=cmd))
    (OUT/'queue.json').write_text(json.dumps(jobs,indent=2))
    (OUT/'source_hashes.json').write_text(json.dumps(digest_sources(),indent=2))
    with (OUT/'experiments.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['name','config','family','condition','fraction','repeats']);w.writeheader()
        w.writerows({**{k:j[k] for k in ('name','config','family','condition','fraction')},'repeats':5} for j in jobs)
    print(json.dumps({'task':TASK,'jobs':len(jobs),'fits':len(jobs)*5,'directory':str(OUT)},indent=2))

def execute():
    jobs=json.loads((OUT/'queue.json').read_text())
    source=json.loads((OUT/'source_hashes.json').read_text())
    os.chdir(ROOT)
    env={**os.environ,'PYTHONPATH':str(ROOT/'src')+':'+str(ROOT),'PYTHONUNBUFFERED':'1',
         'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','DVC_STUDIO_OFFLINE':'true'}
    for i,j in enumerate(jobs,1):
        marker=OUT/'jobs'/f'{j["name"]}.done.json'
        if marker.exists():continue
        if digest_sources()!=source:raise RuntimeError('Training sources changed; refusing to mix code versions')
        status={'job':i,'total':len(jobs),'name':j['name'],'state':'running','time':time.time()}
        (OUT/'status.json').write_text(json.dumps(status,indent=2))
        print(f'JOB {i}/{len(jobs)} {j["name"]}',flush=True)
        with (OUT/'jobs'/f'{j["name"]}.log').open('a') as log:
            proc=subprocess.Popen(j['command'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:log.write(line);log.flush();sys.stdout.write(line);sys.stdout.flush()
            code=proc.wait()
        ledgers=list((ROOT/'logs/progresses'/TASK/'csv').glob(j['tag']+'*repeat_progress.csv'))
        complete=False
        for ledger in ledgers:
            events=list(csv.DictReader(ledger.open()))
            for e in events:
                if e.get('event')=='trial_aggregate' and e.get('status')=='completed' and len(json.loads(e.get('completed_scores','[]')))==5:complete=True
        if code or not complete:
            status.update(state='blocked',returncode=code,complete_repeats=complete)
            (OUT/'status.json').write_text(json.dumps(status,indent=2))
            raise RuntimeError(f'{j["name"]} did not complete all five repeats; queue stopped')
        status['state']='completed';marker.write_text(json.dumps(status,indent=2))
    (OUT/'status.json').write_text(json.dumps({'state':'done','jobs':len(jobs)}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    execute() if args.execute else prepare()
