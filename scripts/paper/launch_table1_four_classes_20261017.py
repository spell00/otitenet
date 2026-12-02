#!/usr/bin/env python3
"""Retrain Table 1's selected configurations, ranked by original validation MCC."""
import argparse,copy,hashlib,importlib.util,json,os,sys
from pathlib import Path
import pandas as pd
ROOT=Path('/home/simon/otitenet')
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
spec=importlib.util.spec_from_file_location('original_launcher',ROOT/'scripts/paper/launch_patient_v2_full.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
TASK='four_classes_table1_20261017'
OUT=ROOT/'paper_outputs'/TASK
DATA=ROOT/'data'/TASK
MANIFEST=DATA/'scenarios.csv'
base.TASK=TASK;base.OUT=OUT;base.MANIFEST=MANIFEST
def setarg(cmd,key,value):
    cmd[cmd.index(key)+1]=str(value)
def prepare():
    from otitenet.data.labels import normalize_label,label_scheme_for_task
    from otitenet.utils.experiment_contract import validate_infos
    assert label_scheme_for_task(TASK)=='four_class'
    assert not OUT.exists() and not DATA.exists(),'Refusing overwrite'
    src=ROOT/'paper_outputs/patient-v2-gradcam-v06/selected_fixed_configurations_r5.csv'
    selected=pd.read_csv(src).sort_values('valid_mean',ascending=False,kind='stable').reset_index(drop=True)
    assert len(selected)==24 and abs(selected.iloc[0].valid_mean-.7192191243)<1e-6
    scenarios=pd.read_csv(ROOT/'data/patient_inductive_v2/patient_inductive_v2_seed42_repeats5_scenarios.csv')
    OUT.mkdir(parents=True);(OUT/'configs').mkdir();(OUT/'jobs').mkdir();DATA.mkdir()
    audit=[]
    for i,r in scenarios.iterrows():
        source=Path(r.dataset_path);dest=DATA/source.name;dest.mkdir()
        df=pd.read_csv(source/'infos.csv')
        df['label']=df.raw_label.map(lambda x:normalize_label(x,scheme='four_class'))
        assert set(df.label)=={'Normal','NotNormal','Wax','Tube'}
        check=validate_infos(df)
        assert check['support_count']==r.inference_train
        old=pd.read_csv(source/'infos.csv')
        assert df[['name','group','subject_id']].equals(old[['name','group','subject_id']])
        for name in df.name:
            image=source/name
            assert image.exists(),image
            (dest/name).symlink_to(image.resolve())
        df.to_csv(dest/'infos.csv',index=False)
        scenarios.loc[i,'dataset_path']=str(dest)
        scenarios.loc[i,'infos_sha256']=hashlib.sha256((dest/'infos.csv').read_bytes()).hexdigest()
        summary=scenarios.loc[i].to_dict()
        (dest/'scenario_summary.json').write_text(json.dumps(summary,indent=2))
        audit.append(dict(scenario=source.name,counts=df.groupby(['dataset','group','label']).size().to_dict().__str__()))
    scenarios.to_csv(MANIFEST,index=False)
    oldqueue=json.loads((ROOT/'paper_outputs/patient-v2-full-20260916/queue.json').read_text())
    jobs=[]
    for rank,row in selected.iterrows():
        config=row.config
        if row.family=='cnn':
            config=config.removeprefix('V2_CNN_MLP_')
        original=next(j for j in oldqueue if j['name']==config+'_P'+row.fraction)
        job=copy.deepcopy(original)
        job['name']=f'Rank{rank+1:02d}_'+original['name']
        job['tag']='T1FOUR_'+job['name']+'_S42'
        cmd=job['command']
        cfg=Path(cmd[cmd.index('--fixed_hparams')+1])
        newcfg=OUT/'configs'/cfg.name
        newcfg.write_bytes(cfg.read_bytes())
        r=scenarios[(scenarios.scenario_label==row.fraction)&(scenarios.repeat==1)].iloc[0]
        for key,value in [('--task',TASK),('--exp_id',job['name']),('--run_tag',job['tag']),
                          ('--path',r.dataset_path),('--repeat_manifest',MANIFEST),('--fixed_hparams',newcfg)]:
            setarg(cmd,key,value)
        job.update(rank=rank+1,original_validation_mcc=float(row.valid_mean),original_config=str(row.config))
        jobs.append(job)
    (OUT/'queue.json').write_text(json.dumps(jobs,indent=2))
    (OUT/'source_hashes.json').write_text(json.dumps(base.digest_sources(),indent=2))
    selected.insert(0,'rank',range(1,25));selected.to_csv(OUT/'ranked_table1.csv',index=False)
    (OUT/'data_audit.json').write_text(json.dumps(audit,indent=2))
    (OUT/'experiment.json').write_text(json.dumps(dict(task=TASK,classes=['Normal','NotNormal','Wax','Tube'],
        jobs=24,fits=120,ranking='Original Table 1 valid_mean descending',
        source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        note='Patient target cohort contains only Normal and NotNormal; historical training includes all four classes.'),indent=2))
    (ROOT/'logs/progresses'/TASK).mkdir(parents=True,exist_ok=True)
    (OUT/'status.json').write_text(json.dumps(dict(state='queued',jobs=24,fits=120)))
    print(json.dumps(dict(task=TASK,jobs=24,fits=120,first=jobs[0]['name']),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    base.execute() if args.execute else prepare()
