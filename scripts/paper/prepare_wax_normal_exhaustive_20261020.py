#!/usr/bin/env python3
from pathlib import Path
import json, csv, copy, hashlib, shutil
R=Path('/home/simon/otitenet')
OLD=R/'paper_outputs/binary_wax_normal_full_20261019'
TASK='binary_wax_normal_exhaustive_20261020'
OUT=R/'paper_outputs'/TASK
DATA=R/'data'/TASK
LOG=R/'logs'/TASK
PROGRESS=R/'logs/progresses'/TASK

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def setarg(c,k,v):
    assert c.count(k)==1,k
    c[c.index(k)+1]=str(v)

def main():
    assert not OUT.exists() and not DATA.exists() and not LOG.exists()
    q24=json.loads((OLD/'queue.json').read_text())
    status=json.loads((OLD/'status.json').read_text())
    assert status=={'state':'done','jobs':24,'fits':120}
    assert len(q24)==24
    full=json.loads((OLD/'queue.REFERENCE_full_1710.json').read_text())
    assert len(full)==1710
    for j in q24:
        p=list((PROGRESS.parent/'binary_wax_normal_full_20261019'/'csv').glob(j['tag']+'*repeat_progress.csv'))
        assert len(p)==1,j['name']
        events=list(csv.DictReader(p[0].open()))
        assert sum(x['event']=='repeat_completed' for x in events)==5,j['name']
        assert sum(x['event']=='trial_aggregate' for x in events)==1,j['name']
    assert len({j['name'] for j in full})==1710
    assert {j['fraction'] for j in full}=={'0p0','0p02','0p05','0p1','0p25','0p5'}
    script=(OLD/'launch_binary_wax_normal_full_20261019.py').read_text()
    assert script.count("TASK = 'binary_wax_normal_full_20261019'")==1
    OUT.mkdir(parents=True)
    DATA.mkdir()
    (OUT/'jobs').mkdir()
    (OUT/'configs').mkdir()
    (OUT/'artifacts/logs').mkdir(parents=True)
    shutil.copytree(OLD/'training_code',OUT/'training_code')
    shutil.copy2(R/'data/binary_wax_normal_full_20261019/scenarios.csv',DATA/'scenarios.csv')
    LOG.symlink_to(OUT/'artifacts/logs',target_is_directory=True)
    PROGRESS.mkdir(parents=True)
    for f in (OLD/'configs').glob('*.json'):
        shutil.copy2(f,OUT/'configs'/f.name)
        assert sha(f)==sha(OUT/'configs'/f.name)
    jobs=[]
    for j in full:
        item=copy.deepcopy(j)
        c=item['command']
        assert c[0]==str(R/'.conda/bin/python')
        assert c[c.index('--n_repeats')+1]=='5'
        assert c[c.index('--n_trials')+1]=='1'
        assert c[c.index('--seed')+1]=='42'
        item['tag']='WAXEXHAUST_'+j['name']+'_S42'
        config=OUT/'configs'/(j['name']+'.json')
        assert config.is_file(),config
        assert sha(config)==sha(Path(c[c.index('--fixed_hparams')+1]))
        for k,v in [('--task',TASK),('--exp_id',j['name']),('--run_tag',item['tag']),
                    ('--repeat_manifest',DATA/'scenarios.csv'),('--fixed_hparams',config)]:
            setarg(c,k,v)
        assert Path(c[c.index('--path')+1]).is_dir()
        jobs.append(item)
    (OUT/'queue.json').write_text(json.dumps(jobs,indent=2))
    runner=script.replace("TASK = 'binary_wax_normal_full_20261019'",
                          "TASK = 'binary_wax_normal_exhaustive_20261020'")
    anchor='    paths = [MANIFEST]\n'
    assert runner.count(anchor)==1
    addition="    result.update({str(path.relative_to(OUT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in (OUT/'configs').glob('*.json')})\n"
    runner=runner.replace(anchor,addition+anchor)
    runner_path=OUT/'launch_wax_normal_exhaustive_20261020.py'
    runner_path.write_text(runner)
    import pandas as pd
    hashes={str(p.relative_to(OUT)):sha(p) for p in (OUT/'training_code/src/otitenet').rglob('*.py')}
    hashes.update({str(p.relative_to(OUT)):sha(p) for p in (OUT/'configs').glob('*.json')})
    paths=[DATA/'scenarios.csv']
    paths.extend(Path(p)/'infos.csv' for p in pd.read_csv(DATA/'scenarios.csv').dataset_path)
    for p in paths:hashes[str(p.relative_to(R))]=sha(p)
    (OUT/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
    (OUT/'status.json').write_text(json.dumps({'state':'prepared','jobs':1710,'fits':8550},indent=2))
    metadata={'task':TASK,'state':'prepared','jobs':1710,'repeats':5,'fits':8550,
      'classes':['Normal','NotNormal'],'wax_mapping':'Normal','tube_mapping':'NotNormal',
      'training_code':str(OUT/'training_code'),'frozen_from':str(OLD/'training_code'),
      'input_manifest':str(DATA/'scenarios.csv'),'source_queue':str(OLD/'queue.REFERENCE_full_1710.json'),
      'selection':'mean validation MCC over five fixed repeats; never test MCC',
      'winner_wax_mcc':0.7386437654495239,'winner_fourclass_mcc':0.6897771716117859,
      'winner_wax_config':'C02_support_any_fgsm_inverse_triplet_P0p5',
      'winner_fourclass_config':'Rank07_C02_support_any_fgsm_inverse_triplet_P0p5',
      'checkpoints':'retain top five valid MCC and top five validation Brier per arm/support'}
    (OUT/'experiment.json').write_text(json.dumps(metadata,indent=2))
    print('PREPARED',TASK,'JOBS',len(jobs),'FITS',len(jobs)*5,'HASHES',len(hashes),flush=True)

if __name__=='__main__':main()
