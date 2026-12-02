#!/usr/bin/env python3
"""Launch 1000-cap convergence follow-ups for 35-cap baseline models.
Data and model selection remain unchanged; test is never used for selecting a run.
Each configuration reruns all 10 folds with patience20; complete folds resume.
"""
import json,os,subprocess,time,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
results=root/'sota2026/results'
audit=json.loads((results/'convergence1000_audit.json').read_text())
log=results/'convergence1000_queue.log'
def event(msg):
    s=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+msg
    print(s,flush=True)
    with log.open('a') as f:f.write(s+'\n')
event('START_QUEUE configs='+str(len(audit['eligible_configurations']))+' epochs=1000 patience=20, same 10 splits')
# Wait while the previously launched targeted convergence pilot is still running.
# This avoids sharing one busy GPU among two OtiteNet jobs.
while subprocess.run(['pgrep','-f','^bash sota2026/run_convergence_pilot.sh$'],cwd=root,stdout=subprocess.DEVNULL).returncode==0:
    time.sleep(15)
event('PILOT_CLEAR_BEGIN_LONG_RUNS')
for j,rec in enumerate(audit['eligible_configurations'],start=1):
    arch=rec['arch'];blocks=rec['blocks'];loss=rec['loss'];adv=rec['adv']
    tag=f'{arch}_local80_last{blocks}_{loss}_{adv}_convergence1000_pat20'
    out=results/tag
    fps=list(out.glob('local80_fold??.csv')) if out.exists() else []
    if len(fps)==10 and (out/'summary.json').exists():
        event(f'SKIP_ALREADY_COMPLETE {j}/{len(audit["eligible_configurations"])} '+tag)
        continue
    cmd=[str(root/'env/bin/python'),'-u',str(root/'sota2026/train_convergence_pilot.py'),
       '--arch',arch,'--protocol','local80','--blocks',str(blocks),'--folds','10',
       '--epochs','1000','--patience','20','--batch-size','16','--device','cuda:1',
       '--output-tag','convergence1000_pat20']
    if loss=='inverseTriplet':cmd+=['--inverse-triplet']
    if adv=='FGSM':cmd+=['--fgsm']
    env=os.environ.copy(); env.update({'PYTHONPATH':f'{root}/sota2026/envpkgs:{root}/sota2026/dinov3',
       'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
    event(f'RUN {j}/{len(audit["eligible_configurations"])} {tag} capped_baseline_folds={rec["capped_folds"]} resume_existing={len(fps)}')
    with (results/(tag+'.full.log')).open('a') as fo:
       fo.write('START '+str(cmd)+'\n')
       p=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=fo,stderr=subprocess.STDOUT,
                        cwd=root,env=env)
    if p.returncode!=0:
        event(f'FAILED {tag} code={p.returncode}. QUEUE_STOP')
        sys.exit(p.returncode)
    assert len(list(out.glob('local80_fold??.csv')))==10 and (out/'summary.json').exists(),f'Incomplete {tag}'
    event('DONE '+tag)
# Legacy model: same original 100-epoch script, only previously capped fold5 is extended to1000.
legacy=root/'convergence/fgsm/triplet4_convergence1000/0p8_fold05.csv'
if not legacy.exists():
    event('RUN_LEGACY_DINOv2S_4blocks_IT_FGSM_fold5')
    cmd=[str(root/'env/bin/python'),'-u',str(root/'convergence/triplet4_1000_fold5.py'),'4','0p8']
    env=os.environ.copy();env.update({'CUDA_VISIBLE_DEVICES':'1','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'})
    with (results/'legacy_dinov2s_4ITFGSM_fold5_1000.log').open('a') as fo:
        p=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=fo,stderr=subprocess.STDOUT,cwd=root,env=env)
    if p.returncode: event(f'FAILED_LEGACY_CODE_{p.returncode}');sys.exit(p.returncode)
    assert legacy.is_file()
    event('DONE_LEGACY_DINOv2S_4ITFGSM_fold5')
event('ALL_COMPLETE_1000')
