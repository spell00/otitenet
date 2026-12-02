import os,sys,time,subprocess,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'convergence/arcface2'
out.mkdir(parents=True,exist_ok=True)
log=out/'queue.log'
jobs=[(v,s) for s in ('0p0','0p8') for v in ('AF','AF_IT','AF_FGSM','AF_IT_FGSM')]
def event(s):
    line=time.strftime('%Y-%m-%dT%H:%M:%S%z')+' '+s
    print(line,flush=True)
    with log.open('a') as f:f.write(line+'\n')
def free():
    # VM1_BASELINE_GUARD: allow dormant old contexts, not an active baseline.
    if subprocess.run(['pgrep','-f','^/home/simon/otitenet/.conda/bin/python -u /home/simon/otitenet/scripts/paper/run_resnet18_ce224_baseline_20261127.py$'],stdout=subprocess.DEVNULL).returncode==0:return set()
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(i) for i,m,u in (r.split(',') for r in rows.splitlines()) if int(m)<7000 and int(u)<10}
def waitgpu():
    event('WAIT_IDLE_GPU')
    while True:
        a=free()
        if a:
            time.sleep(30)
            b=a&free()
            if b:return min(b)
        time.sleep(60)
def done(v,s):
    return all((out/v/f'{s}_fold{i:02}.csv').is_file() and (out/v/f'{s}_fold{i:02}.pt').is_file() for i in range(1,11))
(out/'plan.json').write_text(json.dumps(dict(jobs=[dict(variant=v,support=s,folds=10) for v,s in jobs],depth=2,scale=30,margin=.5,epochs=100,patience=20,batch_size=32,selection='validation MCC; negative validation log loss tie-break',inference='margin-free cosine softmax',checkpoint='best per fold; incomplete fold restarts'),indent=2))
event('QUEUE_START 8 configs x 10 folds')
fail=[]
for i,(v,s) in enumerate(jobs,1):
    if done(v,s):
        event('SKIP_COMPLETE '+v+' '+s);continue
    gpu=waitgpu()
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    cmd=[str(root/'env/bin/python'),'-u',str(root/'convergence/arcface2_factorial_20261127.py'),v,s]
    event(f'RUN {i}/8 GPU={gpu} {v} {s}')
    with (out/f'{v}_{s}.log').open('a') as f:
        f.write('COMMAND '+repr(cmd)+'\n');f.flush()
        p=subprocess.run(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode or not done(v,s):
        event(f'FAILED {v} {s} code={p.returncode}')
        fail.append((v,s))
    else:event('DONE '+v+' '+s)
event('QUEUE_FINISHED failed='+json.dumps(fail))
sys.exit(bool(fail))
