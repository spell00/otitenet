#!/usr/bin/env python3
"""Regenerate selected-model aggregate data and plots (not original artwork)."""
import argparse, csv, glob, json, math
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def measures(y, p):
    c=Counter(zip(y,p)); tn,fp,fn,tp=(c[k] for k in [(False,False),(False,True),(True,False),(True,True)])
    den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(mcc=(tp*tn-fp*fn)/den if den else 0.,accuracy=(tp+tn)/len(y) if y else None,sensitivity=tp/(tp+fn) if tp+fn else None,specificity=tn/(tn+fp) if tn+fp else None,confusion=[[tn,fp],[fn,tp]])

def load(root, spec):
    native=spec['format']=='pooled_csv'
    if native:
        parts={g:list(csv.DictReader((root/spec['path']/f'pooled_{g}_predictions.csv').open())) for g in ('valid','test')}
    else:
        rows=[r for f in sorted(glob.glob(str(root/spec['path']))) for r in csv.DictReader(open(f))]
        parts={g:[r for r in rows if r['group']==g] for g in ('valid','test')}
    result={}
    for g,rows in parts.items():
        assert len(rows)==243 and len({r['name'] for r in rows})==243
        y=[r['label']=='NotNormal' for r in rows]; assert sum(y)==28
        scores=[float(r['probs_NotNormal'] if native else r['score']) for r in rows]
        pred=[r['pred']=='NotNormal' for r in rows] if native else [s>=.5 for s in scores]
        result[g]=(y,scores,pred)
    return result

def threshold(y,s,t):return measures(y,[v>=t for v in s])

def draw_confusions(models,out,operating=False):
    fig,axs=plt.subplots(2,2,figsize=(7,6))
    for i,(name,data,cut) in enumerate(models):
        for j,(g,(y,s,p)) in enumerate(data.items()):
            a=axs[i,j]; m=threshold(y,s,cut) if operating else measures(y,p); c=m['confusion']; a.imshow(c,cmap='Blues',vmin=0,vmax=215)
            for r in range(2):
                for k in range(2):a.text(k,r,str(c[r][k]),ha='center',va='center',color='white' if c[r][k]>110 else 'black')
            a.set(xticks=[0,1],yticks=[0,1],xticklabels=['Normal','NotNormal'],yticklabels=['Normal','NotNormal'],title=f'{name}\n{g}, MCC {m["mcc"]:.3f}',xlabel='Predicted',ylabel='Observed')
    fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)

def curves(y,s):
    return [dict(cutoff=t,**threshold(y,s,t)) for t in sorted(set([i/1000 for i in range(1001)]+[.014264693,.6]))]

def plot_threshold(data,cut,out):
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),sharey=True)
    for a,(g,rows) in zip(axs,data.items()):
        for k in ('mcc','sensitivity','specificity'):a.plot([r['cutoff'] for r in rows],[r[k] for r in rows],label=k)
        a.axvline(cut,ls='--',color='black');a.axhline(.9,ls=':',color='gray');a.set(xlabel='Threshold',title=g);a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--outdir',type=Path,required=True);a=p.parse_args();a.outdir.mkdir(parents=True,exist_ok=True)
    specs={x['id']:x for x in json.loads(Path(__file__).with_name('v81_manifest.json').read_text())['experiments']}
    models=[('ResNet18 0%',load(a.root,specs['resnet18_AF_IT_FGSM_0p0']),.6),('DINOv2-S 80%',load(a.root,specs['dinov2s_CE_IT_FGSM_0p8']),.014264693)]
    result={}
    for name,data,cut in models:
        result[name]={}
        for g,(y,s,pred) in data.items():
            result[name][g]={'default':measures(y,pred),'operating_point':threshold(y,s,cut),'cutoff':cut,'brier':sum((v-t)**2 for v,t in zip(s,y))/len(y)}
    draw_confusions(models,a.outdir/'figure4_recomputed.png');draw_confusions(models,a.outdir/'figureS6_recomputed.png',True)
    for name,data,cut in models:
        c={g:curves(y,s) for g,(y,s,p) in data.items()}
        plot_threshold(c,cut,a.outdir/('figureS8_thresholds_recomputed.png' if name.startswith('ResNet') else 'figureS5_recomputed.png'))
    # Equal-width 10-bin calibration and selective coverage, newly generated, not exact original styling or bin choice.
    data=models[1][1];fig,axs=plt.subplots(1,2,figsize=(8,3.8));fig2,ax2=plt.subplots(1,2,figsize=(9,3.8))
    for i,(g,(y,s,pred)) in enumerate(data.items()):
        bins=[]
        for b in range(10):
            v=[(v,t) for v,t in zip(s,y) if min(9,int(v*10))==b]
            if v:bins.append(dict(n=len(v),mean_score=sum(x[0] for x in v)/len(v),observed=sum(x[1] for x in v)/len(v)))
        result[models[1][0]][g]['calibration_10_bins']=bins
        axs[i].plot([0,1],[0,1],ls=':',color='gray');axs[i].scatter([b['mean_score'] for b in bins],[b['observed'] for b in bins],s=[5+2*b['n'] for b in bins]);axs[i].set(xlabel='Mean probability',ylabel='Observed fraction',title=g,xlim=(0,1),ylim=(0,1))
        sel=[]
        for margin in [j/200 for j in range(101)]:
            keep=[(t,v>=.5) for t,v in zip(y,s) if abs(v-.5)>=margin];m=measures([t for t,p in keep],[p for t,p in keep]);sel.append(dict(margin=margin,coverage=len(keep)/len(y),**m))
        result[models[1][0]][g]['selective_curve']=sel
        for k in ('mcc','accuracy','sensitivity','specificity','coverage'):ax2[i].plot([r['margin'] for r in sel],[r[k] for r in sel],label=k)
        ax2[i].set(xlabel='Exclusion margin',title=g);ax2[i].legend(fontsize=8)
    fig.tight_layout();fig.savefig(a.outdir/'figureS4_recomputed.png',dpi=180);plt.close(fig)
    fig2.tight_layout();fig2.savefig(a.outdir/'figureS3_recomputed.png',dpi=180);plt.close(fig2)
    (a.outdir/'selected_model_aggregates.json').write_text(json.dumps(result,indent=2)+'\n')
    for name in result:
        print(name, {g:{k:v[k] for k in ('default','operating_point','cutoff','brier')} for g,v in result[name].items()})
if __name__=='__main__':main()
