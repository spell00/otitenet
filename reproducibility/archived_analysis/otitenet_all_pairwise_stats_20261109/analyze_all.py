
import csv, json, math, itertools, time
from pathlib import Path
import numpy as np
from sklearn.metrics import matthews_corrcoef
R=Path("/home/simon/otitenet")
P=R/"paper_outputs"
D=P/"otitenet_all_pairwise_stats_20261109"
D.mkdir(exist_ok=True)
Q=R/"logs/progresses/patient-v2-full-20260916/csv"
rng=np.random.default_rng(20261109)
MODELS={}
def rec(name, protocol, family, variant, support, rows, val_mcc=None, status="complete", detail=""):
    keyed={}
    for repeat,imagename,patient,label,pred in rows:
        key=(int(repeat),str(imagename))
        assert key not in keyed,(name,key)
        keyed[key]=(str(patient),int(label=="NotNormal"),int(pred=="NotNormal"))
    MODELS[name]=dict(protocol=protocol,family=family,variant=variant,support=int(support),rows=keyed,valid_mcc=val_mcc,status=status,detail=detail)
def old_model(architecture,support):
    code=architecture+"_P"+support
    paths=[p for p in Q.glob("*repeat_progress.csv") if ("_"+code+"_S42_") in p.name]
    assert len(paths)==1,(code,paths)
    done=[r for r in csv.DictReader(open(paths[0])) if r["event"]=="repeat_completed"]
    assert len(done)==5,(code,len(done))
    records=[]
    for i,r in enumerate(done):
        base=R/r["run_dir"]
        predpaths=[p for p in (base/"test_predictions.csv",base/"cnn_transfer/test_predictions.csv") if p.exists()]
        assert len(predpaths)==1,(code,predpaths)
        ids={x["name"]:x["subject_id"] for x in csv.DictReader(open(R/"data/patient_inductive_v2"/("patient_inductive_v2_r%d_cv1_train%s_seed%d"%(i+1,support,42+i))/"infos.csv")) if x["dataset"]=="inference" and x["group"]=="test"}
        pred=list(csv.DictReader(open(predpaths[0])))
        assert set(x["name"] for x in pred)==set(ids)
        for x in pred:
            records.append((i,x["name"],ids[x["name"]],x.get("label",x.get("true_label")),x.get("pred",x.get("pred_label"))))
    return records, float(np.mean([float(x["repeat_score"]) for x in done]))
for architecture, family, variant in [
    ("C02_cnn_ce_vanilla","CNN","vanilla"),
    ("C02_cnn_hinge_fgsm_inverse_triplet","CNN","enhanced"),
    ("C02_arcface_vanilla","ArcFace","vanilla"),
    ("C02_arcface_fgsm_inverse_triplet","ArcFace","enhanced")
]:
    for supp in ("0p0","0p1","0p5"):
        rows,vm=old_model(architecture,supp)
        rec("OLD_"+family+"_"+variant+"_"+supp,"historical5",family,variant,{"0p0":0,"0p1":10,"0p5":50}[supp],rows,vm,detail=architecture)
patientids={r["name"]:r["subject_id"] for r in csv.DictReader(open(R/"data/otitenet_v2_hpo_cv10_stratified_20261103/binary/support_0p8/fold01/infos.csv")) if r["dataset"]=="inference"}
def new_model(name, relpath, family, variant, support, validation=None, status="complete",detail=""):
    preds=list(csv.DictReader(open(P/relpath)))
    rows=[(0,r["name"],patientids[r["name"]],r["label"],r["pred"]) for r in preds]
    rec(name,"cv10",family,variant,support,rows,validation,status,detail)
new_model("CV10_CNN_enhanced_0","otitenet_cnn_zero_cv10_corrected153_20261104/binary/0p0/trial04_pooled_test_predictions.csv","CNN","enhanced",0,.6670576159452641,detail="best-of-first10 trial04")
new_model("CV10_CNN_enhanced_80","otitenet_cnn_cv10_corrected153_20261104/binary/0p8/trial04_pooled_test_predictions.csv","CNN","enhanced",80,.708967372145064,detail="best-of-first10 trial04")
for sup,tag,trial,vm in [
    (0,"0p0",7,.81232804762718),
    (2,"0p02",8,.850442686664331),
    (10,"0p1",6,.8278288444488305),
    (25,"0p25",6,.8309268336644108)
]:
    new_model("CV10_ArcFace_opt_"+str(sup),"otitenet_siamese_support_cv10_optuna10_20261105/binary/%s/%s_pooled_test_predictions.csv"%(tag,"winner" if sup in (0,2,10,25) else "trial%02d"%trial),"ArcFace","optimized_independently",sup,vm,detail="Optuna 10 best validation")
# use best trial for 50 (7 completed), and mark provisional
pr=P/"otitenet_siamese_support_cv10_optuna10_20261105/binary/0p5/trial04_pooled_test_predictions.csv"
if pr.exists():new_model("CV10_ArcFace_opt_50","otitenet_siamese_support_cv10_optuna10_20261105/binary/0p5/trial04_pooled_test_predictions.csv","ArcFace","optimized_independently",50,.8048702998140245,status="provisional",detail="7 of 10 Optuna trials")
for sup,tag,vm in [(50,"0p5",.7578073089700996),(80,"0p8",.7923902845539198)]:
    new_model("CV10_ArcFace_fixed2_"+str(sup),"otitenet_fixed2pct_trial08_transfer_cv10_20261109/binary/%s/pooled_test_predictions.csv"%tag,"ArcFace","fixed_hyperparams_trial08_2pct",sup,vm,detail="hyperparams fixed at 2 percent")
# 2 pct is also identical fixed source and has no separate model duplication
NBOOT=15000
NPERM=20000
def mmcc(x):
    tn,fp,fn,tp=[x[...,i].astype(float) for i in range(4)]
    den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return np.divide(tp*tn-fp*fn,den,out=np.zeros_like(den),where=den!=0)
def cont(y,p):
    return np.array([y==0 and p==0,y==0 and p==1,y==1 and p==0,y==1 and p==1],dtype=np.int16)
def difference(first,second):
    aa=MODELS[first];bb=MODELS[second]
    assert aa["protocol"]==bb["protocol"]
    assert set(aa["rows"])==set(bb["rows"]),(first,second,len(set(aa["rows"])^set(bb["rows"])))
    grp=sorted({v[0] for v in aa["rows"].values()});gmap={g:i for i,g in enumerate(grp)}
    reps=5 if aa["protocol"]=="historical5" else 1
    ac=np.zeros((len(grp),reps,4),dtype=np.int16)
    bc=np.zeros_like(ac)
    wins=losses=0
    for (fold,im), (patient,y,a) in aa["rows"].items():
        pb,yb,b=bb["rows"][(fold,im)]
        assert (patient,y)==(pb,yb)
        ac[gmap[patient],fold if reps==5 else 0]+=cont(y,a)
        bc[gmap[patient],fold if reps==5 else 0]+=cont(y,b)
        if a!=y and b==y:wins+=1
        if a==y and b!=y:losses+=1
    obs=float(np.mean(mmcc(bc.sum(axis=0))-mmcc(ac.sum(axis=0))))
    boots=[];perms=[]
    for i in range(0,max(NBOOT,NPERM),1000):
        n=min(1000,max(NBOOT,NPERM)-i)
        if i<NBOOT:
            ni=min(n,NBOOT-i)
            ix=rng.integers(0,len(grp),size=(ni,len(grp)))
            boots.append(np.mean(mmcc(bc[ix].sum(axis=1))-mmcc(ac[ix].sum(axis=1)),axis=1))
        if i<NPERM:
            ni=min(n,NPERM-i)
            flip=rng.integers(0,2,size=(ni,len(grp)),dtype=np.int8).astype(bool)
            x=np.where(flip[:,:,None,None],bc[None],ac[None]).sum(axis=1)
            y=np.where(flip[:,:,None,None],ac[None],bc[None]).sum(axis=1)
            perms.append(np.mean(mmcc(y)-mmcc(x),axis=1))
    bs=np.concatenate(boots);null=np.concatenate(perms)
    ci=np.quantile(bs,[.025,.975])
    p=(np.count_nonzero(np.abs(null)>=abs(obs)-1e-12)+1)/(len(null)+1)
    return {"model_a":first,"model_b":second,"protocol":aa["protocol"],"support_a":aa["support"],"support_b":bb["support"],"family_a":aa["family"],"family_b":bb["family"],"variant_a":aa["variant"],"variant_b":bb["variant"],"status_a":aa["status"],"status_b":bb["status"],"mcc_test_a":float(np.mean(mmcc(ac.sum(axis=0)))),"mcc_test_b":float(np.mean(mmcc(bc.sum(axis=0)))),"delta_mcc_b_minus_a":obs,"ci95_lower":float(ci[0]),"ci95_upper":float(ci[1]),"bootstrap_fraction_positive":float(np.mean(bs>0)),"p_perm_two_sided":float(p),"n_patients":len(grp),"n_predictions":len(aa["rows"]),"wins_b":wins,"losses_b":losses,"ci_excludes_zero":bool(ci[0]>0 or ci[1]<0)}
comparisons=[]
for protocol in ["historical5","cv10"]:
    models=[name for name,d in MODELS.items() if d["protocol"]==protocol]
    for a,b in itertools.combinations(models,2):
        x,y=MODELS[a],MODELS[b]
        same_support=x["support"]==y["support"]
        same_family=x["family"]==y["family"] and x["variant"]==y["variant"]
        # Comparing separately tuned ArcFace at different supports, and fixed2 source vs fixed2 transfer:
        same_concept=x["family"]=="ArcFace" and y["family"]=="ArcFace" and x["protocol"]=="cv10" and (
            (x["variant"]=="optimized_independently" and y["variant"]=="optimized_independently")
            or (x["variant"]=="fixed_hyperparams_trial08_2pct" and y["variant"]=="fixed_hyperparams_trial08_2pct")
            or (x["support"]==2 and x["variant"]=="optimized_independently" and y["variant"]=="fixed_hyperparams_trial08_2pct")
        )
        if same_support:
            # same support, different architectures or vanilla/enhanced; no redundant model clones
            if x["family"]==y["family"] and x["variant"]==y["variant"]:continue
            ctype="same_support"
        elif same_family or same_concept:ctype="support_difference"
        else:continue
        try:
            row=difference(a,b);row["comparison_type"]=ctype
            comparisons.append(row)
            print("RESULT",len(comparisons),a,"vs",b,"delta",round(row["delta_mcc_b_minus_a"],3),"CI",list(map(lambda z:round(z,3),(row["ci95_lower"],row["ci95_upper"]))),"p",round(row["p_perm_two_sided"],4),flush=True)
        except AssertionError as e:
            print("SKIP_MISMATCH",a,b,str(e),flush=True)
# Holm across all prespecified pairwise contrasts, and separately by protocol.
def adjust_holm(rows,col,sort_name):
    vals=sorted(enumerate(rows),key=lambda x:x[1]["p_perm_two_sided"])
    m=len(vals);maxv=0
    for rank,(original,row) in enumerate(vals):
        raw=(m-rank)*row["p_perm_two_sided"]
        maxv=min(1,max(maxv,raw));row[col]=float(maxv)
for protocol in ["historical5","cv10"]:
    adjust_holm([x for x in comparisons if x["protocol"]==protocol],"p_holm_within_protocol",protocol)
adjust_holm(comparisons,"p_holm_all","global")
def savecsv(p,rows):
    if not rows:return
    with open(p,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
modelstats=[]
for name,z in MODELS.items():
    groups={}
    for (f,i),(patient,y,p) in z["rows"].items():
        groups.setdefault(f,[]).append((y,p))
    score=float(np.mean([matthews_corrcoef([y for y,p in q],[p for y,p in q]) for q in groups.values()]))
    modelstats.append(dict(name=name,protocol=z["protocol"],support=z["support"],family=z["family"],variant=z["variant"],validation_mcc=z["valid_mcc"],test_mcc=score,status=z["status"],n_predictions=len(z["rows"]),details=z["detail"]))
savecsv(D/"all_pairwise_tests.csv",comparisons)
savecsv(D/"all_model_scores.csv",modelstats)
with open(D/"all_pairwise_tests.json","w") as fh:json.dump(comparisons,fh,indent=2)
print("SUMMARY_MODELS",len(MODELS),"COMPARISONS",len(comparisons),"SIGNIFICANT_RAW",sum(x["p_perm_two_sided"]<.05 for x in comparisons),"SIGNIFICANT_HOLM_ALL",sum(x["p_holm_all"]<.05 for x in comparisons),flush=True)
for x in comparisons:
    if x["p_perm_two_sided"]<.05 or x["p_holm_all"]<.05:
        print("SIGNIFICANT",x["model_a"],x["model_b"],"delta",round(x["delta_mcc_b_minus_a"],4),"CI",round(x["ci95_lower"],4),round(x["ci95_upper"],4),"p",round(x["p_perm_two_sided"],5),"holm",round(x["p_holm_all"],5),flush=True)
