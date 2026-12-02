#!/usr/bin/env python3
"""Read-only v81 factorial prediction audit. No patient records are emitted."""
import argparse, csv, glob, hashlib, json, math
from pathlib import Path
from collections import Counter
def read_csv(p):
    with p.open(newline="") as f: return list(csv.DictReader(f))
def metrics(rows, native):
    assert len(rows)==243, f"expected 243, found {len(rows)}"
    assert len({r["name"] for r in rows})==243, "duplicate images"
    assert Counter(r["label"] for r in rows)=={"Normal":215,"NotNormal":28}
    assert len({int(r["fold"]) for r in rows})==10
    scores=[float(r["probs_NotNormal"] if native else r["score"]) for r in rows]
    ys=[r["label"]=="NotNormal" for r in rows]
    preds=[r["pred"]=="NotNormal" for r in rows] if native else [s>=.5 for s in scores]
    c=Counter(zip(ys,preds))
    tn,fp,fn,tp=(c[k] for k in [(False,False),(False,True),(True,False),(True,True)])
    den=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    pos=[s for s,y in zip(scores,ys) if y]; neg=[s for s,y in zip(scores,ys) if not y]
    auc=sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
    return {"mcc":(tp*tn-fp*fn)/den if den else 0., "auc":auc, "confusion":[[tn,fp],[fn,tp]],"brier":sum((s-y)**2 for s,y in zip(scores,ys))/len(ys)}
def run(root, spec):
    native=spec["format"]=="pooled_csv"
    if native:
        files=[root/spec["path"]/f"pooled_{g}_predictions.csv" for g in ("valid","test")]
        parts=dict(zip(("valid","test"),map(read_csv,files)))
    else:
        files=[Path(p) for p in sorted(glob.glob(str(root/spec["path"])))]
        assert len(files)==10, f"expected 10 CSV files, found {len(files)}"
        rows=[r for p in files for r in read_csv(p)]
        parts={g:[r for r in rows if r["group"]==g] for g in ("valid","test")}
    assert {r["name"]:r["label"] for r in parts["valid"]}=={r["name"]:r["label"] for r in parts["test"]}, "cohort mismatch"
    m={g:metrics(rows,native) for g,rows in parts.items()}
    vals=[m[g][k] for g in ("valid","test") for k in ("mcc","auc")]
    return {"metrics":m,"values":vals,"expected":spec["expected"],"max_delta":max(abs(a-b) for a,b in zip(vals,spec["expected"])), "sha256":{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,required=True);a.add_argument("--manifest",type=Path,default=Path(__file__).with_name("v81_manifest.json"));a.add_argument("--out",type=Path,required=True)
    args=a.parse_args();root=args.root.resolve();manifest=json.loads(args.manifest.read_text())
    result={}
    for spec in manifest["experiments"]:
        try:
            r=run(root,spec);r["status"]="match" if r["max_delta"]<=manifest["tolerance"] else "mismatch"
        except (AssertionError,OSError,KeyError,ValueError) as e:r={"status":"unverified","error":str(e)}
        result[spec["id"]]=r
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(dict(Counter(r["status"] for r in result.values())))
    for k,r in result.items():
        if r["status"]!="match":print(k,r.get("max_delta",r.get("error")))
    return int(any(r["status"]!="match" for r in result.values()))
if __name__=="__main__":raise SystemExit(main())

