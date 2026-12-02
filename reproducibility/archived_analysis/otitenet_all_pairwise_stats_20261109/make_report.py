# coding: latin-1

import csv,json,html,zipfile
from pathlib import Path
from collections import Counter
R=Path("/home/simon/otitenet")
D=R/"paper_outputs/otitenet_all_pairwise_stats_20261109"
P=R/"paper_outputs/otitenet_siamese_support_cv10_optuna10_20261105/binary"
rows=list(csv.DictReader(open(D/"all_pairwise_tests.csv")))
models=list(csv.DictReader(open(D/"all_model_scores.csv")))
config={}
for support in [0,2,10,25,50]:
    tag={0:"0p0",2:"0p02",10:"0p1",25:"0p25",50:"0p5"}[support]
    study=json.load(open(P/tag/"study_config.json"))
    config[support]=(study["fixed_objective"],study["fixed_domain_loss"],study["selected_previous_model"])
def architecture(name):
    if name.startswith("OLD_"):
        return ("CNN (vanilla)" if "_CNN_vanilla_" in name else 
                "CNN (FGSM+inverseTriplet)" if "_CNN_enhanced_" in name else
                "ArcFace (vanilla)" if "_ArcFace_vanilla_" in name else "ArcFace (FGSM+inverseTriplet)")
    if name.startswith("CV10_CNN"):return "CNN hinge + FGSM + inverseTriplet"
    if name.startswith("CV10_ArcFace_fixed2"):return "ArcFace fixed trial08 (FGSM + inverseTriplet)"
    if name.startswith("CV10_ArcFace_opt_"):
        s=int(name.rsplit("_",1)[1])
        objective,dloss,winner=config[s]
        return objective+" + "+dloss+" (selected at "+str(s)+"%)"
    return name
def kind(r):
    a,b=r["model_a"],r["model_b"]
    sa,sb=int(r["support_a"]),int(r["support_b"])
    if sa==sb:
        return "Comparaison d'architectures au meme support"
    if r["protocol"]=="historical5":
        return "Meme architecture et recette, supports differents"
    if a.startswith("CV10_CNN") and b.startswith("CV10_CNN"):
        return "CNN renforce, supports differents, hyperparametres reoptimises"
    if "fixed2" in a and "fixed2" in b:return "ArcFace, hyperparametres fixes, supports differents"
    if "_opt_2" in a and "_fixed2_" in b:return "ArcFace, hyperparametres fixes depuis 2%, supports differents"
    if "_opt_" in a and "_opt_" in b:
        pa,pb=config[sa],config[sb]
        if pa[:2]==pb[:2]:
            return "Meme recette siamoise, mais hyperparametres reoptimises"
        return "Pipeline siamois selectionne separement, recettes DIFFERENTES"
    return "Autre comparaison"
for row in rows:
    row["architecture_a"]=architecture(row["model_a"])
    row["architecture_b"]=architecture(row["model_b"])
    row["comparability"]=kind(row)
    row["p<0.05"]=int(float(row["p_perm_two_sided"])<.05)
    row["p_holm_protocol<0.05"]=int(float(row["p_holm_within_protocol"])<.05)
    row["p_holm_global<0.05"]=int(float(row["p_holm_all"])<.05)
for m in models:
    m["architecture_exacte"]=architecture(m["name"])
    m["evidence_grade"]="PROVISIONAL" if m["status"]!="complete" else "complete"
with open(D/"all_pairwise_tests_annotated.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with open(D/"all_model_scores_annotated.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(models[0]));w.writeheader();w.writerows(models)
with open(D/"analysis_summary.json","w") as f:
    json.dump(dict(n_models=len(models),n_contrasts=len(rows),protocol_counts=dict(Counter(r["protocol"] for r in rows)),
                   raw_significant=sum(r["p<0.05"] for r in rows),
                   holm_protocol_significant=sum(r["p_holm_protocol<0.05"] for r in rows),
                   holm_global_significant=sum(r["p_holm_global<0.05"] for r in rows),
                   cohort_counts={"historical5":"91 patients, 230 pooled test predictions across 5 repeats", "cv10":"138 patients, 243 unique test images"},
                   major_limitation="data used repeatedly for exploratory comparisons; no independent confirmation; some cross-support selected siamese recipes differ"),
              f,indent=2)
def esc(x):return html.escape(str(x))
def f(x,n=3):
    try:return f"{float(x):.{n}f}"
    except:return esc(x)
header="""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OtiteNet | Comparaisons exhaustives</title>
<style>
:root{font-family:Inter,'Segoe UI',Arial,sans-serif;color:#183149;background:#f4f7fb}body{max-width:1540px;margin:30px auto;padding:0 24px}header{background:linear-gradient(110deg,#123252,#2778a0);color:white;border-radius:18px;padding:28px 34px}h1{margin:0 0 10px;font-size:29px}h2{color:#183149;margin-top:30px}h3{margin:18px 0 8px}p{line-height:1.6}strong{font-weight:700}.summary{display:flex;flex-wrap:wrap;gap:16px;margin:22px 0}.card{background:white;border-radius:14px;padding:20px 23px;box-shadow:0 2px 16px #2c455a14;min-width:130px}.num{font-weight:800;font-size:25px;color:#18649a}.box{background:#fff;border-radius:14px;padding:20px;margin:15px 0;box-shadow:0 2px 14px #2c455a10;overflow:auto}.caution{border-left:5px solid #dd922f;background:#fff8ec;padding:13px 18px;border-radius:8px;margin:18px 0}table{width:100%;border-collapse:collapse;background:white;font-size:12px}th{background:#183c5e;color:white;padding:11px 9px;text-align:left;position:sticky;top:0;cursor:pointer}td{padding:9px;border-bottom:1px solid #e5eaf0}tbody tr:nth-child(even){background:#f7f9fc}tbody tr:hover{background:#edf6ff}.sig{color:#126d47;font-weight:700}.pill{border-radius:7px;padding:4px 7px;background:#e5f3ff;color:#20577b;font-size:11px}.meta{color:#58718b}.controls{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}input,select{padding:10px;border:1px solid #b8cbd9;border-radius:8px;font-size:13px}input{min-width:260px}
</style></head><body>"""
nraw=sum(x["p<0.05"] for x in rows);nholm=sum(x["p_holm_global<0.05"] for x in rows)
body=header+f"""<header><h1>OtiteNet : toutes les comparaisons pertinentes</h1><div>Analyse exploratoire du 9 novembre 2026. MCC en test, bootstrap par patient, permutations appariées, correction de Holm.</div></header>
<div class="summary"><div class="card"><div class="num">{len(models)}</div>configurations</div><div class="card"><div class="num">{len(rows)}</div>comparaisons</div><div class="card"><div class="num">{nraw}</div>p &lt; 0,05</div><div class="card"><div class="num">{nholm}</div>p Holm global &lt; 0,05</div></div>
<div class="caution"><strong>Interprétation :</strong> les 47 comparaisons ont été déterminées par un protocole systématique exploratoire. Certaines différences de support concernent un <em>pipeline</em> siamois sélectionné séparément et non une architecture fixe : les architectures Triplet sont retenues à 25 % et 50 % des supports. Les résultats historiques (5 répétitions, 91 patients) et actuels (CV10, 138 patients) restent séparés. L'exploration extensive et la sélection antérieure sur validation/test limitent les conclusions confirmatoires.</div>
<h2>Les comparaisons significatives après correction de Holm globale</h2><div class="box"><table><thead><tr><th>A</th><th>B</th><th>” MCC (bA)</th><th>IC95 %</th><th>p brute</th><th>p Holm globale</th><th>Remarque</th></tr></thead><tbody>"""
for x in rows:
    if x["p_holm_global<0.05"]:
        body+=f"<tr><td>{esc(x['architecture_a'])} à {x['support_a']}%</td><td>{esc(x['architecture_b'])} à {x['support_b']}%</td><td>{f(x['delta_mcc_b_minus_a'])}</td><td>[{f(x['ci95_lower'])}; {f(x['ci95_upper'])}]</td><td>{f(x['p_perm_two_sided'],5)}</td><td class='sig'>{f(x['p_holm_all'],5)}&</td><td>{esc(x['comparability'])}</td></tr>"
body+="</tbody></table></div><h2>Table complète : 47 comparaisons</h2>"
body+="""<div class="box"><div class="controls"><input id="search" placeholder="Filtrer : nom, support, catégorie..." oninput="filterRows()"><select id="protocol" onchange="filterRows()"><option value="">Tous protocoles</option><option value="cv10">CV10</option><option value="historical5">Historique 5 répétitions</option></select><select id="signif" onchange="filterRows()"><option value="">Toutes les p-values</option><option value="raw">p brute &lt; 0,05</option><option value="protocol">p Holm protocole &lt; 0,05</option><option value="global">p Holm globale &lt; 0,05</option></select></div><table id="all"><thead><tr><th>#</th><th>Protocole</th><th>Modèle A</th><th>Modèle B</th><th?” MCC</th><th>IC95 %</th><th>p brute</th><th>Holm protocole</th><th>Holm globale</th><th>Bootstrap B &gt; A</th><th>Comparabilité</th></tr></thead><tbody>"""
for i,x in enumerate(rows,1):
    star=" " if x["p_holm_global<0.05"] else ""
    cls="sig" if x["p_holm_global<0.05"] else ""
    body+=f"""<tr data-protocol="{x['protocol']}" data-raw="{x['p<0.05']}" data-protocolsig="{x['p_holm_protocol<0.05']}" data-global="{x['p_holm_global<0.05']}"><td>{i}</td><td>{esc(x['protocol'])}</td><td>{esc(x['architecture_a'])} @ {x['support_a']} %</td><td>{esc(x['architecture_b'])} @ {x['support_b']} %</td><td>{f(x['delta_mcc_b_minus_a'])}</td><td>[{f(x['ci95_lower'])}; {f(x['ci95_upper'])}]</td><td>{f(x['p_perm_two_sided'],4)}</td><td>{f(x['p_holm_within_protocol'],4)}</td><td class="{cls}">{f(x['p_holm_all'],4)}{star}</td><td>{f(100*float(x['bootstrap_fraction_positive']),1)} %</td><td>{esc(x['comparability'])}</td></tr>"""
body+="""</tbody></table></div><h2>Toutes les performances enregistrées</h2><div class="box"><table><thead><tr><th>Modèle</th><th>Protocole</th><th>Support</th><th>MCC validation</th><th>MCC test</th><th>Statut</th></tr></thead><tbody>"""
for x in sorted(models,key=lambda y:(y["protocol"],int(y["support"]),y["architecture_exacte"])):
    body+=f"<tr><td>{esc(x['architecture_exacte'])}</td><td>{esc(x['protocol'])}</td><td>{x['support']} %</td><td>{f(x['validation_mcc'])}</td><td>{f(x['test_mcc'])}</td><td>{esc(x['status'])}</td></tr>"
body+="""</tbody></table></div><h2>Méthodes</h2><div class="box"><p>Bootstrap percentile à 95 % apparié au niveau du patient : 15 000 rééchantillonnages, échantillonnage des patients avec remise et conservation de toutes leurs images. Test de permutation apparié au niveau du patient : 20 000 permutations Monte Carlo, échange des résultats A/B ensemble pour toutes les observations du patient. Test bilatéral sur#” MCC. Pour les anciens résultats, le score est la moyenne des MCC de cinq répétitions; pour CV10, il s'agit du MCC pooled sur 243 images. Holm est calculé sur les 47 tests et séparément au sein de chaque protocole. Les IC percentile affichés sont individuels, non simultanés. Les deux critères de significativité peuvent donc parfois différer.</p></div>
<script>
function filterRows(){let q=document.getElementById('search').value.toLowerCase(),p=document.getElementById('protocol').value,s=document.getElementById('signif').value;document.querySelectorAll('#all tbody tr').forEach(r=>{let ok=(!q||r.textContent.toLowerCase().includes(q))&&(!p||r.dataset.protocol===p)&&(!s||(s==='raw'?r.dataset.raw==='1':s==='protocol'?r.dataset.protocolsig==='1':r.dataset.global==='1'));r.style.display=ok?'':'none';});}
</script></body></html>"""
(D/"OtiteNet_all_pairwise_report.html").write_text(body)
with zipfile.ZipFile(D/"OtiteNet_all_pairwise_20261109.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
 for p in ["OtiteNet_all_pairwise_report.html","all_pairwise_tests_annotated.csv","all_model_scores_annotated.csv","analysis_summary.json","analyze_all.py"]:
    z.write(D/p,p)
print("OUTPUT",len(rows),"rows",len(models),"models",nholm,"globally significant")
for f in D.glob("*"):print(f.name,f.stat().st_size)
