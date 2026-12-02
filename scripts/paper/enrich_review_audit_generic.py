from pathlib import Path
import json,sys,shutil,hashlib
import pandas as pd
r=Path(sys.argv[1]);d=pd.read_csv(r/'predictions_all_target_images.csv')
a=json.load(open(r/'reproduction_audit.json'));idx={(int(x['repeat']),x['name']):x for x in a}
d['archived_reproduction_prediction_match']=[idx.get((int(z.repeat),z.name),{}).get('predicted_class_match','') for z in d.itertuples()]
d['archived_reproduction_max_probability_difference']=[idx.get((int(z.repeat),z.name),{}).get('max_probability_difference','') for z in d.itertuples()]
assert len(d)==1215 and d.groupby('repeat').size().eq(243).all()
classes=[c[len('probs_'):] for c in d if c.startswith('probs_')]
assert d[['probs_'+c for c in classes]].sum(1).sub(1).abs().max()<1e-6
for rep,x in d.groupby('repeat'):
 active=x[x.role.isin(['train','valid','test'])]
 assert not active.groupby('subject_id').role.nunique().gt(1).any(),rep
d.to_csv(r/'predictions_all_target_images.csv',index=False)
for role in ['valid','test']:d[d.role.eq(role)].to_csv(r/('predictions_'+role+'.csv'),index=False)
d.groupby(['repeat','role','true_label','predicted_label']).size().reset_index(name='images').to_csv(r/'class_confusion_by_role.csv',index=False)
models=json.load(open(r/'model_metadata_all_repeats.json'))
for item in models:
 dest=r/'metadata'/('R'+str(item['repeat']));dest.mkdir(parents=True,exist_ok=True);run=Path(item['run'])
 for p in run.iterdir():
  if p.is_file() and p.suffix in ['.json','.csv']:shutil.copy2(p,dest/p.name)
 fixed=Path(item['metadata']['args'].get('fixed_hparams',''))
 if fixed.is_file():shutil.copy2(fixed,dest/'fixed_hyperparameters.json')
sel=json.load(open(r/'selection.json'))
signature={'config':sel['config'],'fraction':sel['fraction'],'family':sel['family'],
 'checkpoints':[{'repeat':x['repeat'],'sha256':x['checkpoint_sha256'],'run':x['run']} for x in models]}
signature['signature_sha256']=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
(r/'model_signature.json').write_text(json.dumps(signature,indent=2))
summary=dict(mode=sel['mode'],selection_status=sel.get('selection_status','table1'),image_repeat_predictions=len(d),
 unique_images=d.name.nunique(),repeats=d.repeat.nunique(),classes=classes,
 archived_probability_comparisons=len(a),probability_differences_over_0p001=sum(x['max_probability_difference']>.001 for x in a),
 changed_recomputed_argmax=sum(not x['predicted_class_match'] for x in a),saved_predictions_preserved=True,
 roles=d.role.value_counts().to_dict(),pdf_count=len(list(r.glob('*/*.pdf'))),
 native_attribution_shapes=d[['attribution_native_height','attribution_native_width']].drop_duplicates().values.tolist()
 if 'attribution_native_height' in d else [])
(r/'review_audit_summary.json').write_text(json.dumps(summary,indent=2))
p=r/'README.md';s=p.read_text()
if '## Reproduction audit' not in s:
 s+='\n## Reproduction audit\n\n'
 s+=f"Compared {len(a)} archived held-out predictions: {summary['probability_differences_over_0p001']} have a probability difference above 0.001 on recomputation and {summary['changed_recomputed_argmax']} have a changed recomputed argmax. Saved probabilities and decisions are preserved. The columns and full audit identify these cases; no cause is assumed.\n"
 s+=f"Native attribution spatial grids: {summary['native_attribution_shapes']}. Maps are interpolated to 64x64 for storage and enlarged again for display; smooth colors do not imply pixel-level localization precision.\n"
 p.write_text(s)
print(json.dumps(summary),flush=True)
