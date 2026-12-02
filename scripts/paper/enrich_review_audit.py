from pathlib import Path
import json,pandas as pd
r=Path(__import__('sys').argv[1]);d=pd.read_csv(r/'predictions_all_target_images.csv')
a=json.load(open(r/'reproduction_audit.json'));idx={(x['repeat'],x['name']):x for x in a}
d['archived_reproduction_prediction_match']=[idx.get((int(z.repeat),z.name),{}).get('predicted_class_match','') for z in d.itertuples()]
d['archived_reproduction_max_probability_difference']=[idx.get((int(z.repeat),z.name),{}).get('max_probability_difference','') for z in d.itertuples()]
d.to_csv(r/'predictions_all_target_images.csv',index=False)
for role in ['valid','test']:d[d.role.eq(role)].to_csv(r/('predictions_'+role+'.csv'),index=False)
summary=dict(image_repeat_predictions=len(d),unique_images=d.name.nunique(),repeats=d.repeat.nunique(),
    archived_probability_comparisons=len(a),probability_differences_over_0p001=sum(x['max_probability_difference']>.001 for x in a),
    changed_recomputed_argmax=sum(not x['predicted_class_match'] for x in a),
    saved_predictions_preserved=True,roles=d.role.value_counts().to_dict(),pdf_count=8)
(r/'review_audit_summary.json').write_text(json.dumps(summary,indent=2))
p=r/'README.md';s=p.read_text()
if '## Reproduction audit' not in s:
 s+='\n## Reproduction audit\n\n'
 s+=f"Compared {len(a)} archived held-out predictions: {summary['probability_differences_over_0p001']} have a probability difference above 0.001 on recomputation, and {summary['changed_recomputed_argmax']} has a changed recomputed argmax. Original saved probabilities and decisions are preserved; both columns and the complete audit identify these cases. No cause is assumed.\n"
 s+='\nThe ResNet-18 attribution layer used here has a 2x2 spatial grid at 64x64 input. Maps are interpolated to 64x64 for storage and enlarged again for display; the smooth colors do not imply pixel-level spatial precision.\n'
 p.write_text(s)
print(json.dumps(summary))
