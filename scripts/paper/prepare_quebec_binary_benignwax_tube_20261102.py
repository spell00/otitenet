#!/usr/bin/env python3
"""Clinically scoped OtiteNet binary ground truth, 2026-11-02.

Normal includes wax, tube and isolated myringosclerosis where no other
clinically meaningful finding is documented. Tube + eczema is NotNormal.
All perforations and otitis, including otitis externa, are NotNormal.
The raw clinical annotations and previous labels are preserved for audit.
"""
from pathlib import Path
import json
import pandas as pd

ROOT=Path('/home/simon/otitenet')
AUD=ROOT/'data/perforation_v4_20261101'
SOURCE=AUD/'quebec_labels_corrected_for_cv4x5_20261102.csv'
DIAG=AUD/'quebec_diagnostics_google_sheet_20261102.jsonl'
TARGET=AUD/'quebec_targets_binary_benignwax_tube_20261102.csv'
SUMMARY=AUD/'quebec_targets_binary_benignwax_tube_20261102_summary.json'

# Do not mistake other active findings for a benign ear.
NORMAL_OVERRIDES={
 '00013-D-26juin2025-2.jpeg':'isolated myringosclerosis',
 '0085-G-29Mai2026.JPEG':'post-mastotympanoplasty, no active lesion documented (clinical review needed)',
 '0118-G-6juillet2026.JPEG':'postoperative mastoid cavity without separately documented active lesion (review needed)',
 '0137-D1-14juillet2026.jpeg':'spread light reflex with no established active lesion (review needed)',
}
NOTNORMAL_OVERRIDES={
 '00035-D-4août2025.jpeg':'clinically documented otitis externa',
 '00035-G-4août2025.jpeg':'clinically documented otitis externa',
 '0086-D-29Mai2026.JPEG':'clinically documented wet otitis externa',
 '0110-D-29juin2026.jpeg':'clinically documented otitis externa with pinna cellulitis',
 '0145-G-27juillet2026.JPEG':'clinically documented otitis externa',
 '0153-D-31juillet2026.JPEG':'clinically documented eczema + tube, source discrepancy',
 '0155-D-31juillet2026.JPEG':'clinically documented eczema + tube',
}
REVIEWED={
 '0122-D-6juillet2026.JPEG':'wax note refers to opposite ear; do not change the photographed ear',
 '0139-G-17juillet2026.jpeg':'wax note refers to opposite ear; do not change the photographed ear',
}
def main():
 assert not TARGET.exists() and not SUMMARY.exists(),'Refusing to overwrite'
 old=pd.read_csv(SOURCE,dtype=str,keep_default_na=False).set_index('name',verify_integrity=True)
 d={r[0]:r[1:] for r in (json.loads(s) for s in DIAG.read_text().splitlines())}
 assert len(old)==243 and set(d)==set(old.index)
 assert set(NORMAL_OVERRIDES|NOTNORMAL_OVERRIDES|REVIEWED).issubset(set(old.index))
 rows=[]
 for name,r in old.iterrows():
  lab=r.binary_new_label
  decision='corrected clinical binary label'
  flags=[]
  if name in NORMAL_OVERRIDES:
   assert lab=='NotNormal',(name,lab)
   lab='Normal';decision=NORMAL_OVERRIDES[name];flags.append('clinical_review_recommended')
  if name in NOTNORMAL_OVERRIDES:
   assert lab=='Normal',(name,lab)
   lab='NotNormal';decision=NOTNORMAL_OVERRIDES[name]
   flags.append('changed_from_previous_binary')
  if name in REVIEWED:
   flags.append('reviewed_without_label_change')
   decision=REVIEWED[name]
  if r.five_new_label=='Perforation':
   assert lab=='NotNormal',name
  if r.five_new_label=='Otitis':
   assert lab=='NotNormal',name
  assert lab in ('Normal','NotNormal')
  z=d[name]
  rows.append({
    'image':name,'target_binary':lab,
    'original_label':r.binary_source_label,'previous_corrected_binary':r.binary_new_label,
    'diagnostic_5classes':r.five_new_label,'clinical_note':z[0],
    'clinical_details':z[1],'stage_annotation':z[4],
    'decision':decision,'review_flags':';'.join(flags),
    'perforation_confirmed':int(r.five_new_label=='Perforation')})
 out=pd.DataFrame(rows)
 assert len(out)==243 and out.image.is_unique
 assert out.target_binary.value_counts().to_dict()=={'Normal':214,'NotNormal':29},out.target_binary.value_counts()
 assert out.perforation_confirmed.sum()==9 and out[out.perforation_confirmed==1].target_binary.eq('NotNormal').all()
 assert out.loc[out.image.isin(['0153-D-31juillet2026.JPEG','0155-D-31juillet2026.JPEG']),'target_binary'].eq('NotNormal').all()
 out.to_csv(TARGET,index=False)
 obj={
  'task':'Normal vs NotNormal clinically meaningful findings',
  'counts':out.target_binary.value_counts().to_dict(),
  'quebec_perforation_images':9,
  'wax_benign':'Normal',
  'tube_isolated':'Normal',
  'myringosclerosis_isolated':'Normal',
  'tube_with_eczema':'NotNormal',
  'otitis_externa':'NotNormal',
  'uncertain_review_cases':out[out.review_flags.str.contains('clinical_review_recommended')].image.tolist(),
  'changed_targets':out[out.target_binary.ne(out.previous_corrected_binary)][['image','previous_corrected_binary','target_binary','decision']].to_dict('records'),
  'all_images':243,
  'current_status':'provisional pending expert review of flagged records',
  'source_paths':[str(SOURCE),str(DIAG)]
 }
 SUMMARY.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(obj,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
