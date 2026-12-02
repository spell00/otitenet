#!/usr/bin/env python3
"""Audited Quebec targets for four-class otoscopic classification, 2026-11-02.
Decision priority: meaningful active disease/perforation > Tube > Wax > Normal.
Source material: master+stage diagnosis audit, corrected Quebec binary.
Only the audited Quebec cohort of 243 images is exported. No patient split change.
"""
from pathlib import Path
import csv,json
import pandas as pd
ROOT=Path('/home/simon/otitenet')
BASE=ROOT/'data/perforation_v4_20261101'
INPUT=BASE/'quebec_labels_corrected_for_cv4x5_20261102.csv'
NOTE=BASE/'quebec_diagnostics_google_sheet_20261102.jsonl'
OUT=BASE/'quebec_targets_4classes_20261102.csv'

# Clinically non-actionable findings without active documented pathology.
NORMAL_OVERRIDE={
 '00013-D-26juin2025-2.jpeg':'Isolated myringosclerosis (benign tympanic scar)',
 '0085-G-29Mai2026.JPEG':'Post mastotympanoplasty, no new active disorder documented: benign postop review',
 '0118-G-6juillet2026.JPEG':'Mastoid cavity alone after surgery, no active pathology documented: benign postop review',
 '0137-D1-14juillet2026.jpeg':'Spread light reflex / suspected ET dysfunction without definite active pathology: review'
}
# Tube seen on 0155-D cropped preview. The 0153-D note says eczema + tube,
# but the crop does not show an unambiguous tube, so keep source label Normal.
TUBE_OVERRIDE={'0155-D-31juillet2026.JPEG':'Visible tympanostomy tube; accompanying minor eczema'}
REVIEW_NORMAL={
 '0153-D-31juillet2026.JPEG':'Comment says eczema + tube, tube not unambiguously visible on selected crop',
 '00035-D-4août2025.jpeg':'External otitis clinically documented but previously mapped Normal on target-TM convention',
 '00035-G-4août2025.jpeg':'External otitis clinically documented but previously mapped Normal on target-TM convention',
 '0086-D-29Mai2026.JPEG':'Otitis externa in history but previously harmonized Normal',
 '0110-D-29juin2026.jpeg':'External otitis + pinna cellulitis in history but previously harmonized Normal',
 '0145-G-27juillet2026.JPEG':'Otitis externa in history but previously harmonized Normal'
}
def main():
 q=pd.read_csv(INPUT,dtype=str,keep_default_na=False).set_index('name',verify_integrity=True)
 notes={r[0]:r[1:] for r in (json.loads(line) for line in NOTE.open())}
 assert len(q)==243 and len(notes)==243 and set(q.index)==set(notes)
 assert set(NORMAL_OVERRIDE|TUBE_OVERRIDE|REVIEW_NORMAL).issubset(set(q.index))
 records=[]
 for name,row in q.iterrows():
  label=row['binary_new_label']
  reason='Current corrected patient-level binary label, no independent Wax/Tube evidence'
  flags=[]
  if name in NORMAL_OVERRIDE:
   assert label=='NotNormal',(name,label)
   label='Normal';reason=NORMAL_OVERRIDE[name];flags.append('review_benign_override')
  if name in TUBE_OVERRIDE:
   assert label=='Normal',(name,label)
   label='Tube';reason=TUBE_OVERRIDE[name];flags.append('review_tube_plus_eczema')
  if name in REVIEW_NORMAL:
   assert label=='Normal',(name,label)
   flags.append('review_previous_target_semantics')
  if row['five_new_label']=='Perforation':
   assert row['binary_new_label']=='NotNormal'
   assert label=='NotNormal',(name,label)
   reason='Explicit Quebec tympanic perforation; always clinically NotNormal'
  if row['five_new_label']=='Otitis':
   assert label=='NotNormal',(name,label)
   reason='Confirmed otitis; clinically NotNormal'
  if row['five_new_label']=='Other' and label=='NotNormal':
   reason='Other significant clinical lesion: NotNormal'
  if 'Wax' in row['three_new_label']:
   raise AssertionError('Unexpected Quebec Wax source label')
  assert label in {'Normal','NotNormal','Wax','Tube'}
  desc=notes[name]
  records.append({'image':name,'target_4classes':label,'source_binary':row['binary_source_label'],
    'previous_corrected_binary':row['binary_new_label'],'previous_five':row['five_new_label'],
    'clinical_master_stage':desc[0],'clinical_comments':desc[1],
    'stage_diagnosis':desc[4], 'decision':reason,
    'review':';'.join(flags),'perforation_que_bec':int(row['five_new_label']=='Perforation')})
 df=pd.DataFrame(records)
 assert df.image.is_unique and len(df)==243
 assert df.target_4classes.value_counts().to_dict()=={'Normal':220,'NotNormal':22,'Tube':1}
 assert df.perforation_que_bec.sum()==9
 assert df.loc[df.perforation_que_bec==1,'target_4classes'].eq('NotNormal').all()
 df.to_csv(OUT,index=False)
 summary={'n_images':243,'counts':df.target_4classes.value_counts().to_dict(),
  'perforation_quebec':int(df.perforation_que_bec.sum()),
  'notnormal_minus_perforation':int(((df.target_4classes=='NotNormal')&(df.perforation_que_bec==0)).sum()),
  'review_count':int(df.review.ne('').sum()),
  'review_records':df[df.review.ne('')][['image','target_4classes','decision','review']].to_dict('records'),
  'class_definition':{'Normal':'Normal or non-actionable TM-only finding; no visually confirmed tube or wax occlusion',
   'NotNormal':'Perforation or clinically relevant lesion documented in image',
   'Wax':'Wax plug in photographed ear (none verified in 243 Quebec cohort)',
   'Tube':'Tube visible, without major concomitant lesion'},
  'status':'PROVISIONAL: review flagged cases before final manuscript claim',
  'source':'quebec_diagnostics_google_sheet_20261102.jsonl + corrected labels',
  'unchanged_patient_splits':True}
 (BASE/'quebec_targets_4classes_20261102_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
 import json
 main()
