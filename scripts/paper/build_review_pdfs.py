#!/usr/bin/env python3
"""Assemble probability-ordered PDFs from verified OtiteNet review exports."""
import argparse,json,math,hashlib,csv
from collections import Counter
from pathlib import Path
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
ROOT=Path(__file__).resolve().parent
def run(folder):
 folder=Path(folder)
 data=json.load(open(folder/'gallery_index.json'))
 lookup={(r['repeat'],r['name'],r['inspected_class']):r for r in data}
 for r in data:
  mapped=lookup[(r['repeat'],r['name'],r['predicted_label'])]
  r['display_triptych']=mapped['triptych']
  r['display_flat_cam']=mapped['flat_cam']
 # Sort every delivered prediction list, retain all source metadata, and add class outcomes.
 import pandas as pd
 df=pd.read_csv(folder/'predictions_all_target_images.csv')
 df=df.sort_values(['predicted_probability','repeat','name'],ascending=[False,True,True],kind='stable')
 for cls in sorted({r['inspected_class'] for r in data}):
  positive=df.true_label.eq(cls);predpos=df.predicted_label.eq(cls)
  df['outcome_'+cls]=['TP' if t and p else 'TN' if not t and not p else 'FN' if t else 'FP'
                       for t,p in zip(positive,predpos)]
 df['added_to_S8_evaluation']=df.original_role.eq('unused') & df.role.isin(['valid','test'])
 df.to_csv(folder/'predictions_all_target_images.csv',index=False)
 for role in ['valid','test']:
  df[df.role.eq(role)].to_csv(folder/('predictions_'+role+'.csv'),index=False)
 selection=json.load(open(folder/'selection.json'))
 status_text=('PROVISIONAL '+str(selection.get('completed_configurations','?'))+'/24' if selection.get('selection_status')=='provisional' else 'FINAL' if selection.get('all_finished') else 'TABLE 1')
 font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
 if Path(font).exists():
  pdfmetrics.registerFont(TTFont('DV',font));fontname='DV'
 else:fontname='Helvetica'
 labels={'1_true_positives':'True positives','2_true_negatives':'True negatives',
         '3_false_negatives':'False negatives','4_false_positives':'False positives'}
 classes=sorted({r['inspected_class'] for r in data},key=lambda c:['Normal','NotNormal','Wax','Tube'].index(c))
 outputs=[]
 for cat,title in labels.items():
  dest=folder/cat;dest.mkdir(exist_ok=True)
  for cls in classes:
   rows=sorted([r for r in data if r['category']==cat and r['inspected_class']==cls],
               key=lambda r:(-r['predicted_probability'],-r['class_probability'],r['name'],r['repeat']))
   path=dest/(cls+'.pdf')
   pdf=canvas.Canvas(str(path),pagesize=A4,pageCompression=1)
   pdf.setTitle(f'OtiteNet | {selection["mode"]} | {title} | {cls}')
   pdf.setAuthor('OtiteNet research project')
   npage=max(1,math.ceil(len(rows)/3));W,H=A4
   for pg in range(npage):
    pdf.setFillColorRGB(.06,.17,.25);pdf.setFont(fontname,14)
    pdf.drawString(30,H-34,f'{title} - {cls}')
    pdf.setFont(fontname,8)
    pdf.drawString(30,H-49,f'OtiteNet {selection["mode"]} | {status_text} | {len(rows)} predictions | page {pg+1}/{npage}')
    pdf.setFillColorRGB(.3,.3,.3);pdf.setFont(fontname,7)
    pdf.drawString(30,H-62,'One class versus all others. Sorted by predicted-class confidence, descending.')
    if not rows:
     pdf.setFillColorRGB(.1,.1,.1);pdf.setFont(fontname,11)
     pdf.drawString(40,H-125,'No images in this category for the recorded labels.')
     pdf.setFont(fontname,9)
     pdf.drawString(40,H-148,'Empty groups are retained so every class has all four outcome files.')
    for slot,r in enumerate(rows[pg*3:(pg+1)*3]):
     y=H-85-slot*233
     pdf.setFillColorRGB(.07,.1,.14);pdf.setFont(fontname,8)
     name=r['name']
     line=f'R{r["repeat"]} | {r["role"].upper()} | {name}'
     pdf.drawString(30,y,line)
     pdf.setFont(fontname,8)
     pdf.drawString(30,y-13,f'True: {r["true_label"]} | Predicted: {r["predicted_label"]} | P(pred)={r["predicted_probability"]:.3f} | P({cls})={r["class_probability"]:.3f}')
     jpg=folder/r['display_triptych'];im=Image.open(jpg);w,h=im.size
     scale=min((W-60)/w,174/h);dw,dh=w*scale,h*scale;x=(W-dw)/2
     pdf.setFont(fontname,7)
     for col,t in enumerate(['Original (display text masked)','Map [0-1]: '+r['predicted_label'],'Overlay']):
      pdf.drawCentredString(x+(col+.5)*dw/3,y-26,t)
     pdf.drawImage(str(jpg),x,y-34-dh,width=dw,height=dh)
     if r.get('display_flat_cam'):
      pdf.setFillColorRGB(.5,.15,.1);pdf.setFont(fontname,6.5)
      pdf.drawString(30,y-216,'Flat map: no positive activation retained by this class-score Grad-CAM.')
    pdf.setFillColorRGB(.3,.3,.3);pdf.setFont(fontname,6.3)
    kind=rows[0]['attribution'] if rows else 'No map generated for an empty group.'
    pdf.drawString(30,28,kind[:122])
    pdf.drawString(30,18,'64 x 64 model input; map enlarged for display. Training/unused rows are not held-out evaluation.')
    pdf.showPage()
   pdf.save()
   outputs.append(dict(path=str(path.relative_to(folder)),rows=len(rows),pages=npage))
   print(path,len(rows),'rows',npage,'pages',flush=True)
 (folder/'pdf_inventory.json').write_text(json.dumps(outputs,indent=2))
 readme="""# OtiteNet - predictions and class-specific image review

The selected binary configuration maximizes mean validation MCC in Table 1.
The four-class provisional export uses the best configuration among those with
five completed repeats at the export start. Its completed/total count is in selection.json.
At the end of all 24 configurations, mean validation MCC selects the final winner.
Maps are recalculated only if that winning configuration or its checkpoints change.
No test-based selection is used.

The five saved checkpoints are separate repetitions of the selected configuration,
not five independent patient cohorts. A patient/image may recur across repeats.
predictions_all_target_images.csv contains every target image in every repeat,
including training and unused images; the role column must be used when evaluating.
The paper's S8 expanded patient-grouped manifests are used without modifying
the original training assignments or source prediction files.

Each of the four outcome folders contains one PDF per class. Classification
is one-versus-rest for that class: TP = true class and predicted class;
TN = neither true nor predicted class; FN = true class but another prediction;
FP = another true class but prediction of this class.
All image-repeat pairs are included, including training and unused roles, which
are explicitly marked. Pages are sorted by predicted-class probability descending,
then the inspected-class probability, image name and repetition.
A PDF is also created for an empty class/outcome group.

Every row shows the original display image, predicted-class map and overlay.
Embedded identifier/time fields are masked on display copies like the paper.
Inference uses the unchanged processed image. Raw full-resolution clinical image
bytes are not embedded in this review export; their paths and SHA256 are recorded.
Triptychs are display-resolution JPEGs; the complete 64x64 normalized maps are NPZ.

For an embedding model with 5-NN, the discrete vote is not differentiable.
The map is Grad-CAM of a local embedding-distance contrast:
mean squared distance to the 5 nearest other-class training references minus
mean squared distance to the 5 nearest same-class training references.
Neighbour sets are frozen for the backward pass. The PDF map targets the PREDICTED class, explaining the reported decision.
The class named by the PDF determines only its one-versus-rest outcome group.
All inspected-class maps are additionally retained in the NPZ and triptych archive.
Self references are excluded for training-image maps. Predictions themselves
are the original classifier's outputs, not the contrastive surrogate.
These are not gradients of the 5-NN vote and are not evidence of pathology localization.
For a CNN winner, maps target its corresponding classification logit.

The original archived probabilities are retained when available.
New inference fills previously unused images and, for the four-class model,
the additional S8 validation/test images. recomputed_probs_* and
reproduction_audit.json document comparisons against saved predictions.
For 5-NN, probabilities are vote fractions, not newly calibrated clinical risks.

All available manifest columns are retained in the main CSV, with class probabilities,
prediction/confidence, correctness, patient ID, repeat, seed, role, original role,
model/configuration, image dimensions, EXIF, source and checkpoint hashes.
model_metadata_all_repeats.json and metadata/ retain the raw run metadata,
hyperparameters, run summaries, evaluation contracts and all split manifests.
No unavailable clinical variable has been inferred.
review_label and review_comment are intentionally empty for manual review.
Original reference labels are unchanged.
"""
 (folder/'README.md').write_text(readme)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder');a=p.parse_args();run(a.folder)



