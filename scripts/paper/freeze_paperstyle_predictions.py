
from pathlib import Path
p=Path('/home/simon/otitenet/scripts/paper/export_otitenet_review_paperstyle.py')
s=p.read_text()
s=s.replace("allrows=[];pages=[];audits=[];fullmetadata=[]","allrows=[];pages=[];audits=[];fullmetadata=[]\n frozen_predictions=pd.read_csv(OUTROOT/os.environ['OTITENET_FROZEN_SOURCE']/'predictions_all_target_images.csv').set_index(['repeat','name'])")
s=s.replace("   assert guess in classes and np.isclose(probs.sum(),1,atol=.02)","   frozen=frozen_predictions.loc[(rep,name)]\n   probs=np.asarray([float(frozen['probs_'+c]) for c in classes])\n   guess=str(frozen['predicted_label'])\n   assert guess in classes and np.isclose(probs.sum(),1,atol=.02)")
s=s.replace("   allrows.append(rec)","   rec['probability_source']=str(frozen['probability_source'])\n   rec['prediction_frozen_from_export']=os.environ['OTITENET_FROZEN_SOURCE']\n   allrows.append(rec)")
compile(s,str(p),'exec');p.write_text(s)
print('predictions frozen to previous export')
