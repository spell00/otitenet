
from pathlib import Path
import os
root=Path('/home/simon/otitenet')
p=root/'scripts/paper/export_otitenet_review.py'
s=p.read_text().replace('import argparse,csv,','import os,argparse,csv,')
s=s.replace("DEVICE='cuda:0' if torch.cuda.is_available() else 'cpu'","DEVICE='cpu'")
s=s.replace('def selection(mode, allow_incomplete=False):','def unfrozen_selection(mode, allow_incomplete=False):')
insert="""
def selection(mode, allow_incomplete=False):
 source=OUTROOT/os.environ['OTITENET_FROZEN_SOURCE']
 selected=json.load(open(source/'selection.json'))
 metas=json.load(open(source/'model_metadata_all_repeats.json'))
 selected['attribution_revision']='paper_style_penultimate_4x4_high_resolution'
 selected['attribution_target_layer']='ResNet18 stage 3 last conv2'
 selected['display_max_pixels']=1200
 selected['frozen_source_export']=str(source)
 for r in metas:
  checkpoint=Path(r['run'])/('cnn_transfer/best_model.pth' if selected['family']=='cnn' else 'model.pth')
  assert sha(checkpoint)==r['checkpoint_sha256'],str(checkpoint)
 return selected,{int(r['repeat']):Path(r['run']) for r in metas}
"""
s=s.replace('def original_file(name,args):',insert+'\ndef original_file(name,args):')
s=s.replace('im.thumbnail((300,300)','im.thumbnail((1200,1200)').replace('quality=72','quality=92')
s=s.replace("layer=net.features[7][-1].conv2;layer_name='features[7][-1].conv2'","layer=net.features[6][-1].conv2;layer_name='features[6][-1].conv2'")
s=s.replace("layer=net.model[7][-1].conv2;layer_name='model[7][-1].conv2'","layer=net.model[6][-1].conv2;layer_name='model[6][-1].conv2'")
s=s.replace('# Last ResNet stage at input 64 has 2x2, matching penultimate representation.','# Paper-style earlier stage: expected native 4x4 at 64px input.')
compile(s,'export_otitenet_review_paperstyle.py','exec')
(root/'scripts/paper/export_otitenet_review_paperstyle.py').write_text(s)
print('prepared paper-style exporter with frozen checkpoint SHA256 guards')
