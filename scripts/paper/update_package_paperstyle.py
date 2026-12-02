
from pathlib import Path
p=Path('/home/simon/otitenet/scripts/paper/package_paperstyle_review.py')
s=p.read_text()
s=s.replace(" assert dest.stat().st_size<10000000,(str(dest),dest.stat().st_size)"," if dest.stat().st_size>=10000000:\n  cmd=[x.replace('ColorImageResolution=180','ColorImageResolution=150').replace('JPEGQ=85','JPEGQ=82') for x in cmd]\n  subprocess.run(cmd,check=True)\n assert dest.stat().st_size<10000000,(str(dest),dest.stat().st_size)")
s=s.replace(" r['bytes']=dest.stat().st_size;r['display_compression']='Ghostscript 180dpi JPEG85'"," r['bytes']=dest.stat().st_size;r['display_compression']='Ghostscript max180dpi JPEG85;150dpi JPEG82 fallback for large files'")
key="archive=stage/('OtiteNet_'+name+'_metadata_and_maps.zip')"
s=s.replace(key,"subprocess.run(['.conda/bin/python','scripts/paper/stamp_paperstyle_pdfs.py',str(stage)],check=True,env=dict(__import__('os').environ,PYTHONPATH=str(root/'review_deps')))\n"+key)
s=s.replace(" for p in [Path('/home/simon/otitenet/scripts/paper/export_otitenet_review_paperstyle.py'),Path('/home/simon/otitenet/scripts/paper/deduplicate_review.py')]:"," for p in [Path('/home/simon/otitenet/scripts/paper/export_otitenet_review_paperstyle.py'),Path('/home/simon/otitenet/scripts/paper/deduplicate_review.py'),Path('/home/simon/otitenet/scripts/paper/stamp_paperstyle_pdfs.py')]:")
compile(s,str(p),'exec');p.write_text(s);print('package footer and large-file fallback updated')
