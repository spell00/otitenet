
import sys,time,json,subprocess,os
from pathlib import Path
root=Path('/home/simon/otitenet');os.chdir(root)
base=root/'paper_outputs/drive_review_20261017';name=sys.argv[1]
while not (base/name/'PAPERSTYLE_READY.json').exists():
 status=json.load(open(base/'paperstyle_refresh_status.json'))
 if status.get('state')=='failed':raise SystemExit('Refresh failed; do not package incomplete maps: '+str(status))
 time.sleep(15)
subprocess.run(['.conda/bin/python','-u','scripts/paper/package_paperstyle_review.py',name],check=True)
