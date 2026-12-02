#!/usr/bin/env python3
import sys,importlib.util
from pathlib import Path
R=Path('/home/simon/otitenet')
spec=importlib.util.spec_from_file_location('base',R/'scripts/paper/launch_patient_v2_full.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
for task in ['patient_inductive_v3_rotating5fold_binary','patient_inductive_v3_rotating5fold_4classes']:
 base.TASK=task
 base.OUT=R/'paper_outputs'/task
 base.MANIFEST=R/'data'/task/'scenarios.csv'
 print('START',task,flush=True)
 base.execute()
 print('DONE',task,flush=True)
