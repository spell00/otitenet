from pathlib import Path
R=Path('/home/simon/otitenet/src/otitenet')
p=R/'train/train_triplet_new.py'
s=p.read_text()
old="parser.add_argument('--evaluation_protocol', default='patient_inductive_v2', choices=['patient_inductive_v2'])"
new="parser.add_argument('--evaluation_protocol', default='patient_inductive_v2', choices=['patient_inductive_v2', 'patient_inductive_v3_cv4x5_binary', 'patient_inductive_v3_cv4x5_4classes'])"
assert s.count(old)==1
p.write_text(s.replace(old,new))
p=R/'data/data_getters.py'
s=p.read_text()
old="if getattr(args, 'evaluation_protocol', '') == 'patient_inductive_v2':"
new="if getattr(args, 'evaluation_protocol', '') in ('patient_inductive_v2', 'patient_inductive_v3_cv4x5_binary', 'patient_inductive_v3_cv4x5_4classes'):"
assert s.count(old)==1
p.write_text(s.replace(old,new))
print('Protocol naming corrected; safety checks retained')
