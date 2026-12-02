from pathlib import Path
import json,copy
R=Path('/home/simon/otitenet')
src=R/'src/otitenet/train/train_triplet_new.py'
dst=src.with_name('train_triplet_auc_checkpoint.py')
if dst.exists():raise SystemExit('Refusing overwrite')
s=src.read_text()
old="if values['valid']['mcc'][-1] > self.best_mcc:"
assert s.count(old)==1
replacement="""# AUC-ROC checkpoint/early-stop selection; MCC is still reported at the selected epoch.
                _auc_labels = np.concatenate(best_lists['valid']['cats'])
                _auc_probs = np.concatenate(best_lists['valid']['preds'])
                _valid_auc_for_selection = float(self._roc_auc_present_classes(
                    _auc_labels, _auc_probs, 'valid'))
                if _valid_auc_for_selection > getattr(self, '_best_valid_auc_for_selection', -1.0):"""
s=s.replace(old,replacement)
old2="self.best_mcc = values['valid']['mcc'][-1]"
assert s.count(old2)==1
s=s.replace(old2,"self._best_valid_auc_for_selection = _valid_auc_for_selection\n                    print(f'Best Validation AUC-ROC Epoch {epoch}: {_valid_auc_for_selection:.6f}')\n                    self.best_mcc = values['valid']['mcc'][-1]")
dst.write_text(s)
out=R/'paper_outputs/patient_inductive_v3_cv4x5_binary_aucroc'
if out.exists():raise SystemExit('Refusing existing output')
out.mkdir();(out/'configs').mkdir()
source=R/'paper_outputs/patient_inductive_v3_cv4x5_binary'
q=copy.deepcopy(json.loads((source/'queue.json').read_text()))
j=q[0]
j['name']=j['name']+'_AUCROC'
j['tag']=j['tag']+'_AUCROC'
cmd=j['command']
cmd[2]='otitenet.train.train_triplet_auc_checkpoint'
def setarg(k,v):cmd[cmd.index(k)+1]=str(v)
setarg('--task','patient_inductive_v3_cv4x5_binary_aucroc')
setarg('--exp_id',j['name'])
setarg('--run_tag',j['tag'])
config=out/'configs'/Path(cmd[cmd.index('--fixed_hparams')+1]).name
config.write_bytes(Path(cmd[cmd.index('--fixed_hparams')+1]).read_bytes())
setarg('--fixed_hparams',config)
# binary label scheme falls back to binary; use v2 protocol to retain group checks.
setarg('--evaluation_protocol','patient_inductive_v2')
(out/'queue.json').write_text(json.dumps(q,indent=2))
(out/'status.json').write_text(json.dumps({'state':'prepared','selection':'validation_aucroc','n_runs':20},indent=2))
print(dst,out,cmd[:9])
