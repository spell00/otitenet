#!/usr/bin/env python3
"""Snapshot exact v2 OtiteNet fixed configurations while queue is active.
Never changes jobs, training data or parameter JSON files.
"""
import csv,json,hashlib,shlex
from pathlib import Path
ROOT=Path('/home/simon/otitenet')
OUT=ROOT/'paper_outputs/otitenet_v2_selected_hyperparams_20261103'
OUT.mkdir(exist_ok=True)
TASKS=['otitenet_crop_binary_benignwax_tube_20261103','otitenet_crop_4classes_curated_20261103']
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flags(cmd):
 out={}
 for i,x in enumerate(cmd):
  if x.startswith('--') and i+1<len(cmd) and not cmd[i+1].startswith('--'):out[x[2:]]=cmd[i+1]
 return out
rows=[];records=[]
for task in TASKS:
 queuefile=ROOT/'paper_outputs'/task/'queue.json'
 q=json.loads(queuefile.read_text())
 assert len(q)==24
 for pos,j in enumerate(q,1):
  cmd=j['command'];cli=flags(cmd)
  configfile=Path(cli['fixed_hparams']);hp=json.loads(configfile.read_text())
  assert cli['n_trials']=='1' and cli['n_repeats']=='5'
  row={
   'task':task,'position_in_queue':pos,'support':j['fraction'],
   'model_id':j['name'],'family':j['family'],'category':j['category'],
   'model_name':hp['model_name'],'loss':cli.get('classif_loss',hp['classif_loss']),
   'dloss':cli['dloss'],'fgsm':int(cli['fgsm']),
   'lr':hp['lr'],'wd':hp['wd'],'n_aug':hp['n_aug'],
   'label_smoothing_json':hp['label_smoothing'],'smoothing_json':hp['smoothing'],
   'gamma_json':hp['gamma'],'dmargin_json':hp['dmargin'],'margin_json':hp['margin'],
   'epsilon_json':hp['epsilon'],'dist_fct_json':hp['dist_fct'],
   'knn_k_json':hp['n_neighbors'],'inference_head':cli.get('siamese_inference','cnn'),
   'support_triplet_mode':cli.get('support_triplet_mode','off'),
   'support_final_epochs':int(cli.get('support_final_epochs',0)),
   'n_epochs_max':int(cli['n_epochs']),'early_stop':int(cli['early_stop']),
   'batch_size':int(cli['bs']),'image_size':int(cli['new_size']),
   'num_workers':int(cli['num_workers']),'seed':int(cli['seed']),
   'n_trials':int(cli['n_trials']),'n_repeats':int(cli['n_repeats']),
   'weighted_sampler_default':1,'amp':int(cli['amp']),
   'amp_dtype':cli['amp_dtype'],'normalize':cli['normalize'],
   'preassigned_support':int(cli.get('calibration_preassigned_train',0)),
   'n_positives':cli.get('n_positives','not applicable'),
   'n_negatives':cli.get('n_negatives','not applicable'),
   'config_path':str(configfile),'config_sha256':hashfile(configfile),
  }
  rows.append(row)
  records.append({'task':task,'queue_index':pos,'name':j['name'],
    'queue_sha256':hashfile(queuefile),'hyperparameters':hp,
    'cli_args':cli,'command':cmd,'command_shell':shlex.join(cmd),
    'fixed_hparams_sha256':hashfile(configfile)})
p=OUT/'full_hyperparameters.csv'
with p.open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(OUT/'full_hyperparameters.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n')
lines=[
 '# OtiteNet v2 selected models - complete hyperparameter snapshot',
 '',
 '- Two tasks, 24 previously selected model configs per task, five patient-grouped repeats per config.',
 '- HPO disabled as a NEW search; Optuna is invoked as a fixed single trial per configuration.',
 '- Input crops: data/quebec_circle_square_v2_20261103/images_512.',
 '- The full_hyperparameters.csv enumerates every configured hyperparameter for every queued run.',
 '- full_hyperparameters.json preserves every literal command argument and exact saved fixed-hyperparameter object.',
 '',
 '## Important usage semantics',
 '',
 '- gamma_json and dmargin_json in CNN models with dloss=no are unused; the CNN parser defaults (gamma=1.0,dmargin=1.0) appear in runtime trace for those vanilla models.',
 '- For CNN with dloss=inverseTriplet, the saved gamma=0.1 and dmargin=0.5 are applied.',
 '- saved smoothing=0.1 is a temperature for applicable metric losses, not the CNN CE label-smoothing setting; CNN uses label_smoothing=0.05.',
 '- epsilon=0.01 only applies when FGSM is enabled.',
 '- k=5 is only applied in ArcFace and triplet kNN inference. Matching networks use attention, and CNN uses a learned head.',
 '- Two exceptions: C01_support_anchor_vanilla_P0p05 and C03_support_only_fgsm_dann_P0p25 use lr=1e-4, wd=1e-4, n_aug=1. The latter uses EfficientNet-B0.',
 '- Some configurations do an additional 20-epoch support adaptation phase and are marked in the CSV.',
 '- Clinical target labels have an outstanding expert review flag.',
 '',
 '## All 24 configurations shared between both tasks',
 '',
 '| Support | Name | Backbone | Classifier loss | Domain loss | FGSM | n_aug | LR | WD | Support finetune |',
 '|---|---|---|---|---|---|---:|---:|---:|---|',
]
for r in rows[:24]:
 lines.append(f"| {r['support']} | {r['model_id']} | {r['model_name']} | {r['loss']} | {r['dloss']} | {r['fgsm']} | {r['n_aug']} | {r['lr']} | {r['wd']} | {r['support_triplet_mode']} ({r['support_final_epochs']} epochs) |")
(OUT/'README.md').write_text('\n'.join(lines)+'\n')
print('REPORT',OUT,'N',len(rows),'CSV',p.stat().st_size,'JSON',(OUT/'full_hyperparameters.json').stat().st_size,flush=True)
