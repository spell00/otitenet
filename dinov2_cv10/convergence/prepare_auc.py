from pathlib import Path
jobs=[('triplet4.py','auc/fgsm/triplet4','convergence/fgsm/triplet4'),('triplet2.py','auc/fgsm/triplet2','convergence/fgsm/triplet2'),('ce4.py','auc/fgsm/ce4','convergence/fgsm/ce4'),('triplet4_no_fgsm.py','auc/no_fgsm/triplet4','convergence/no_fgsm/triplet4'),('triplet2_no_fgsm.py','auc/no_fgsm/triplet2','convergence/no_fgsm/triplet2'),('ce4_no_fgsm.py','auc/no_fgsm/ce4','convergence/no_fgsm/ce4')]
for source,dest,old in jobs:
 s=Path('convergence',source).read_text()
 assert old in s,(source,old)
 s=s.replace(old,dest)
 s=s.replace('from sklearn.metrics import matthews_corrcoef, log_loss','from sklearn.metrics import matthews_corrcoef, log_loss, roc_auc_score')
 old_metric='metric=(matthews_corrcoef(truth,prob>=.5),-log_loss(truth,prob,labels=[0,1]))'
 assert old_metric in s,source
 s=s.replace(old_metric,'metric=(roc_auc_score(truth,prob),-log_loss(truth,prob,labels=[0,1]))')
 s=s.replace('out.mkdir(exist_ok=True)','out.mkdir(parents=True,exist_ok=True)')
 target=Path('convergence/auc_'+source)
 target.write_text(s)
 print(target)
