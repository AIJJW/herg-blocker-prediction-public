"""Is the low MCC on test set III a property of the model or of the 0.5 threshold?
And are the excluded model's probabilities calibrated on these sets?

Table 2 reports MCC at a threshold of 0.5. On a set whose blocker fraction is 0.046
that is not the best choice, so this sweeps the threshold, and it also scores
calibration, which AUROC says nothing about.

Results on 2026-12-29, random forest, 500 trees, radius 2 / 2048 bits:

  excluded      n   prev   AUROC   MCC@0.5   best MCC      Brier  const-prev  mean P
    I (pos)    44  0.682  0.8143    0.4240  0.524@0.28     0.180       0.217   0.542
    II (neg)   41  0.268  0.7697    0.4523  0.510@0.62     0.233       0.196   0.530
    III (new) 740  0.046  0.7872    0.1726  0.291@0.86     0.201       0.044   0.439

The `best MCC` column is an ORACLE value: the threshold is picked by looking at the
test labels, which is legitimate as a diagnostic and illegitimate as a reported
score. It answers "could a better threshold rescue this?" and nothing else; a
threshold meant for use has to come from training data or a held-out split.

Two things. The 0.5 threshold does understate the Matthews coefficient, but not by
enough to rescue it: tuned to the best threshold, test set III still sits below 0.3.
And the probabilities are not calibrated to these sets. A model trained on a nearly
balanced collection returns a mean predicted probability of 0.439 where the true
blocker fraction is 0.046, and its Brier score is worse than a constant predictor
fixed at the prevalence. The external evaluation measures ranking, not calibrated
risk. As distributed every set reaches MCC 1.000 at 0.5 and Brier 0.017 to 0.028,
which is what recall of memorised rows looks like.

Neither bears on the decomposition itself, which is about what the dataset contains.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, matthews_corrcoef, roc_auc_score
from repro_from_cardiotox import featurize, load_external, load_training_set

tr = load_training_set()
ex = load_external()
rel = pd.concat([tr[["ACTIVITY", "smiles"]], ex[["ACTIVITY", "smiles"]]], ignore_index=True)

for cond, train in (("clean", tr), ("as distributed", rel)):
    m = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
    m.fit(featurize(train.smiles), train.ACTIVITY)
    print(f"== {cond}", flush=True)
    for src, g in ex.groupby("src"):
        p = m.predict_proba(featurize(g.smiles))[:, 1]
        y = g.ACTIVITY.values
        grid = np.linspace(0.01, 0.99, 99)
        mccs = [matthews_corrcoef(y, (p >= t).astype(int)) for t in grid]
        best = int(np.argmax(mccs))
        prev = y.mean()
        mcc_prev = matthews_corrcoef(y, (p >= prev).astype(int))
        print(f"  {src:4s} n={len(g):4d} prev={prev:.3f} AUROC={roc_auc_score(y,p):.4f} "
              f"MCC@0.5={matthews_corrcoef(y,(p>=0.5).astype(int)):.4f} "
              f"MCC@prev({prev:.3f})={mcc_prev:.4f} "
              f"bestMCC={mccs[best]:.4f}@{grid[best]:.2f} "
              f"Brier={brier_score_loss(y,p):.4f} (constant-prev baseline {np.mean((prev-y)**2):.4f}) "
              f"meanP={p.mean():.4f}", flush=True)
