"""The training-set-size control with enough draws to be stable.

Section 3.1 asks whether 825 extra training rows are worth the gap on their own.
Five draws are not enough to answer it: the direction of the mean shift changes
between draws. Twenty draws give a stable picture.

Results on 2027-01-01, random forest, 500 trees, radius 2 / 2048 bits, seed 42:

  set        mean shift       SD   max |shift|   draws down   overlap gain
  I (n=44)       +0.0016   0.0123        0.0262         7/20        +0.1857
  II (n=41)      -0.0157   0.0128        0.0333        17/20        +0.2303
  III (n=740)    -0.0041   0.0082        0.0201        13/20        +0.2128

So 825 random rows are worth a mean shift of at most 0.016 with a standard
deviation of 0.008 to 0.013, and no single draw moved any set by more than 0.034.
The 825 rows that are the test rows are worth +0.19 to +0.23: fifteen to
twenty-six times that standard deviation, and at least seven times the largest
single-draw shift. The direction of the mean is not stable and nothing should be
read into it.
"""
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from repro_from_cardiotox import load_external, load_training_set

RDLogger.DisableLog("rdApp.*")
N_DRAWS = 20
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def fp(s): return np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(x)) for x in s])

tr = load_training_set(); ex = load_external()
X, y = fp(tr.smiles), tr.ACTIVITY.values
XE = {s: fp(g.smiles) for s, g in ex.groupby("src")}
YE = {s: g.ACTIVITY.values for s, g in ex.groupby("src")}

m = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1).fit(X, y)
base = {s: roc_auc_score(YE[s], m.predict_proba(XE[s])[:, 1]) for s in XE}
print("base:", {s: round(v, 4) for s, v in base.items()}, flush=True)

rng = np.random.default_rng(42)
shifts = {s: [] for s in XE}
for i in range(N_DRAWS):
    keep = np.ones(len(y), bool)
    keep[rng.choice(len(y), 825, replace=False)] = False
    mi = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1).fit(X[keep], y[keep])
    for s in XE:
        shifts[s].append(roc_auc_score(YE[s], mi.predict_proba(XE[s])[:, 1]) - base[s])
    print(f"  draw {i+1}: " + "  ".join(f"{s}{shifts[s][-1]:+.4f}" for s in ("pos","neg","new")), flush=True)

print(f"\n== {N_DRAWS} draws: removing 825 random training rows")
overlap = {"pos": 0.1857, "neg": 0.2303, "new": 0.2128}
for s, name in (("pos","I"),("neg","II"),("new","III")):
    d = np.array(shifts[s])
    print(f"  set {name:3s} mean={d.mean():+.4f} SD={d.std(ddof=1):.4f} "
          f"|mean|={abs(d.mean()):.4f} max|shift|={np.abs(d).max():.4f} "
          f"down {int((d<0).sum())}/{N_DRAWS}  |  overlap gain {overlap[s]:+.4f} "
          f"= {overlap[s]/max(abs(d.mean()),1e-9):.0f}x the mean shift, "
          f"{overlap[s]/d.std(ddof=1):.0f}x its SD")
