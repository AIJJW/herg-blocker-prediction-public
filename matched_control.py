"""Is the residual gain the identity of the test rows, or their neighbourhood?

Section 3.1's control removes 825 random training rows, which separates the number
of added rows from their kind but not their kind from their identity. This builds
the control the manuscript says is needed.

Every condition trains on the same 11,795-row base -- the 12,620 excluded rows with
an 825-row donor pool held out -- plus 825 rows that differ only in what they are:

  A1  825 donors drawn at random
  A2  825 donors drawn to match the external sets' class balance (9.1 per cent
      blockers), so the balance is the external sets' but the rows are ordinary
  A3  the 825 training rows most similar to the external test compounds, which is
      the neighbourhood hypothesis made as favourable as the data allows
  B   the 825 external test rows themselves

A3 close to B would say the residual is a neighbourhood advantage. A3 close to A1
and A2, with B above both, would say it is the identity of the rows.

Run at two capacities: the unrestricted forest, where B is at the memorisation
ceiling, and a depth-4 forest, which the capacity ladder shows no longer reproduces
its own training labels much better than held-out ones.

Results on 2027-01-02, weighted AUROC over the three external sets, gains over the
base that adds no donors:

  condition                          unrestricted   depth-4
  A1 random donors                        +0.0072   +0.0023
  A2 class-balance-matched                +0.0054   -0.0011
  A3 nearest to the external sets         +0.0360   +0.0188
  B  the external rows themselves         +0.2470   +0.0517

Class balance explains nothing: A2 is no better than A1, and at depth 4 it is
slightly worse than adding nothing. The neighbourhood is real but partial: A3 is
the only condition short of the test rows that moves anything, and it is worth
about a seventh of B at unrestricted capacity and about a third at depth 4. The
rest needs the rows themselves.

Two things to keep in mind when reading this. The base holds 10,295 rows, not
12,620, because the donor pool is held out of every condition alike, so the levels
are not comparable with the paper's Table 2 and only the contrasts within the
experiment are. And A3's donors are 427 blockers of 825, where the external sets
are 75 of 825, so A3 confounds neighbourhood with class balance -- but A2 shows
balance is worth nothing on its own, so the confound does not manufacture A3's gain.
"""
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from repro_from_cardiotox import load_external, load_training_set

RDLogger.DisableLog("rdApp.*")
SEED, N_DONORS = 42, 825
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def arr(s): return np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(x)) for x in s])
def bits(s): return [gen.GetFingerprint(Chem.MolFromSmiles(x)) for x in s]

tr = load_training_set().reset_index(drop=True)
ex = load_external().reset_index(drop=True)
Xtr, ytr = arr(tr.smiles), tr.ACTIVITY.values
Xex = {s: arr(g.smiles) for s, g in ex.groupby("src")}
Yex = {s: g.ACTIVITY.values for s, g in ex.groupby("src")}
ex_bal = ex.ACTIVITY.mean()
print(f"external blocker fraction: {ex_bal:.3f} ({int(ex.ACTIVITY.sum())} of {len(ex)})", flush=True)

# similarity of every training row to the external sets, for A3
tfp, efp = bits(tr.smiles), bits(ex.smiles)
sim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, efp)) for f in tfp])
print(f"training-row similarity to the external sets: max {sim.max():.4f}, mean {sim.mean():.4f}", flush=True)

rng = np.random.default_rng(SEED)
idx_all = np.arange(len(tr))

# A3's donors first: the 825 most similar training rows. The base must exclude
# every donor any condition uses, so the pool is the union of the three donor sets.
a3 = np.argsort(-sim)[:N_DONORS]
a1 = rng.choice(idx_all, N_DONORS, replace=False)
pos_idx = idx_all[ytr == 1]; neg_idx = idx_all[ytr == 0]
n_pos = int(round(ex_bal * N_DONORS))
a2 = np.concatenate([rng.choice(pos_idx, n_pos, replace=False),
                     rng.choice(neg_idx, N_DONORS - n_pos, replace=False)])
print(f"A2 donors: {n_pos} blockers / {N_DONORS - n_pos} non-blockers", flush=True)
print(f"A3 donors: {int(ytr[a3].sum())} blockers, similarity {sim[a3].min():.3f} to {sim[a3].max():.3f}", flush=True)

pool = np.unique(np.concatenate([a1, a2, a3]))
base_mask = np.ones(len(tr), bool); base_mask[pool] = False
print(f"base: {int(base_mask.sum())} rows (donor pool {len(pool)})", flush=True)

def fit_score(X, y, tag, model):
    m = model().fit(X, y)
    out = {s: roc_auc_score(Yex[s], m.predict_proba(Xex[s])[:, 1]) for s in Xex}
    w = sum(len(Yex[s]) * out[s] for s in Xex) / sum(len(Yex[s]) for s in Xex)
    print(f"    {tag:34s} " + "  ".join(f"{s}={out[s]:.4f}" for s in ("pos","neg","new"))
          + f"  weighted={w:.4f}", flush=True)
    return w

for name, model in (("unrestricted forest", lambda: RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)),
                    ("depth-4 forest", lambda: RandomForestClassifier(n_estimators=500, max_depth=4, random_state=SEED, n_jobs=-1))):
    print(f"\n== {name}", flush=True)
    wb = fit_score(Xtr[base_mask], ytr[base_mask], "base (no donors added)", model)
    res = {}
    for tag, don in (("A1 random donors", a1), ("A2 class-balance-matched", a2), ("A3 nearest to the external sets", a3)):
        X = np.vstack([Xtr[base_mask], Xtr[don]]); y = np.concatenate([ytr[base_mask], ytr[don]])
        res[tag] = fit_score(X, y, tag, model)
    Xb = np.vstack([Xtr[base_mask], np.vstack([Xex[s] for s in ("pos","neg","new")])])
    yb = np.concatenate([ytr[base_mask], np.concatenate([Yex[s] for s in ("pos","neg","new")])])
    res["B the external rows themselves"] = fit_score(Xb, yb, "B the external rows themselves", model)
    print(f"  gains over base ({wb:.4f}):", flush=True)
    for k, v in res.items():
        print(f"    {k:34s} {v - wb:+.4f}", flush=True)
