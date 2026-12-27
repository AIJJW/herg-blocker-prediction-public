"""How much of the 825 external rows has to leak before the score moves.

Same model and featurisation as `repro_from_cardiotox.py`, whose loaders this
script reuses; the only thing that changes is what fraction of the 825 external
test rows is added to the 12,620 training rows. Intermediate fractions are
averaged over three random draws.

Measured 2026-12-27 (AUROC):

  fraction added   test I (44)   test II (41)   test III (740)
  0.00                 0.8143        0.7697           0.7872
  0.25                 0.9206        0.8561           0.8633
  0.50                 0.9635        0.9369           0.9543
  0.75                 0.9960        0.9717           0.9869
  1.00                 1.0000        1.0000           1.0000

The inflation is graded rather than a threshold effect, so a study that merges
the release with other sources, and absorbs only part of an external test set,
is not protected by the partial nature of the overlap.

Usage:  python partial_overlap_curve.py
Needs:  rdkit, scikit-learn, pandas  (no PyTDC)
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from repro_from_cardiotox import EXTERNAL, featurize, load_external, load_training_set

FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
DRAWS = 3  # at the intermediate fractions; 0 and 1 are deterministic


def main() -> None:
    train, ext = load_training_set(), load_external()
    X_train, y_train = featurize(train.smiles), train.ACTIVITY.values
    X_ext, y_ext = featurize(ext.smiles), ext.ACTIVITY.values
    rng = np.random.default_rng(0)

    print("fraction of the 825 external rows added to training -> AUROC")
    print(f"{'frac':>6} {'added':>6} " + " ".join(f"{s:>9}" for s in EXTERNAL))

    for frac in FRACTIONS:
        scores = {s: [] for s in EXTERNAL}
        n_added = int(round(frac * len(y_ext)))
        for _ in range(DRAWS if 0 < frac < 1 else 1):
            if n_added == 0:
                X, y = X_train, y_train
            else:
                take = rng.choice(len(y_ext), n_added, replace=False)
                X = np.vstack([X_train, X_ext[take]])
                y = np.concatenate([y_train, y_ext[take]])
            model = RandomForestClassifier(
                n_estimators=500, n_jobs=-1, random_state=42
            ).fit(X, y)
            scored = ext.assign(p=model.predict_proba(X_ext)[:, 1])
            for src, g in scored.groupby("src"):
                scores[src].append(roc_auc_score(g.ACTIVITY, g.p))
        row = " ".join(f"{np.mean(scores[s]):>9.4f}" for s in EXTERNAL)
        print(f"{frac:>6.2f} {n_added:>6} {row}")


if __name__ == "__main__":
    main()
