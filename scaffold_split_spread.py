"""How much does the scaffold-split AUROC depend on how the groups are assigned?

The project's scaffold split assigns whole Bemis-Murcko scaffold groups to the
training side largest first, which puts the rarest scaffolds in the test set.
That is one assignment out of many. This script scores it against five random
assignments of the same 6,004 groups.

Measured 2026-12-28 (AUROC, test n = 2,689 in every case):

  largest-first (the project's split)   0.8280   blocker rate 0.394
  random assignment 1                   0.8564   blocker rate 0.502
  random assignment 2                   0.8561   blocker rate 0.508
  random assignment 3                   0.8398   blocker rate 0.496
  random assignment 4                   0.8378   blocker rate 0.509
  random assignment 5                   0.8645   blocker rate 0.488
  random: mean 0.8509, SD 0.0116, range 0.8378-0.8645

So the deterministic split is the pessimistic end of the family, and the spread
between splits (SD 0.012) is larger than the resampling error on any one split
(0.005). The fall from the random-split 0.923 holds either way.

Usage:  python scaffold_split_spread.py
Needs:  rdkit, scikit-learn, pandas  (no PyTDC)
"""

from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from repro_from_cardiotox import featurize, load_external, load_training_set

TEST_FRACTION = 0.2
DRAWS = 5


def main() -> None:
    train, ext = load_training_set(), load_external()
    release = pd.concat(
        [train[["ACTIVITY", "smiles"]], ext[["ACTIVITY", "smiles"]]], ignore_index=True
    )
    X, y = featurize(release.smiles), release.ACTIVITY.values
    print(f"release rows {len(release)}")

    groups = defaultdict(list)
    for i, smi in enumerate(release.smiles):
        groups[MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)].append(i)
    groups = list(groups.values())
    print(f"distinct scaffolds {len(groups)}")
    train_budget = len(release) - int(len(release) * TEST_FRACTION)

    def score(order):
        tr_i, te_i = [], []
        for g in order:
            (tr_i if len(tr_i) + len(g) <= train_budget else te_i).extend(g)
        model = RandomForestClassifier(
            n_estimators=500, n_jobs=-1, random_state=42
        ).fit(X[tr_i], y[tr_i])
        p = model.predict_proba(X[te_i])[:, 1]
        return roc_auc_score(y[te_i], p), len(te_i), y[np.array(te_i)].mean()

    auc, n, prev = score(sorted(groups, key=len, reverse=True))
    print(f"largest-first (the project's split): AUROC {auc:.4f}  n={n}  blocker rate {prev:.3f}")

    rng = np.random.default_rng(0)
    vals = []
    for r in range(DRAWS):
        auc, n, prev = score([groups[i] for i in rng.permutation(len(groups))])
        vals.append(auc)
        print(f"  random assignment {r + 1}: AUROC {auc:.4f}  n={n}  blocker rate {prev:.3f}")
    print(
        f"random: mean {np.mean(vals):.4f}  SD {np.std(vals, ddof=1):.4f}  "
        f"range {min(vals):.4f}-{max(vals):.4f}"
    )


if __name__ == "__main__":
    main()
