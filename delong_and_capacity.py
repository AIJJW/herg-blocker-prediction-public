"""Is the clean-vs-dirty gap significant, and how much of it is memorisation?

`repro_from_cardiotox.py` reports AUROC 1.0000 for every dirty condition. Two
questions that number cannot answer on its own:

  1. Is the clean-vs-dirty difference larger than the sampling noise of these
     small test sets?  Table 2 of the manuscript used a single-AUC standard error
     (Hanley-McNeil), which ignores that both scores come from the SAME molecules.
     The paired test for that is DeLong's; it is implemented here and nowhere
     else in this repository.

  2. A random forest at unlimited depth can store individual training rows, so
     1.0000 is the ceiling of memorisation rather than a measurement of leakage.
     This script walks a ladder of model families of decreasing capacity to
     memorise, and reports the gap at each rung. The diagnostic that says whether
     a rung still memorises is `train AUROC`: a family that reproduces its own
     training labels far better than held-out ones is fitting rows, not structure.

Measured 2026-12-30 (radius 2, random_state 42; gaps are n-weighted over the
three external sets, rungs ordered by how much each still memorises):

  family                      bits   train AUROC (dirty)       gap
  RF unlimited depth          2048                0.9999   +0.2122
  1-NN (pure lookup)          2048                0.9946   +0.3186
  logistic regression C=1     2048                0.9402   +0.1867
  RF max_depth=8              2048                0.8557   +0.0872
  RF max_depth=4              2048                0.7828   +0.0429
  logistic regression C=0.01   256                0.7756   +0.0314

The gap follows the capacity to memorise rather than the information added: at
2,048 bits the logistic regression's gap falls from +0.1867 to +0.0168 as C goes
from 1 to 0.0003, with the same features and the same rows.

  C=0.0003  train AUROC=0.7676  gap=+0.0168
  C=0.001   train AUROC=0.7985  gap=+0.0225
  C=0.01    train AUROC=0.8688  gap=+0.0566
  C=0.1     train AUROC=0.9193  gap=+0.1241
  C=1       train AUROC=0.9402  gap=+0.1867

The two rungs that no longer reproduce their own training labels much better than
held-out ones agree on +0.03 to +0.04 AUROC. That is the part of the inflation
that survives when a model cannot look the answer up, and it is roughly a fifth
of the +0.21 the unrestricted forest shows.

1.0000 is reached by the unrestricted forest AND by a 1-nearest-neighbour lookup,
which does nothing but return a training row. A ceiling two unrelated families hit
exactly is a property of the evaluation, not a measurement of either model.

Significance comes from the small sets unevenly. At the non-memorising rungs the
gap on test I (n=44) is not separable from zero (p=0.25 for the regularised
logistic regression, p=0.050 for max_depth=4); test III (n=740) carries it
(p=6.6e-04 and p=6.1e-08). The same ordering holds for the sizes: the standard
error on 44 molecules is 0.02 to 0.07, which is the width of the effect itself.

Usage:  python delong_and_capacity.py
Needs:  rdkit, scikit-learn, pandas, scipy  (no PyTDC)

Runs on scikit-learn before and after 1.10, which renamed LogisticRegression's `C`
to `alpha = 1 / C`; see `_logreg` below. The regularisation strengths are labelled
by C throughout, since that is what the table above reports.
"""

import inspect

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from repro_from_cardiotox import EXTERNAL, featurize, load_external, load_training_set

SEED = 42


# --- DeLong's paired test, after Sun and Xu, IEEE SPL 21(11):1389, 2014 --------


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def delong_test(y_true, score_a, score_b):
    """Two-sided paired comparison of two AUROCs on the same labels.

    Returns (auc_a, auc_b, standard error of the difference, z, p). The variance
    is zero only if both score vectors order the molecules identically; the caller
    gets nan for z and p in that case rather than a division by zero.
    """
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="mergesort")  # positives first
    m = int(y_true.sum())
    n = len(y_true) - m
    preds = np.vstack([np.asarray(score_a)[order], np.asarray(score_b)[order]])

    tx = np.vstack([_midrank(row[:m]) for row in preds])
    ty = np.vstack([_midrank(row[m:]) for row in preds])
    tz = np.vstack([_midrank(row) for row in preds])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n

    contrast = np.array([[1.0, -1.0]])
    var = float(np.asarray(contrast @ cov @ contrast.T).ravel()[0])
    if var <= 0:
        return aucs[0], aucs[1], float("nan"), float("nan"), float("nan")
    z = float((aucs[0] - aucs[1]) / np.sqrt(var))
    return aucs[0], aucs[1], float(np.sqrt(var)), z, float(2 * stats.norm.sf(abs(z)))


# --- the capacity ladder -------------------------------------------------------


def _rf(**kw):
    return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED, **kw)


# scikit-learn 1.10 deprecated LogisticRegression's `C` in favour of `alpha = 1 / C`
# and removes it in 1.14, while versions before 1.10 do not accept `alpha`. Probe the
# signature once and pass whichever this install takes, so the script runs on both and
# stops emitting a FutureWarning per fit. The two are the same model: on this project's
# own data, every C in SWEEP_C and its matching alpha give coefficient vectors and
# external-set probabilities that agree exactly, at 256 and at 2,048 bits.
_TAKES_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def _logreg(C: float = 1.0, **kw):
    """Logistic regression at inverse-regularisation strength `C`, either spelling."""
    strength = {"alpha": 1.0 / C} if _TAKES_ALPHA else {"C": C}
    return LogisticRegression(max_iter=5000, random_state=SEED, **strength, **kw)


# (label, fingerprint width, constructor). Ordered as in the docstring table.
FAMILIES = [
    ("RF unlimited depth", 2048, _rf),
    ("1-NN (pure lookup)", 2048, lambda: KNeighborsClassifier(1, metric="jaccard")),
    ("logistic regression C=1", 2048, lambda: _logreg(1.0)),
    ("RF max_depth=8", 2048, lambda: _rf(max_depth=8)),
    ("RF max_depth=4", 2048, lambda: _rf(max_depth=4)),
    ("logistic regression C=0.01", 256, lambda: _logreg(0.01)),
]

# The regularisation sweep behind the claim that the gap is a capacity effect.
SWEEP_C = [0.0003, 0.001, 0.01, 0.1, 1.0]


def main() -> None:
    train, ext = load_training_set(), load_external()
    y_clean, y_ext = train.ACTIVITY.values, ext.ACTIVITY.values
    y_dirty = np.concatenate([y_clean, y_ext])

    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def features(bits: int):
        if bits not in cache:
            X_clean = featurize(train.smiles, n_bits=bits)
            X_ext = featurize(ext.smiles, n_bits=bits)
            cache[bits] = (X_clean, X_ext, np.vstack([X_clean, X_ext]))
        return cache[bits]

    rows = []
    print("== capacity ladder")
    for label, bits, make in FAMILIES:
        X_clean, X_ext, X_dirty = features(bits)
        fitted = {}
        for tag, X, y in (("clean", X_clean, y_clean), ("dirty", X_dirty, y_dirty)):
            fitted[tag] = make().fit(X, y)
        train_auc = roc_auc_score(y_dirty, fitted["dirty"].predict_proba(X_dirty)[:, 1])

        print(f"  {label}  ({bits} bits, train AUROC on its own rows {train_auc:.4f})")
        scored_clean = fitted["clean"].predict_proba(X_ext)[:, 1]
        scored_dirty = fitted["dirty"].predict_proba(X_ext)[:, 1]
        for src in EXTERNAL:
            mask = (ext.src == src).values
            yt = y_ext[mask]
            a_dirty, a_clean, se, z, p = delong_test(
                yt, scored_dirty[mask], scored_clean[mask]
            )
            rows.append(
                dict(family=label, bits=bits, src=src, n=int(mask.sum()),
                     train_auc=train_auc, auc_clean=a_clean, auc_dirty=a_dirty,
                     gap=a_dirty - a_clean, se=se, p=p)
            )
            print(
                f"    {src:4s} n={int(mask.sum()):4d}  clean={a_clean:.4f}  dirty={a_dirty:.4f}"
                f"  gap={a_dirty - a_clean:+.4f}  SE={se:.4f}  p={p:.2e}"
            )

    table = pd.DataFrame(rows)
    print("\n== n-weighted gap by family")
    for label, _, _ in FAMILIES:
        g = table[table.family == label]
        print(f"  {label:28s} {np.average(g.gap, weights=g.n):+.4f}"
              f"   (train AUROC {g.train_auc.iloc[0]:.4f})")

    print("\n== regularisation sweep, 2048 bits: the gap follows the capacity")
    X_clean, X_ext, X_dirty = features(2048)
    for C in SWEEP_C:
        fits = {
            tag: _logreg(C).fit(X, y)
            for tag, X, y in (("clean", X_clean, y_clean), ("dirty", X_dirty, y_dirty))
        }
        train_auc = roc_auc_score(y_dirty, fits["dirty"].predict_proba(X_dirty)[:, 1])
        sc = fits["clean"].predict_proba(X_ext)[:, 1]
        sd = fits["dirty"].predict_proba(X_ext)[:, 1]
        gaps, weights = [], []
        for src in EXTERNAL:
            mask = (ext.src == src).values
            a_dirty, a_clean, *_ = delong_test(y_ext[mask], sd[mask], sc[mask])
            gaps.append(a_dirty - a_clean)
            weights.append(int(mask.sum()))
        print(f"  C={C:<7g} train AUROC={train_auc:.4f}  "
              f"gap={np.average(gaps, weights=weights):+.4f}")


if __name__ == "__main__":
    main()
