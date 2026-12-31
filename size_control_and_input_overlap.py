"""Two checks a reader of Table 2 is entitled to ask for.

Table 2 compares a model trained on 12,620 rows with one trained on 13,445. The
second has the 825 external test rows in it, which is the point; it also has 825
more rows, which is not. And the whole comparison rests on the excluded condition
being clean at the level the model actually sees, which is a Morgan fingerprint
and not an InChIKey.

  1. SIZE. What are 825 training rows worth at this size, when they are NOT the
     test rows? Dropping 825 rows at random from the excluded training set and
     rescoring gives the marginal value of that many rows. If it is small, the
     gap in Table 2 is the overlap and not the growth.

  2. INPUT-LEVEL OVERLAP. `featurize` builds Morgan fingerprints through
     `GetMorganGenerator(radius=..., fpSize=...)`, whose `includeChirality`
     defaults to False. Two structures that a 27-character InChIKey separates by
     stereochemistry alone would then reach the model as the same vector, and
     removing rows by InChIKey would not have removed them. This script looks for
     exactly that: an external compound whose fingerprint occurs anywhere in the
     excluded training set, with chirality off and again with it on, plus the
     nearest-neighbour Tanimoto of every external compound against that set.

Measured 2026-12-31 (radius 2, 2048 bits, random_state 42):

  input-level overlap, external (825) vs excluded training (12,620)
    exact fingerprint matches, includeChirality=False : 0
    exact fingerprint matches, includeChirality=True  : 0
    nearest-neighbour Tanimoto  max 0.6977  mean 0.3667
    at or above 0.99: 0     at or above 0.90: 0     at or above 0.80: 0

  So the excluded condition carries no duplicate of a test compound at the level
  the model sees, and no near-duplicate either. The mean is close to the 0.373
  BenchAudit 2.1 reports for the same comparison through its own cleaning path,
  which is a different pipeline reaching the same figure.

  size control, AUROC on the three external sets
    12,620 rows (excluded)            I 0.8143   II 0.7697   III 0.7872
    11,795 rows, 825 dropped at random, five draws
                                      I 0.8224   II 0.7527   III 0.7797  (mean)
                                        sd 0.0150    sd 0.0124    sd 0.0065
    marginal value of 825 rows        I -0.0081  II +0.0170  III +0.0075

  Adding 825 rows that are not the test rows is worth under 0.02 and is not even
  consistent in sign. Adding the 825 that ARE the test rows is worth +0.186,
  +0.230 and +0.213, between thirteen and twenty-eight times as much. The two
  conditions in Table 2 differ in what those rows are, not in how many.

Usage:  python size_control_and_input_overlap.py
Needs:  rdkit, scikit-learn, pandas, numpy  (no PyTDC)
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import DataStructs, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from repro_from_cardiotox import (
    EXTERNAL,
    inchikeys,
    load_external,
    load_training_set,
)

SEED = 42
RADIUS = 2
N_BITS = 2048
DRAWS = 5


def _generator(chirality: bool):
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=RADIUS, fpSize=N_BITS, includeChirality=chirality
    )


def _matrix(smiles, chirality: bool) -> np.ndarray:
    gen = _generator(chirality)
    return np.array(
        [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles],
        dtype=np.uint8,
    )


def _bitvects(smiles, chirality: bool):
    gen = _generator(chirality)
    return [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def excluded_training_set():
    """The TDC release minus every row matching an external file by full key."""
    train = load_training_set().copy()
    external = load_external().copy()
    train["key"] = inchikeys(train.smiles)
    external["key"] = inchikeys(external.smiles)
    keep = ~train.key.isin(set(external.key))
    return train[keep].reset_index(drop=True), external


def input_level_overlap(excluded, external) -> None:
    print("== input-level overlap, external vs excluded training")
    for chirality in (False, True):
        left = _matrix(excluded.smiles, chirality)
        right = _matrix(external.smiles, chirality)
        index: dict[bytes, list[int]] = {}
        for i, row in enumerate(left):
            index.setdefault(row.tobytes(), []).append(i)
        hits = [
            (j, index[row.tobytes()])
            for j, row in enumerate(right)
            if row.tobytes() in index
        ]
        label = "includeChirality=%-5s" % chirality
        print(f"   {label}  exact fingerprint matches: {len(hits)}")
        for j, rows in hits:
            theirs = int(external.ACTIVITY.iloc[j])
            ours = {int(excluded.ACTIVITY.iloc[i]) for i in rows}
            agree = "same label" if ours == {theirs} else f"labels {sorted(ours)} vs {theirs}"
            print(f"       external row {j} ({external.src.iloc[j]}): {agree}")

    reference = _bitvects(excluded.smiles, False)
    nearest = np.array(
        [
            max(DataStructs.BulkTanimotoSimilarity(query, reference))
            for query in _bitvects(external.smiles, False)
        ]
    )
    print(
        f"   nearest-neighbour Tanimoto  max {nearest.max():.4f}  mean {nearest.mean():.4f}"
    )
    for cut in (0.99, 0.90, 0.80):
        print(f"     at or above {cut:.2f}: {int((nearest >= cut).sum())}")


def _auroc_by_set(X_train, y_train, X_external, external, seed=SEED) -> dict:
    model = RandomForestClassifier(
        n_estimators=500, random_state=seed, n_jobs=-1
    ).fit(X_train, y_train)
    scores = {}
    for name in EXTERNAL:
        mask = (external.src == name).values
        probabilities = model.predict_proba(X_external[mask])[:, 1]
        scores[name] = roc_auc_score(external.ACTIVITY.values[mask], probabilities)
    return scores


def size_control(excluded, external) -> None:
    print("\n== size control: what are 825 training rows worth when they are not the test rows?")
    X = _matrix(excluded.smiles, False)
    y = excluded.ACTIVITY.values
    X_external = _matrix(external.smiles, False)

    full = _auroc_by_set(X, y, X_external, external)
    print("   12,620 rows (excluded)   " + "  ".join(f"{n} {full[n]:.4f}" for n in EXTERNAL))

    rng = np.random.default_rng(SEED)
    drawn: dict[str, list[float]] = {n: [] for n in EXTERNAL}
    for draw in range(DRAWS):
        keep = rng.permutation(len(excluded))[: len(excluded) - 825]
        scores = _auroc_by_set(X[keep], y[keep], X_external, external)
        for name in EXTERNAL:
            drawn[name].append(scores[name])
        print(
            f"   11,795 rows, draw {draw + 1}     "
            + "  ".join(f"{n} {scores[n]:.4f}" for n in EXTERNAL)
        )

    print("\n   marginal value of 825 rows that are not the test rows")
    for name in EXTERNAL:
        mean = float(np.mean(drawn[name]))
        print(
            f"     {name:>4}: {mean:.4f} -> {full[name]:.4f}   "
            f"{full[name] - mean:+.4f}   (sd {np.std(drawn[name]):.4f})"
        )
    print("\n   for comparison, the 825 rows that ARE the test rows are worth")
    print("     pos +0.186   neg +0.230   new +0.213   (Table 2)")


def main() -> None:
    excluded, external = excluded_training_set()
    print(f"excluded training rows {len(excluded)}   external rows {len(external)}\n")
    input_level_overlap(excluded, external)
    size_control(excluded, external)


if __name__ == "__main__":
    main()
