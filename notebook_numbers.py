"""Reproduce the figures that live in the notebooks, without TDC.

The notebooks report their numbers from a TDC `hERG_Karim` frame, so they can
only be re-run with a working TDC install and a reachable Harvard Dataverse.
This script rebuilds the same frame from the CardioTox distribution instead --
training file, then `pos`, `neg`, `new`, which is the row order TDC serves --
and re-derives every figure the README quotes from a notebook.

The split is the notebooks' own:
`train_test_split(df, test_size=0.2, stratify=df.Y, random_state=42)`, which
depends on row order alone, so reproducing the order reproduces the split.

Measured 2026-12-30:

  reconstructed release                                   13445 rows, 6718 blockers
  week 1  logP AUROC over the full dataset                0.683
          MW 0.513, TPSA 0.324 (0.676 inverted)
  week 2  split                                           10756 train / 2689 test
          logP AUROC on that test set                     0.702
  week 3  random-split random forest AUROC                0.9233
  README  test rows with a structural twin in train       51 of 2689
          de-duplicated release                           13267 rows
          de-duplicated AUROC                             0.9218 (-0.0016)

The last pair is the one worth having: de-duplicating the release by standard
InChIKey before the split moves AUROC by 0.0016, well inside the 0.0050
resampling error week 2 measures for a single split. The 177 repeated rows
inside the CardioTox training file therefore do not account for the internal
score, which is the claim the README makes.

Usage:  python notebook_numbers.py
Needs:  rdkit, scikit-learn, pandas  (no PyTDC)
"""

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from repro_from_cardiotox import featurize, inchikeys, load_external, load_training_set

RDLogger.DisableLog("rdApp.*")

SEED = 42
TEST_FRACTION = 0.2


def release_frame() -> pd.DataFrame:
    """The TDC frame, rebuilt in TDC's row order and under TDC's column names."""
    train, external = load_training_set(), load_external()
    frame = pd.concat(
        [train[["ACTIVITY", "smiles"]], external[["ACTIVITY", "smiles"]]],
        ignore_index=True,
    )
    return frame.rename(columns={"ACTIVITY": "Y", "smiles": "Drug"})


def descriptors(frame: pd.DataFrame) -> pd.DataFrame:
    mols = [Chem.MolFromSmiles(s) for s in frame.Drug]
    return frame.assign(
        logP=[Descriptors.MolLogP(m) for m in mols],
        MW=[Descriptors.MolWt(m) for m in mols],
        TPSA=[Descriptors.TPSA(m) for m in mols],
    )


def forest_auroc(train: pd.DataFrame, test: pd.DataFrame) -> float:
    model = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED)
    model.fit(featurize(train.Drug), train.Y)
    return roc_auc_score(test.Y, model.predict_proba(featurize(test.Drug))[:, 1])


def split(frame: pd.DataFrame):
    return train_test_split(
        frame, test_size=TEST_FRACTION, stratify=frame.Y, random_state=SEED
    )


def main() -> None:
    df = descriptors(release_frame())
    print(f"reconstructed release: {len(df)} rows, {int(df.Y.sum())} blockers")

    tpsa = roc_auc_score(df.Y, df.TPSA)
    print(
        f"[week 1] full-dataset AUROC — logP {roc_auc_score(df.Y, df.logP):.3f}, "
        f"MW {roc_auc_score(df.Y, df.MW):.3f}, "
        f"TPSA {tpsa:.3f} ({1 - tpsa:.3f} inverted)",
        flush=True,
    )

    train, test = split(df)
    print(
        f"[week 2] split {len(train)} train / {len(test)} test, "
        f"blocker rate {train.Y.mean():.3f} / {test.Y.mean():.3f}",
        flush=True,
    )
    print(
        f"[week 2] logP AUROC on that test set: "
        f"{roc_auc_score(test.Y, test.logP):.3f}",
        flush=True,
    )

    baseline = forest_auroc(train, test)
    print(f"[week 3] random-split random forest AUROC: {baseline:.4f}", flush=True)

    df = df.assign(ik=inchikeys(df.Drug))
    twins = int(df.loc[test.index, "ik"].isin(set(df.loc[train.index, "ik"])).sum())
    print(
        f"[README] test rows with a structural twin in train: {twins} of {len(test)}",
        flush=True,
    )

    deduped = df.drop_duplicates("ik").reset_index(drop=True)
    d_train, d_test = split(deduped)
    deduped_auroc = forest_auroc(d_train, d_test)
    print(f"[README] de-duplicated release: {len(deduped)} rows", flush=True)
    print(
        f"[README] de-duplicated AUROC: {deduped_auroc:.4f} "
        f"({deduped_auroc - baseline:+.4f} against the random split)",
        flush=True,
    )


if __name__ == "__main__":
    main()
