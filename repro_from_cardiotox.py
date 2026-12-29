"""Reproduce the clean-vs-dirty comparison from the CardioTox source files alone.

The notebooks in this repository start from the TDC release of `hERG_Karim` and
subtract the 825 external-test rows. This script goes the other way: it builds
both training conditions from the files CardioTox itself distributes, so it needs
no TDC account and no Harvard Dataverse availability.

  clean  = CardioTox training file                      (12,620 rows)
  dirty  = that file + the three external test set files (13,445 rows)

Both are scored on the same three external test sets. Expected output:

  clean  pos  n=  44  AUROC=0.8143  MCC=0.4240  AP=0.9096 (no-skill 0.6818)
  clean  neg  n=  41  AUROC=0.7697  MCC=0.4523  AP=0.4602 (no-skill 0.2683)
  clean  new  n= 740  AUROC=0.7872  MCC=0.1726  AP=0.2418 (no-skill 0.0459)
  dirty  pos  n=  44  AUROC=1.0000  MCC=1.0000  AP=1.0000 (no-skill 0.6818)
  dirty  neg  n=  41  AUROC=1.0000  MCC=1.0000  AP=1.0000 (no-skill 0.2683)
  dirty  new  n= 740  AUROC=1.0000  MCC=1.0000  AP=1.0000 (no-skill 0.0459)

  CardioTox training file: 12620 rows, 6643 blockers / 5977 non-blockers
  union with the 825 external rows: 6718 blockers / 6727 non-blockers
  (both equal the counts reported for the TDC release)

Usage:  python repro_from_cardiotox.py
Needs:  rdkit, scikit-learn, pandas  (no PyTDC)
"""

import io
import tarfile
import urllib.request

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

RDLogger.DisableLog("rdApp.*")

BASE = "https://raw.githubusercontent.com/Abdulk084/CardioTox/master/data/"
EXTERNAL = ["pos", "neg", "new"]  # concatenation order that reproduces TDC's row order
TRAIN_ARCHIVE = "train_validation_cardio_tox_data.tar.xz"
TRAIN_MEMBER = "train_validation_cardio_tox_data.csv"


def fetch(name: str) -> bytes:
    with urllib.request.urlopen(BASE + name) as r:
        return r.read()


def load_training_set() -> pd.DataFrame:
    """The CardioTox training file, shipped in the repository as a .tar.xz archive."""
    with tarfile.open(fileobj=io.BytesIO(fetch(TRAIN_ARCHIVE)), mode="r:xz") as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith(TRAIN_MEMBER))
        df = pd.read_csv(tf.extractfile(member), usecols=["ACTIVITY", "smiles"])
    return df


def load_external() -> pd.DataFrame:
    parts = []
    for tag in EXTERNAL:
        d = pd.read_csv(io.BytesIO(fetch(f"external_test_set_{tag}.csv")))
        d["src"] = tag
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def featurize(smiles, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.array(
        [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles]
    )


def inchikeys(smiles):
    return [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in smiles]


def main() -> None:
    train = load_training_set()
    ext = load_external()

    print(
        f"CardioTox training file: {len(train)} rows, "
        f"{int(train.ACTIVITY.sum())} blockers / {int((train.ACTIVITY == 0).sum())} non-blockers"
    )
    print(
        "union with the 825 external rows: "
        f"{int(train.ACTIVITY.sum() + ext.ACTIVITY.sum())} blockers / "
        f"{int((train.ACTIVITY == 0).sum() + (ext.ACTIVITY == 0).sum())} non-blockers"
    )

    train_keys = inchikeys(train.smiles)
    ext_keys = inchikeys(ext.smiles)
    print(
        f"external rows: {len(ext)}, distinct standard InChIKeys: {len(set(ext_keys))}, "
        f"distinct connectivity blocks: {len({k[:14] for k in ext_keys})}"
    )
    print(
        "overlap with the training file — "
        f"full key: {len(set(ext_keys) & set(train_keys))}, "
        f"connectivity block: {len({k[:14] for k in ext_keys} & {k[:14] for k in train_keys})}"
    )
    dup = len(train_keys) - len(set(train_keys))
    print(f"duplicate structures already inside the training file: {dup} rows\n")

    X_clean, y_clean = featurize(train.smiles), train.ACTIVITY.values
    X_ext, y_ext = featurize(ext.smiles), ext.ACTIVITY.values
    X_dirty = np.vstack([X_clean, X_ext])
    y_dirty = np.concatenate([y_clean, y_ext])

    conditions = {"clean": (X_clean, y_clean), "dirty": (X_dirty, y_dirty)}
    models = {
        "random forest": lambda: RandomForestClassifier(
            n_estimators=500, n_jobs=-1, random_state=42
        ),
        "logistic regression": lambda: LogisticRegression(max_iter=3000),
    }

    for model_name, make in models.items():
        print(f"== {model_name}")
        for tag, (X, y) in conditions.items():
            model = make().fit(X, y)
            scored = ext.assign(p=model.predict_proba(X_ext)[:, 1])
            for src in EXTERNAL:
                g = scored[scored.src == src]
                auroc = roc_auc_score(g.ACTIVITY, g.p)
                mcc = matthews_corrcoef(g.ACTIVITY, (g.p >= 0.5).astype(int))
                ap = average_precision_score(g.ACTIVITY, g.p)
                print(
                    f"  {tag:5s} {src:4s} n={len(g):4d}  AUROC={auroc:.4f}  MCC={mcc:.4f}"
                    f"  AP={ap:.4f} (no-skill {g.ACTIVITY.mean():.4f})"
                )


if __name__ == "__main__":
    main()
