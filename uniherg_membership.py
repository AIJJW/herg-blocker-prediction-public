"""Which benchmark compounds are inside UnihERG_DB, and how its split file flags them.

UnihERG_DB is the training database of hERG-LTN (Hossain, Al Abir and Chen).
Both files below are public in the Dataset folder linked from that project's
repository; this script downloads them and checks two benchmarks against them.

  final-herg.csv        SHA-256 614b5ee13b49854eca51a307ca67317f44ac34abdb12ca3095191cd4eaea00ed
  final-herg-split.csv  SHA-256 3ca67d685a89fb7b39caed4debd8427e591d3f3e5a0a9b1279276541cabef0ad

Measured 2026-12-28 (hashes above verified on download):

  UnihERG_DB: 20,409 rows, 19,571 distinct standard InChIKeys,
              16,551 distinct connectivity blocks; split flags 16,327 / 4,082

  CardioTox External Test-1 (44 rows, 43 distinct structures)
    by connectivity block: 43 of 43 present, over 64 rows, 51 flagged train
    by full standard InChIKey: 43 of 43 present, over 46 rows, 34 flagged train

  CToxPred hERG-70 (473 rows, 472 distinct blocks, 473 distinct full keys)
    by connectivity block: 321 of 472 (68.0%), over 438 rows, 345 flagged train
    by full standard InChIKey: 301 of 473 (63.6%), over 322 rows, 249 flagged train

  CToxPred hERG-60 (250 rows, 249 distinct blocks)
    by connectivity block: 213 of 249 (85.5%), over 256 rows, 205 flagged train
    by full standard InChIKey: 201 of 250 (80.4%), over 208 rows, 162 flagged train

The split flags are not what decides exposure. All six training notebooks in the
hERG-LTN repository build their training stream from the whole feature matrix,
20,409 rows, and never reference the train_test_split column; the stream they
call test is a 1,000-row random draw from that same matrix.

Usage:  python uniherg_membership.py
Needs:  rdkit, pandas  (no PyTDC)
"""

import hashlib
import io
import urllib.request

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
SPLIT_ID = "1h50NaawZZDOazdXadwSLG7YVKdsF_Y8p"
SPLIT_SHA = "3ca67d685a89fb7b39caed4debd8427e591d3f3e5a0a9b1279276541cabef0ad"
CTOXPRED = "https://raw.githubusercontent.com/issararab/CToxPred/main/data/raw/hERG/"
CARDIOTOX = "https://raw.githubusercontent.com/Abdulk084/CardioTox/master/data/"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


def inchikeys(smiles):
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToInchiKey(mol) if mol else None)
    return out


def report(name: str, keys: set, db: pd.DataFrame, n_rows: int) -> None:
    blocks = {k[:14] for k in keys}
    print(f"{name}: {n_rows} rows, {len(keys)} distinct full keys, {len(blocks)} distinct blocks")
    for label, column, reference in (
        ("connectivity block", "b", blocks),
        ("full standard InChIKey", "k", keys),
    ):
        hit = db[db[column].isin(reference)]
        flags = hit.train_test_split.value_counts().to_dict()
        print(
            f"   by {label}: {hit[column].nunique()} of {len(reference)} present "
            f"({hit[column].nunique() / len(reference) * 100:.1f}%), over {len(hit)} rows, "
            f"{flags.get(0, 0)} flagged train"
        )
    print()


def main() -> None:
    raw = fetch(DRIVE.format(SPLIT_ID))
    digest = hashlib.sha256(raw).hexdigest()
    print(f"final-herg-split.csv SHA-256 {digest}")
    print("  matches the published file\n" if digest == SPLIT_SHA else "  DOES NOT MATCH\n")

    db = pd.read_csv(io.BytesIO(raw))
    db["k"] = inchikeys(db.std_smiles)
    db["b"] = db.k.str[:14]
    print(
        f"UnihERG_DB: {len(db)} rows, {db.k.nunique()} distinct full keys, "
        f"{db.b.nunique()} distinct blocks; split flags "
        f"{db.train_test_split.value_counts().to_dict()}\n"
    )

    pos = pd.read_csv(io.BytesIO(fetch(CARDIOTOX + "external_test_set_pos.csv")))
    report("CardioTox External Test-1", {k for k in inchikeys(pos.smiles) if k}, db, len(pos))

    for name, fn in (("CToxPred hERG-70", "eval_set_herg_70.csv"), ("CToxPred hERG-60", "eval_set_herg_60.csv")):
        ev = pd.read_csv(io.BytesIO(fetch(CTOXPRED + fn)))
        report(name, set(ev["InChl Key"].dropna()), db, len(ev))


if __name__ == "__main__":
    main()
