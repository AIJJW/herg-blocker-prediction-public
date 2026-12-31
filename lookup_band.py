"""How far a lookup table could reproduce hERG-LTN's External Test-1 accuracy.

hERG-LTN reports 0.931 accuracy on CardioTox External Test-1 (44 rows, 43
distinct structures). Every one of those structures is inside UnihERG_DB, and
the released notebooks train on all 20,409 rows of it, so the labels are
available to the model at training time. This script asks the narrow question
that follows: if a model did nothing but look each test compound up in its
training data, what accuracy could it reach?

The answer is a band, not a number, because some structures carry both labels
in the training data. A test row whose training label agrees is reproduced; one
that appears under both labels is reproduced in the best case; one whose
training label is the opposite is wrong under any lookup. The band is therefore

    lower = agreeing / 44        upper = (agreeing + ambiguous) / 44

The band depends on the identifier, because connectivity blocks merge
stereoisomers and tautomers that the full key separates.

Measured 2026-12-31 (same files and hashes as uniherg_membership.py):

  of the 44 rows          agreeing  ambiguous  contradicting  absent   band
  connectivity block            37          5              2       0   0.841 to 0.955
  full standard InChIKey        42          0              2       0   0.955

  hERG-LTN reports 0.931, which is inside the block-level band and just
  below the point the full key gives. The same 2 rows carry the opposite
  label in the training data under either identifier, so no lookup reaches 1.

This bounds what lookup could produce. It is not a claim that the model did
look anything up, and no conclusion about intent is drawn from it.

Usage:  python lookup_band.py
Needs:  rdkit, pandas  (no PyTDC)
"""

import collections
import io
import urllib.request

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
SPLIT_ID = "1h50NaawZZDOazdXadwSLG7YVKdsF_Y8p"
CARDIOTOX = "https://raw.githubusercontent.com/Abdulk084/CardioTox/master/data/"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


def key(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(mol) if mol else None


def main() -> None:
    db = pd.read_csv(io.BytesIO(fetch(DRIVE.format(SPLIT_ID))))
    print("UnihERG_DB columns:", list(db.columns))
    label_col = next(c for c in db.columns if c.lower() in {"classes", "label", "y", "activity", "class", "target"})
    print(f"using '{label_col}' as the training label\n")

    db["k"] = [key(s) for s in db.std_smiles]
    by_key, by_block = collections.defaultdict(set), collections.defaultdict(set)
    for k, y in zip(db.k, db[label_col]):
        if k:
            by_key[k].add(int(y))
            by_block[k[:14]].add(int(y))

    test = pd.read_csv(io.BytesIO(fetch(CARDIOTOX + "external_test_set_pos.csv")))
    test_label = next(c for c in test.columns if c.lower() in {"activity", "y", "label", "class"})

    n = len(test)
    print(f"External Test-1: {n} rows, {test[test_label].sum()} blockers\n")
    for how, table, cut in (("full standard InChIKey", by_key, 27), ("connectivity block", by_block, 14)):
        tally = collections.Counter()
        for s, y in zip(test.smiles, test[test_label]):
            k = key(s)
            seen = table.get(k[:cut], set()) if k else set()
            if not seen:
                tally["absent"] += 1
            elif len(seen) > 1:
                tally["ambiguous"] += 1
            elif int(y) in seen:
                tally["agreeing"] += 1
            else:
                tally["contradicting"] += 1
        lower = tally["agreeing"] / n
        upper = (tally["agreeing"] + tally["ambiguous"]) / n
        print(f"  matching on {how}")
        for name in ("agreeing", "ambiguous", "contradicting", "absent"):
            print(f"    {name:<14} {tally[name]:>3}")
        print(f"    band {lower:.3f} to {upper:.3f}   ({tally['contradicting']} rows wrong under any lookup)\n")
    print("  hERG-LTN reports 0.931")


if __name__ == "__main__":
    main()
