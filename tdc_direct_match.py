"""The decomposition checked against the TDC release itself, not a reconstruction.

repro_from_cardiotox.py rebuilds the release from the CardioTox distribution,
which tests the claim from one side only. This tests it from the other: it reads
the release as a user receives it and asks whether the 825 external rows are in it.

Harvard Dataverse, which TDC serves the file from, refused this network with HTTP
429 throughout, so the release is read from the scikit-fingerprints/TDC_herg_karim
mirror on Hugging Face. Its SHA-256 is
36ff7277fa2b718e1d42cc69d6d4f13cacadfbe8c040131e7fddc694a4964380; check it before
relying on the result, and check it against the Dataverse file if you can reach
that host.

Results on 2027-01-01:

  release 13,445 rows, 6,718 blockers / 6,727 non-blockers, 0 parse failures
  13,267 distinct full standard InChIKeys
  present in the release: 44 of 44, 41 of 41, 740 of 740
  rows matching an external key: 825
  remainder: 12,620 rows over 12,443 distinct keys
  versus the CardioTox training file: 0 keys in either alone, 0 label conflicts,
    the same 177 duplicate rows, identical multiplicity vectors,
    class counts 6,643 / 5,977 on both sides
"""
import pandas as pd
from collections import Counter
from rdkit import Chem, RDLogger
from repro_from_cardiotox import load_external, load_training_set

RDLogger.DisableLog("rdApp.*")
def keys(smis):
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        out.append(None if m is None else Chem.MolToInchiKey(m))
    return out

MIRROR = ("https://huggingface.co/datasets/scikit-fingerprints/TDC_herg_karim/"
          "resolve/main/tdc_herg_karim.csv")
rel = pd.read_csv(MIRROR)
print("release rows:", len(rel), "| label counts:", dict(Counter(rel.Y)))
rel["key"] = keys(rel.SMILES)
print("parse failures in release:", rel.key.isna().sum())
print("distinct full keys:", rel.key.nunique(), "| distinct blocks:", rel.key.str[:14].nunique())

ex = load_external(); ex["key"] = keys(ex.smiles)
tr = load_training_set(); tr["key"] = keys(tr.smiles)
print("external rows:", len(ex), "| training file rows:", len(tr))

print("\n-- per external set, present in the release by full key")
for src, g in ex.groupby("src"):
    hit = g.key.isin(set(rel.key)).sum()
    print(f"   {src:4s} {hit} of {len(g)}")

exk = set(ex.key)
mask = rel.key.isin(exk)
print(f"\nrelease rows matching an external key: {int(mask.sum())}")
rem = rel[~mask]
print(f"remainder after removal: {len(rem)} rows, {rem.key.nunique()} distinct keys")

# remainder vs the CardioTox training file, both directions
rk, tk = set(rem.key), set(tr.key)
print(f"keys in remainder only: {len(rk - tk)} | in training file only: {len(tk - rk)} | shared: {len(rk & tk)}")
lab_r = dict(zip(rem.key, rem.Y)); lab_t = dict(zip(tr.key, tr.ACTIVITY))
conflict = [k for k in rk & tk if lab_r[k] != lab_t[k]]
print(f"shared keys with a different label: {len(conflict)}")
mr, mt = Counter(rem.key), Counter(tr.key)
print(f"duplicate rows in remainder: {len(rem) - rem.key.nunique()} | in training file: {len(tr) - tr.key.nunique()}")
print(f"multiplicity vectors identical: {mr == mt}")
print(f"remainder label counts: {dict(Counter(rem.Y))} | training file: {dict(Counter(tr.ACTIVITY))}")
