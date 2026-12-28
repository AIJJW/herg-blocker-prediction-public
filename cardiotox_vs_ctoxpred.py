"""Overlap between the CardioTox training file and the CToxPred evaluation sets.

Arab et al. (CToxPred, JCIM 64(7):2515-2527, 2024; bioRxiv 2023.08.15.553429)
report that "the training data used to construct the CardioTox model had a 40%
overlap with the hERG-70 dataset and a 68% overlap with the hERG-60 dataset",
and infer a positive bias in the figures CardioTox reports on those sets. This
script reproduces those overlaps from the two repositories' released files.

Measured 2026-12-28, matching by full standard InChIKey:

  hERG-70 (473 distinct keys): 185 in the CardioTox training file (39.1%),
                               187 in the TDC release (39.5%)
  hERG-60 (250 distinct keys): 167 in the CardioTox training file (66.8%),
                               169 in the TDC release (67.6%)

The connectivity-block figures are 45.7% and 74.4% against the training file.
Note what this is not: Arab et al. report overlap with evaluation sets they
assembled themselves, and say nothing about the three external test sets of the
CardioTox study or about the TDC release.

Usage:  python cardiotox_vs_ctoxpred.py
Needs:  rdkit, pandas, git  (no PyTDC)
"""

import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from repro_from_cardiotox import inchikeys, load_external, load_training_set

CTOXPRED = "https://github.com/issararab/CToxPred"
EVAL_FILES = {"hERG-70": "eval_set_herg_70.csv", "hERG-60": "eval_set_herg_60.csv"}


def fetch_eval_sets(workdir: Path) -> dict:
    subprocess.run(
        ["git", "clone", "--depth", "1", "--quiet", CTOXPRED, str(workdir / "CToxPred")],
        check=True,
    )
    base = workdir / "CToxPred" / "data" / "raw" / "hERG"
    return {name: pd.read_csv(base / fn) for name, fn in EVAL_FILES.items()}


def main() -> None:
    train, ext = load_training_set(), load_external()
    train_keys = {k for k in inchikeys(train.smiles) if k}
    release_keys = train_keys | {k for k in inchikeys(ext.smiles) if k}
    print(f"CardioTox training file: {len(train_keys)} distinct standard InChIKeys")
    print(f"TDC release (training + 825): {len(release_keys)} distinct\n")

    with tempfile.TemporaryDirectory() as tmp:
        for name, frame in fetch_eval_sets(Path(tmp)).items():
            keys = set(frame["InChl Key"].dropna())  # the column is spelt this way upstream
            blocks = {k[:14] for k in keys}
            for label, reference in (("CardioTox training file", train_keys), ("TDC release", release_keys)):
                full = len(keys & reference)
                blk = len(blocks & {k[:14] for k in reference})
                print(
                    f"{name} ({len(keys)} keys) in the {label}: "
                    f"{full} ({full / len(keys) * 100:.1f}%) by full key, "
                    f"{blk} ({blk / len(keys) * 100:.1f}%) by connectivity block"
                )
            print()


if __name__ == "__main__":
    main()
