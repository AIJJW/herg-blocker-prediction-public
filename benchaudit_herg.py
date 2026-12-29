"""Run BenchAudit (Schuh, Daniluk & Sieber, Chem. Sci. 17, 17455, 2026) on the
hERG_Karim release reconstructed from the CardioTox distribution.

That audit covers 51 benchmark configurations, 22 of them from TDC, but all 22 are
ADME endpoints: no hERG set, and no toxicity endpoint at all, is among them. This
script points their tool at this one, in three configurations:

  A  the release, random 80/20 split       -- what TDC's get_split() hands a user
  B  train = release as distributed,       test = the 825 CardioTox external rows
  C  train = release minus the 825,        test = the 825 CardioTox external rows

The analyzer and its cleaning path are used unmodified; nothing is patched out.
Case A's split is drawn by BenchAudit's own splitter.

    pip install benchaudit                 # see note below
    python3 benchaudit_herg.py A|B|C

On Python 3.13 the pinned dependency set does not resolve. Installing with
--no-deps and adding rdkit, pandas, pydantic, levenshtein, chembl_structure_pipeline,
pyarrow and useful-rdkit-utils==0.3.12 works; a newer useful-rdkit-utils drops
RingSystemLookup.default and the cleaner will not start. Install `levenshtein`:
without the C extension the pair enumeration falls back to Python and each case
takes hours rather than minutes.

Results on 2026-12-29, benchaudit 2.1, fingerprint radius 2 / 2048 bits,
similarity threshold 0.9:

                                          A          B          C
  rows, train / test                10756/2689  13445/825  12620/825
  duplicate rows (cleaned SMILES)        700       1525        700
  shared structures, train vs test       199        824          7
  mean nearest-neighbour Tanimoto     0.7936     1.0000     0.3731
     standard deviation               0.1962     0.0000     0.1348
  cross train-test label conflicts         9          3          3
  activity cliffs, train x test         3882         84         68

The contamination row counts shared structures, not rows: it is len(set(train) &
set(test)) on cleaned SMILES. Case B is the release as a user receives it, where
every one of the 825 external rows is already in training -- 824 structures, the
825th row being the duplicate -- and the mean nearest neighbour of a test compound
sits at Tanimoto 1.000 with standard deviation 0.
Case C is the same evaluation with them removed, where the nearest neighbour falls
to 0.373: the external sets are far from the training set once they are not in it.
The seven residual matches in C are structures that ChEMBL standardisation merges,
the eight-compound connectivity-block overlap described in the README; the three
cross label conflicts are amitriptyline, cibenzoline and sibutramine.

Case A is the point worth keeping. Audited the way the Chemical Science paper audits
a benchmark -- its own training and test splits, against each other -- the release
is not clean either: 199 structures are shared across that split, sitting on 208 of
the 2689 test rows, 7.7 per cent, against the roughly 1.3 per cent exact leaks that
paper reports for its drug-target test rows. random_split_leak.py prices that leak
at 0.006 to 0.013 AUROC. But the 824 of case B are invisible to that audit.
Contamination that consists of a benchmark absorbing another study's test sets whole
does not show up in a within-benchmark check; it shows up only when the two are put
side by side.
"""
import json
import sys

import pandas as pd

from repro_from_cardiotox import load_external, load_training_set

try:
    from utils.analysis import AnalyzerConfig, SMILESAnalyzer
    from utils.cleaner import SMILESCleaner
    from utils.splitting import split_indices
except ImportError:  # pragma: no cover
    sys.exit("benchaudit is not importable; see the install note in this file's docstring")

SEED = 42


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """BenchAudit's own cleaning path, as its loader applies it (keep_invalid=True)."""
    out = SMILESCleaner(frame.smiles.tolist()).get_data().copy()
    out = out.rename(columns={"smiles": "smiles_clean"})
    out["label_raw"] = frame.ACTIVITY.tolist()
    return out


def configuration(case: str) -> dict:
    train = load_training_set()[["ACTIVITY", "smiles"]]
    external = load_external()[["ACTIVITY", "smiles"]]
    release = pd.concat([train, external], ignore_index=True)

    if case == "A":
        parts = list(split_indices(release.smiles.tolist(), method="random",
                                   fracs=(0.8, 0.0, 0.2), seed=SEED))
        train_idx, test_idx = (parts[0], parts[2]) if len(parts) == 3 else (parts[0], parts[1])
        return {"train": release.iloc[list(train_idx)].reset_index(drop=True),
                "test": release.iloc[list(test_idx)].reset_index(drop=True)}
    if case == "B":
        return {"train": release, "test": external}
    if case == "C":
        return {"train": train, "test": external}
    raise SystemExit("case must be A, B or C")


def main() -> None:
    case = sys.argv[1] if len(sys.argv) > 1 else "B"
    splits = {name: clean(frame) for name, frame in configuration(case).items()}
    cfg = AnalyzerConfig(task_type="classification", typ="tabular",
                         smiles_col="smiles", label_col="ACTIVITY",
                         name=f"hERG_Karim reconstructed, case {case}")
    result = SMILESAnalyzer(cfg).run(splits)
    print(json.dumps(result.summary, indent=2, default=str))


if __name__ == "__main__":
    main()
