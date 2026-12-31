"""Is the TDC release *exactly* the CardioTox training set plus the three test sets?

Counts agreeing is not identity. 13,445 = 12,620 + 44 + 41 + 740 would hold for any
three files of those sizes, and 6,643 / 5,977 in the remainder would hold for any
12,620 rows in that proportion. This script closes that step: it matches the release
against the external files, removes what matches, and then compares the remainder
against the CardioTox training file in BOTH directions, by full 27-character
InChIKey, on structures, on labels and on row multiplicity.

Provenance of the release file. TDC serves `hERG_Karim` from Harvard Dataverse
(PyTDC 1.1.15, `tdc/metadata.py` name2id "herg_karim": 6822246, fetched from
https://dataverse.harvard.edu/api/access/datafile/6822246). That host refuses
some networks with HTTP 429 for long stretches, so this script takes the file as
an argument and will accept either the Dataverse `.tab` or a mirror. The mirror
used on 2026-12-31 was the scikit-fingerprints copy on Hugging Face,
`scikit-fingerprints/TDC_herg_karim`, file `tdc_herg_karim.csv`, repository sha
45f34ddbd456ba0ae7770c0f6f9bb15c5be76860, file SHA-256
36ff7277fa2b718e1d42cc69d6d4f13cacadfbe8c040131e7fddc694a4964380. That hash is
the mirror's, NOT the Dataverse file's: the two are different serialisations. Four
independent figures identify it as the same data, all of them published before this
check was run: 13,445 rows, 6,718 blockers, 6,727 non-blockers and 13,267 distinct
InChIKeys.

Results on 2026-12-31:

  TDC release          rows 13445  blockers 6718  non 6727  distinct keys 13267
  CardioTox training   rows 12620  blockers 6643  non 5977  distinct keys 12443
  CardioTox external   rows   825  blockers   75  non  750  distinct keys   824

  external rows found inside the release : 825 / 825
  release rows removed by that match     : 825
  remainder rows                         : 12620

  remainder vs CardioTox training, full InChIKey
    distinct keys, remainder           12443
    distinct keys, CardioTox training  12443
    in both                            12443
    only in the TDC remainder              0
    only in CardioTox training             0
    label sets differing on a shared key   0
    duplicate rows, each side          177 over 175 keys
    keys whose row count differs           0

The remainder and the CardioTox training file are the same multiset of structures
carrying the same labels, down to which 175 structures appear twice. The release is
not merely the same size as the training set plus the test sets; it is that union.

Usage:  python release_identity.py <path to the release file>
Needs:  rdkit, pandas  (no PyTDC; the release file is supplied, not downloaded)
"""

import sys
from collections import Counter

import pandas as pd

from repro_from_cardiotox import inchikeys, load_external, load_training_set


def load_release(path: str) -> pd.DataFrame:
    """Read the release as SMILES + label, from a Dataverse .tab or a CSV mirror."""
    sep = "\t" if path.endswith((".tab", ".tsv")) else ","
    frame = pd.read_csv(path, sep=sep)
    if frame.shape[1] < 2:
        raise SystemExit(f"{path}: expected at least two columns, got {list(frame.columns)}")
    smiles = next(
        (c for c in frame.columns if c.lower() in {"smiles", "drug", "x"}), frame.columns[-2]
    )
    label = next(
        (c for c in frame.columns if c.lower() in {"y", "activity", "label"}), frame.columns[-1]
    )
    out = frame[[smiles, label]].copy()
    out.columns = ["smiles", "ACTIVITY"]
    return out


def describe(name: str, frame: pd.DataFrame) -> None:
    print(
        f"{name:<20} rows {len(frame):>6}  blockers {int(frame.ACTIVITY.sum()):>5}"
        f"  non {int((frame.ACTIVITY == 0).sum()):>5}  distinct keys {frame.key.nunique():>6}"
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.strip().splitlines()[-3])
    release = load_release(sys.argv[1])
    training = load_training_set().copy()
    external = load_external().copy()
    for frame in (release, training, external):
        frame["key"] = inchikeys(frame.smiles)

    describe("TDC release", release)
    describe("CardioTox training", training)
    describe("CardioTox external", external)

    matched = release.key.isin(set(external.key))
    found = int(external.key.isin(set(release.key)).sum())
    print(f"\nexternal rows found inside the release : {found} / {len(external)}")
    print(f"release rows removed by that match     : {int(matched.sum())}")
    remainder = release[~matched].copy()
    print(f"remainder rows                         : {len(remainder)}")

    left, right = set(remainder.key), set(training.key)
    print("\n== remainder vs CardioTox training, full InChIKey")
    print(f"   distinct keys, remainder           {len(left):>6}")
    print(f"   distinct keys, CardioTox training  {len(right):>6}")
    print(f"   in both                            {len(left & right):>6}")
    print(f"   only in the TDC remainder          {len(left - right):>6}")
    print(f"   only in CardioTox training         {len(right - left):>6}")

    labels_left = remainder.groupby("key").ACTIVITY.agg(lambda s: tuple(sorted(set(s))))
    labels_right = training.groupby("key").ACTIVITY.agg(lambda s: tuple(sorted(set(s))))
    shared = sorted(left & right)
    differing = [k for k in shared if labels_left[k] != labels_right[k]]
    print(f"   label sets differing on a shared key {len(differing):>4}")
    for key in differing[:10]:
        print(f"      {key}  remainder {labels_left[key]}  cardiotox {labels_right[key]}")

    count_left, count_right = Counter(remainder.key), Counter(training.key)
    print(
        f"   duplicate rows, remainder          {len(remainder) - len(left):>6}"
        f" over {sum(1 for v in count_left.values() if v > 1)} keys"
    )
    print(
        f"   duplicate rows, CardioTox training {len(training) - len(right):>6}"
        f" over {sum(1 for v in count_right.values() if v > 1)} keys"
    )
    mismatched = [k for k in shared if count_left[k] != count_right[k]]
    print(f"   keys whose row count differs       {len(mismatched):>6}")
    for key in mismatched[:10]:
        print(f"      {key}  remainder x{count_left[key]}  cardiotox x{count_right[key]}")


if __name__ == "__main__":
    main()
