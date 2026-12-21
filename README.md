# hERG Blocker Prediction — and a Benchmark Contamination Finding

A ligand-based classifier for hERG channel blockade, built from scratch as a
learning project — and, along the way, the discovery that the benchmark it was
trained on silently contains the test sets it is usually evaluated against.

**Reported to Therapeutics Data Commons as [issue #416](https://github.com/mims-harvard/TDC/issues/416).**

---

## Headline result

The same model family (Morgan radius 2 / 2048 bits + random forest, 500 trees),
evaluated under progressively stricter conditions:

| Evaluation condition | AUROC |
| --- | --- |
| Random split | 0.923 |
| Bemis–Murcko scaffold split | 0.828 |
| External test sets, training set with the 825 test molecules removed | 0.770 – 0.814 |
| External test sets, `hERG_Karim` used exactly as distributed | **1.000** |

Scores fall as evaluation gets harder — and then jump to a perfect score on the
hardest condition. That reversal is the signature of contamination: evaluation
did not get easier, the model had simply already seen the answers.

---

## Main finding

TDC's `hERG_Karim` (13,445 molecules) is the CardioTox net training set
concatenated with all three of its external test sets.

### Counts

| Dataset | Molecules | Blockers / Non-blockers |
| --- | --- | --- |
| CardioTox training set (as reported in the paper) | 12,620 | 6,643 / 5,977 |
| `external_test_set_pos.csv` | 44 | 30 / 14 |
| `external_test_set_neg.csv` | 41 | 11 / 30 |
| `external_test_set_new.csv` | 740 | 34 / 706 |
| **Total** | **13,445** | — |

### Verification

Matching by standard InChIKey against `Tox(name='herg_karim')`
(13,445 rows, 0 structure-parse failures):

| External test file | Rows | Matched in `hERG_Karim` |
| --- | --- | --- |
| `external_test_set_pos.csv` | 44 | 44 / 44 |
| `external_test_set_neg.csv` | 41 | 41 / 41 |
| `external_test_set_new.csv` | 740 | 740 / 740 |

Removing those molecules leaves **12,620** rows with **6,643 blockers /
5,977 non-blockers** — matching the paper's reported training set exactly.

The 825 test rows contain 824 unique InChIKeys: sildenafil appears twice in
`external_test_set_pos.csv` under two tautomeric SMILES. Both rows are present
in `hERG_Karim` as well, indicating the files were concatenated without a
deduplication step.

### Effect on reported performance

Only the training data differs; every model setting is held fixed.

| External test set | AUROC (clean, 12,620) | AUROC (dirty, 13,445) | Difference |
| --- | --- | --- | --- |
| `external_test_set_pos.csv` (n=44) | 0.814 | 1.000 | +0.186 |
| `external_test_set_neg.csv` (n=41) | 0.770 | 1.000 | +0.230 |
| `external_test_set_new.csv` (n=740) | 0.787 | 1.000 | +0.213 |

A random forest is an extreme case because it can memorise its training rows,
so 1.000 is an upper bound on the effect. But any model trained on the
distributed file has seen these molecules, so comparisons against the
externally reported CardioTox numbers are not valid without excluding them.

### What the dataset description says

The TDC entry describes the source as "DeepHIT, the BindingDB database, ChEMBL
bioactivity database, and other literature." The upstream Harvard Dataverse
record is titled "a combined and curated hERG dataset from CardioTox net" — the
word *combined* is there, but what was combined is not stated. This is a
documentation gap rather than anything hidden.

---

## Secondary findings

**Morgan radius does not matter here.** AUROC was 0.922 / 0.923 / 0.920 for
radius 1 / 2 / 3. The spread (0.003) sits inside the test-set resampling
uncertainty (bootstrap SD 0.0050), so the three are not distinguishable.
radius 2 was kept for interpretability, not performance.

**Uncertainty has two sources of very different size.** Re-training with a
different `random_state` moves AUROC by 0.0004 (SD). Resampling the test set
moves it by 0.0050 (bootstrap SD, 1,000 resamples; Hanley–McNeil estimate
0.0054). The larger one sets the resolution of any performance comparison.

**An important fingerprint bit turned out to be a hash collision.** The
top-ranked bit was set by two chemically unrelated fragments sharing one slot
in the 2048-bit vector, so its "importance" could not be read as a single
substructure. Impurity-based importances were cross-checked with permutation
importance on held-out data, and a molecular-weight confounding check was run
on the resulting groups.

**Decision thresholds must be chosen on the training set.** Picking a threshold
by looking at test-set performance inflates reported metrics; thresholds here
are selected by cross-validation on training data only.

---

## Repository contents

| Notebook | Contents |
| --- | --- |
| `hERG_Week1.ipynb` | EDA and single-descriptor baselines (logP AUROC 0.683) |
| `hERG_Week2.ipynb` | Morgan fingerprints + random forest; uncertainty decomposition |
| `hERG_Week3.ipynb` | Scaffold split re-evaluation; important-bit back-tracing |
| `hERG_Week4.ipynb` | Dataset identity check; like-for-like comparison with the paper |
| `hERG_contamination_check.ipynb` | Contamination quantification (clean vs. dirty training sets) |

---

## Reproducing

```bash
pip install PyTDC --no-deps
pip install fuzzywuzzy rdkit scikit-learn pandas
```

Then run `hERG_contamination_check.ipynb`. It downloads `hERG_Karim` from TDC,
takes the three external test files from the
[CardioTox repository](https://github.com/Abdulk084/CardioTox) `data/` folder,
matches them by InChIKey, and trains both models.

Expected checkpoints:

- 44 / 44, 41 / 41 and 740 / 740 matched
- 12,620 rows remaining, 6,643 blockers / 5,977 non-blockers
- `dirty` model at AUROC 1.000 on all three test sets

---

## Limitations

1. **Labels are not clinical risk.** `herg_karim` is in-vitro data split at
   IC50 = 10 µM. It does not map directly onto QT prolongation or arrhythmia.
2. **No multi-channel context.** Verapamil blocks hERG but also blocks calcium
   channels, and rarely causes arrhythmia clinically — a counterexample this
   model cannot represent.
3. **The 50:50 class balance is artificial.** Real screening libraries are
   roughly 5–10% blockers. AUROC and recall are unaffected by prevalence;
   precision is not. At a 0.3 threshold and 5% prevalence, precision falls to
   about 0.11. This model is a triage filter, not a decision procedure.
4. **Final calls come from measurement.** The model reorders a queue; a
   patch-clamp assay decides.

---

## Data and references

- Karim, A., Lee, M., Balle, T., Sattar, A. (2021). *CardioTox net: a robust
  predictor for hERG channel blockade based on deep learning meta-feature
  ensembles.* J Cheminform 13, 60.
  [doi:10.1186/s13321-021-00541-z](https://doi.org/10.1186/s13321-021-00541-z)
- Huang, K. et al. (2021). *Therapeutics Data Commons.* NeurIPS Datasets and
  Benchmarks. [tdcommons.ai](https://tdcommons.ai)
- Rogers, D., Hahn, M. (2010). *Extended-connectivity fingerprints.*
  J Chem Inf Model 50(5), 742–754.
  [doi:10.1021/ci100050t](https://doi.org/10.1021/ci100050t)
- Bemis, G. W., Murcko, M. A. (1996). *The properties of known drugs.
  1. Molecular frameworks.* J Med Chem 39(15), 2887–2893.
- Sanguinetti, M. C., Tristani-Firouzi, M. (2006). *hERG potassium channels
  and cardiac arrhythmia.* Nature 440, 463–469.
