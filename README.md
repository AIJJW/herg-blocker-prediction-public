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

Matching is on the **full** standard InChIKey. Relaxing it to the 14-character
connectivity block removes 833 rows rather than 825, because eight retained
training rows are protonation or stereochemical variants of external test
compounds — among them aspirin, neutral in the training rows and the carboxylate
in `external_test_set_neg.csv`. In three of those eight the two labels disagree:
amitriptyline is a blocker in training and a non-blocker in
`external_test_set_neg.csv`, while cibenzoline and sibutramine are non-blockers in
training and blockers in `external_test_set_pos.csv`. In each of the three the
training row is the protonated cation and the external row the neutral form. The
five that agree are aspirin, trimebutine, disopyramide, mosapride and one further
dibenzodiazepine (no PubChem record under its key). Names were resolved from the
external-side standard InChIKeys through NCBI E-utilities. So the excluded
condition is free of the test compounds themselves, not of every representation
of them.

Deduplication is missing upstream as well: the CardioTox training file already
contains 177 rows that repeat a structure present elsewhere in it (175 distinct
keys, no conflicting labels), so the release holds 13,267 distinct structures in
13,445 rows. Those duplicates do not inflate the internal split materially — 51
of the 2,689 random-split test rows have a structural twin in train, and removing
duplicates moves AUROC 0.9233 to 0.9218, inside the 0.005 measurement noise.

### Effect on reported performance

Only the training data differs; every model setting is held fixed.

| External test set | AUROC (clean, 12,620) | AUROC (dirty, 13,445) | Difference |
| --- | --- | --- | --- |
| `external_test_set_pos.csv` (n=44) | 0.814 | 1.000 | +0.186 |
| `external_test_set_neg.csv` (n=41) | 0.770 | 1.000 | +0.230 |
| `external_test_set_new.csv` (n=740) | 0.787 | 1.000 | +0.213 |

The effect is not a property of random forests. With logistic regression on the
same fingerprints and nothing else changed, AUROC rises from 0.829 to 0.917
(n=44), from 0.833 to 0.930 (n=41) and from 0.731 to 0.929 (n=740): a linear
model cannot recall a training row the way a fully grown tree can, and it still
gains 0.09 to 0.20.

Two limits of the excluded model are worth naming, since neither shows up in
AUROC. The Matthews coefficients in the table are taken at a threshold of 0.5;
sweeping it raises test set III from 0.173 to 0.291 and the other two to 0.524
and 0.510, so the low figure is part artefact and part real. Those swept figures
are oracle values: the threshold is chosen on the test labels themselves, so they
bound what the excluded model could do at its best and are not operating points,
which would have to be set on training data or a held-out split. And the
probabilities are not calibrated to these sets: mean predicted probability 0.439
where the blocker fraction is 0.046, with a Brier score worse than a constant
predictor fixed at the prevalence (`threshold_and_calibration.py`). The external
evaluation measures ranking, not calibrated risk.

Average precision tells the same story and is the fairer summary on the
740-compound set, whose blocker fraction is 0.046: 0.242 excluded against a
no-skill baseline of 0.046, and 1.000 as distributed.

An independent tool reaches the same place. BenchAudit 2.1, released with the
2026 Chemical Science audit of 51 benchmark configurations, was run unmodified on
the reconstructed release (`benchaudit_herg.py`). With the release as training and
the 825 external rows as the test set it reports every one of those rows already in
training -- 824 shared structures, the 825th row being the duplicate -- and a mean
nearest-neighbour Tanimoto of 1.000 with standard deviation 0; with those rows
excluded the nearest neighbour falls to 0.373, and it independently recovers the
three cross-split label conflicts. That audit's 22 TDC configurations are all ADME
endpoints, so no hERG set was among them.

Audited the way that paper audits a benchmark -- against its own random 80/20 split
-- the release is not clean either, but the problem is a different size. BenchAudit
reports 199 structures shared between the two sides of that split, sitting on 208 of
the 2,689 test rows (7.7 per cent), along with 3,882 train-test activity cliffs and
nine cross-split label conflicts. `random_split_leak.py` prices that leak: dropping
the 208 rows moves AUROC from 0.9189 to 0.9127, and removing their training-side
twins instead gives 0.9061, while dropping 208 rows at random moves it by less than
0.0001. So the leak is real and worth roughly 0.006 to 0.013 AUROC -- against the
0.21 that absorbing the external test sets is worth. None of the 824 shows up in
that check at all: contamination that consists of a benchmark swallowing another
study's test sets whole is invisible from inside the benchmark.

The inflation is also graded, not a threshold effect. Adding only part of the
825 rows to the training set (`partial_overlap_curve.py`) gives AUROC 0.787 /
0.863 / 0.954 / 0.987 / 1.000 on the 740-compound set at 0, 25, 50, 75 and 100%
overlap, so a study that absorbs part of an external test set is not protected
by the overlap being partial.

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

## What the model learned — and a pre-registered prediction that failed

Before looking at any importance scores, one prediction was written down: the
top-ranked bits should contain basic nitrogens or aromatic rings, the binding
features reported for Tyr652 and Phe656.

**That prediction was wrong, and is reported as a mismatch.** The top bit
(#807) is a *polar* functional group pointing the other way. It is on in 6,570
training molecules (61%), and that group's blocker rate is 0.414 — below
average. It is a safety signal, not a risk signal.

Because one bit can be shared by unrelated fragments, the follow-up avoided
fingerprints entirely: molecules were grouped by matching functional groups
directly with SMARTS. Bit #807 did turn out to be a collision between two
different functional groups, but both are polar, so the reading did not
conflict.

**Blocker rate falls monotonically as polar group count rises.** The difference
between the extremes is 0.347, well outside the error; the middle two groups
differ by 0.024, inside the standard error (±0.019), so no ordering is claimed
between them.

**The effect does not ride on lipophilicity.** Hydroxyl-only (logP 3.55) and
both-groups (logP 3.59) have essentially the same logP but blocker rates of
0.459 and 0.288. TPSA and H-bond donor/acceptor counts, by contrast, move
monotonically against blocker rate. This is consistent with the
logP-only baseline stalling at AUROC 0.702 on the week-2 test set (0.683 over the
full dataset in week 1).

**Stratifying by molecular weight reverses the sign of a relationship.**
Polar-rich molecules are also heavier (mean 398 → 471). Adding the functional
groups accounts for roughly 33 of that; the remaining ~40 is a baseline size
difference, so polarity and weight move together and the raw comparison cannot
separate them.

Splitting into molecular-weight quartiles:

- the polar-group pattern holds inside every quartile, with a 0-vs-2 gap of
  0.32–0.54 — no smaller than the unstratified 0.347, so size does not explain it;
- but read down a column, within a fixed polar-group count, **heavier molecules
  block more**. The apparent "bigger is safer" relationship visible before
  stratifying was produced by polar groups, and the true direction is the opposite.

The clearest cell: molecular weight ≤ 375 with both polar groups, n = 253,
blocker rate 0.091.

Correlation is not causation, so the claim stops at "molecules with more polar
groups blocked less often in this dataset" — not at a mechanism.

## Methodological findings

**Morgan radius does not matter here.** AUROC was 0.922 / 0.923 / 0.920 for
radius 1 / 2 / 3. The spread (0.003) sits inside the test-set resampling
uncertainty (bootstrap SD 0.0050), so the three are not distinguishable.
radius 2 was kept for interpretability, not performance.

**Uncertainty has two sources of very different size.** Re-training with a
different `random_state` moves AUROC by 0.0004 (SD). Resampling the test set
moves it by 0.0050 (bootstrap SD, 1,000 resamples; Hanley–McNeil estimate
0.0054). The larger one sets the resolution of any performance comparison.

**Impurity-based importances needed cross-checking.** Of the top 50 bits by
mean decrease in impurity, 8 (16%) had a permutation-importance drop of zero or
below on held-out data — they would have been interpreted had MDI been trusted
alone.

**"Used by the model" and "drives performance" are different questions.** The
largest permutation drop of any single bit was 0.00419, below the test-set
resampling variation of 0.0082: no individual bit decides the score, because
the same fragment sets several bits across radii and co-occurring fragments
carry overlapping information. Whether the model *uses* a bit is judged against
the spread of its own 5 repeats instead — for bit #807 that is 0.00047, so its
drop is 9× its own noise while still short of moving the overall score.

**The scaffold-split drop is unusually large.** 0.923 → 0.828, a drop of 0.0953
— 11× the scaffold-split measurement error of 0.0082, with non-overlapping 95%
intervals, and about twice the 0.02–0.05 typical of public benchmarks. Many
molecules in this set share a scaffold with a sibling. Both numbers are
reported: 0.923 as an upper bound, 0.828 as a lower bound.

**Decision thresholds must be chosen on the training set.** Picking a threshold
by looking at test-set performance inflates reported metrics; thresholds here
are selected by cross-validation on training data only.

---

## Repository contents

| Notebook | Contents |
| --- | --- |
| `hERG_Week1.ipynb` | EDA and single-descriptor baselines (logP AUROC 0.683, computed over the full dataset before any split) |
| `hERG_Week2.ipynb` | Morgan fingerprints + random forest; uncertainty decomposition |
| `hERG_Week3.ipynb` | Scaffold split re-evaluation; important-bit back-tracing |
| `hERG_Week4.ipynb` | Dataset identity check; like-for-like comparison with the paper |
| `hERG_contamination_check.ipynb` | Contamination quantification (clean vs. dirty training sets) |
| `repro_from_cardiotox.py` | The same comparison built from the CardioTox source files alone — no TDC account, no Dataverse dependency |
| `partial_overlap_curve.py` | AUROC as a function of how much of the external test sets leaks into training |
| `delong_and_capacity.py` | DeLong's paired test on the clean-vs-dirty difference, and the gap across model families of decreasing capacity to memorise |
| `scaffold_split_spread.py` | The scaffold-split AUROC under the deterministic assignment and under five random ones |
| `benchaudit_herg.py` | The release audited with BenchAudit 2.1, the toolkit from the 2026 Chemical Science benchmark audit |
| `random_split_leak.py` | What the leak inside a random split of the release is worth, against a random-drop control |
| `threshold_and_calibration.py` | MCC across the threshold range, and how far the probabilities are from calibrated |
| `tdc_direct_match.py` | The decomposition checked against the TDC release as served, not against a reconstruction |
| `size_control.py` | What 825 random training rows are worth, over enough draws to be stable |
| `matched_control.py` | Whether the gain beyond memorisation is the identity of the test rows or their neighbourhood |
| `cardiotox_vs_ctoxpred.py` | Overlap between the CardioTox training file and the CToxPred hERG-70 / hERG-60 evaluation sets |
| `uniherg_membership.py` | Which benchmark compounds sit inside UnihERG_DB, and how its split file flags them |
| `lookup_band.py` | How far a pure lookup could reproduce hERG-LTN's reported accuracy on External Test-1 |
| `notebook_numbers.py` | The notebooks' own figures (logP baselines, random-split AUROC, de-duplicated re-run) rebuilt without TDC |
| `release_identity.py` | Bidirectional row-level proof that the release IS the union: the remainder after removing the 825 external rows against the CardioTox training file, on structures, labels and row multiplicity |
| `size_control_and_input_overlap.py` | What 825 training rows are worth when they are *not* the test rows, and whether any external compound reaches the model as the same fingerprint as a training row |
| `citation_gate.py` | Checks a citation before it enters the manuscript: that it exists, that its metadata match, and whether an abstract can carry the claim made about it |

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

Harvard Dataverse (which serves the TDC file) is occasionally unavailable. The
same comparison can be rebuilt from the CardioTox distribution alone, which also
ships the training set itself in `data/train_validation_cardio_tox_data.tar.xz`
(12,620 rows, 6,643 / 5,977):

```bash
python repro_from_cardiotox.py
```

Expected checkpoints:

- 44 / 44, 41 / 41 and 740 / 740 matched
- 12,620 rows remaining, 6,643 blockers / 5,977 non-blockers
- `dirty` model at AUROC 1.000 on all three test sets

### Versions and settings

The figures in the manuscript were reproduced under RDKit 2026.09.3,
scikit-learn 1.10.0, pandas 3.0.5, NumPy 2.5.3 and SciPy 1.18.1. Two settings
are worth stating because they are defaults rather than choices:

- **Fingerprints ignore stereochemistry.** `featurize` calls
  `GetMorganGenerator(radius=2, fpSize=2048)`, whose `includeChirality` defaults
  to `False`. Two structures that a 27-character InChIKey separates by
  stereochemistry alone would therefore reach the model as one input, and removing
  rows by InChIKey would not have removed them. Run
  `size_control_and_input_overlap.py` to check: no external compound's fingerprint
  occurs anywhere in the excluded training set, with chirality off or on, and the
  nearest neighbour of any external compound in that set is 0.698 Tanimoto.
- **The forest is unrestricted.** `RandomForestClassifier(n_estimators=500,
  random_state=42)` leaves depth, `max_features` and the leaf minima at their
  library defaults, which is deliberate — `delong_and_capacity.py` exists to show
  what happens when that capacity is taken away — but it does mean a future
  scikit-learn release could move the absolute numbers.

`repro_from_cardiotox.py` fetches the CardioTox files from that repository's
`master` branch, which is mutable. Anyone reproducing this against a later state
of that repository should keep their own copy of the files they used.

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
