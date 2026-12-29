"""How much does the leak in a random 80/20 split of the release buy a model?

Run BenchAudit on the release under its own random split (`benchaudit_herg.py`,
case A) and it reports 199 shared structures between training and test. Those 199
sit on 208 of the 2,689 test rows, 7.7 per cent. This script scores that same split
four ways: as it stands, with the 208 rows dropped from the test side, with their
training-side twins dropped instead, and with 208 rows dropped at random. The last
is the control: it separates the effect of the leak from the effect of a smaller
test set.

Results on 2026-12-29, random forest, 500 trees, radius 2 / 2048 bits:

  as split                       n_te=2689  AUROC=0.9189  MCC=0.6913  AP=0.9161
  leaked test rows dropped       n_te=2481  AUROC=0.9127  MCC=0.6752  AP=0.9113
  their training twins dropped   n_te=2689  AUROC=0.9061  MCC=0.6518  AP=0.9037
  same count dropped at random   n_te=2481  AUROC=0.9189  MCC=0.6919  AP=0.9157

Dropping 208 rows at random moves AUROC by less than 0.0001; dropping the leaked
208 moves it by 0.0062, and removing their training twins by 0.0128. So the leak is
real and not a sampling artefact, and it is worth something between 0.006 and 0.013
AUROC -- against the 0.21 that absorbing the external test sets is worth. Both are
contamination; they are not the same size of problem.

Needs benchaudit importable; see benchaudit_herg.py for the install note.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from utils.cleaner import SMILESCleaner
from utils.splitting import split_indices

RDLogger.DisableLog("rdApp.*")
from repro_from_cardiotox import load_external, load_training_set

tr = load_training_set()[["ACTIVITY", "smiles"]]
ex = load_external()[["ACTIVITY", "smiles"]]
release = pd.concat([tr, ex], ignore_index=True)

cleaned = SMILESCleaner(release.smiles.tolist()).get_data()
release["clean"] = cleaned["smiles"].tolist()
print("rows", len(release), "distinct cleaned", release.clean.nunique(), flush=True)

parts = list(split_indices(release.smiles.tolist(), method="random", fracs=(0.8, 0.0, 0.2), seed=42))
tr_i, te_i = (parts[0], parts[2]) if len(parts) == 3 else (parts[0], parts[1])
train = release.iloc[list(tr_i)].reset_index(drop=True)
test = release.iloc[list(te_i)].reset_index(drop=True)
print("train", len(train), "test", len(test), flush=True)

shared = set(train.clean) & set(test.clean)
leak_mask = test.clean.isin(shared)
print(f"shared cleaned structures: {len(shared)}; test rows carrying one: {int(leak_mask.sum())}", flush=True)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
def fp(s):
    return np.array([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(x)) for x in s])

def score(tag, tr_df, te_df):
    m = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
    m.fit(fp(tr_df.smiles), tr_df.ACTIVITY)
    p = m.predict_proba(fp(te_df.smiles))[:, 1]
    print(f"  {tag:34s} n_tr={len(tr_df):5d} n_te={len(te_df):5d} "
          f"AUROC={roc_auc_score(te_df.ACTIVITY, p):.4f} "
          f"MCC={matthews_corrcoef(te_df.ACTIVITY, (p >= 0.5).astype(int)):.4f} "
          f"AP={average_precision_score(te_df.ACTIVITY, p):.4f}", flush=True)

score("as split", train, test)
score("leaked test rows dropped", train, test[~leak_mask].reset_index(drop=True))
score("their training twins dropped", train[~train.clean.isin(shared)].reset_index(drop=True), test)
rng = np.random.default_rng(42)
drop = rng.choice(len(test), int(leak_mask.sum()), replace=False)
score("same count dropped at random", train, test.drop(index=drop).reset_index(drop=True))
