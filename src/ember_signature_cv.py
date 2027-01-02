"""Supplementary: how much does the EMBER Random Forest lean on digital-signature features?

Training data only (the later test weeks are not used): 3-fold CV on the same 20,000-row subset that was used
for tuning, with and without the 8 Authenticode columns. Needs requirements-ember.txt.
Run from the project root:  python src/ember_signature_cv.py   (writes outputs/ember_signature_cv.csv)"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from ember_download import OUT as RAW
from ember_train import SEED, extractor, vectorize

X, y, _ = vectorize("train")
Xs, _, ys, _ = train_test_split(X, y, train_size=20_000, stratify=y, random_state=SEED)
edges = np.cumsum([0] + [f.dim for f in extractor.features])
i = [f.name for f in extractor.features].index("authenticode")
sig = np.arange(edges[i], edges[i + 1])
signed = Xs[:, sig[0]] > 0  # first column is the number of certificates
print(f"signed: {signed[ys == 0].mean():.1%} of benign, {signed[ys == 1].mean():.1%} of malware")

model = joblib.load(RAW.parent / "models" / "random_forest.joblib")
rows = []
for name, data in (("all features", Xs), ("without signature", np.delete(Xs, sig, axis=1))):
    pred = cross_val_predict(clone(model), data, ys, cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
    for group, m in (("all", np.ones(len(ys), bool)), ("signed", signed), ("unsigned", ~signed)):
        tn, fp, fn, tp = confusion_matrix(ys[m], pred[m]).ravel()
        rows.append({"features": name, "group": group, "files": int(m.sum()), "malware": int(ys[m].sum()),
                     "f1": round(f1_score(ys[m], pred[m]), 4), "recall": round(tp / (tp + fn), 4),
                     "fpr": round(fp / (fp + tn), 4)})
out = pd.DataFrame(rows)
out.to_csv("outputs/ember_signature_cv.csv", index=False)
print(out.to_string(index=False))
