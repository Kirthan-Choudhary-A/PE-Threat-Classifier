"""Supplementary: do near-twin files on both sides of a split inflate the scores?

Two rows are "twins" when every column matches except file size, checksum and the three entropy values
(probably rebuilds or variants of one program). Compares ordinary 5-fold CV with CV that keeps twins in the
same fold, on all 5,207 rows, with the already-tuned models (nothing is re-tuned), over 5 shuffle seeds.
Run from the project root:  python src/grouped_cv.py     (writes outputs/grouped_cv.csv)"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from features import selected_features

NOT_IDENTITY = ["filesize", "CheckSum", "E_file", "E_text", "E_data"]

def main():
    X = pd.concat([pd.read_csv(f"data/X_{s}.csv") for s in ("train", "test")], ignore_index=True)
    y = pd.concat([pd.read_csv(f"data/y_{s}.csv")["class"] for s in ("train", "test")], ignore_index=True)
    assert len(X) == len(y) == 5207
    groups = X.drop(columns=NOT_IDENTITY).astype(str).agg("|".join, axis=1).factorize()[0]
    n_test = int((X.shape[0] - 4165))
    twin_in_train = np.isin(groups[4165:], groups[:4165])
    print(f"{groups.max() + 1} distinct groups; {twin_in_train.sum()} of {n_test} test rows have a twin in train")

    X = X[selected_features()]
    rows = []
    for name in ("logistic_regression", "decision_tree", "random_forest"):
        model = joblib.load(f"models/{name}.joblib")
        for split, cls in (("random", StratifiedKFold), ("grouped", StratifiedGroupKFold)):
            res = []
            for seed in range(5):
                cv = cls(5, shuffle=True, random_state=seed)
                pred = cross_val_predict(clone(model), X, y, cv=cv, groups=groups if split == "grouped" else None)
                tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
                res.append((f1_score(y, pred), fp / (fp + tn), fp, fn))
            f1, fpr, fp, fn = np.mean(res, axis=0)
            rows.append({"model": name, "split": split, "f1": round(f1, 4), "fpr": round(fpr, 4),
                         "false_positives": round(fp, 1), "missed_malware": round(fn, 1)})

    out = pd.DataFrame(rows)
    out.to_csv("outputs/grouped_cv.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
