"""Supplementary: decision thresholds for a target false-positive rate, and score calibration.

TRAIN split only (the test split is not used). Out-of-fold scores come from 5-fold CV that keeps near-twin files
in the same fold (see grouped_cv.py). The calibrated variant fits isotonic regression inside each training fold.
Thresholds are read from the same out-of-fold scores they are reported on, so they are slightly optimistic.
Run from the project root:  python src/threshold_cv.py     (writes outputs/threshold_cv.csv)"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from features import selected_features
from grouped_cv import NOT_IDENTITY

raw = pd.read_csv("data/X_train.csv")
y = pd.read_csv("data/y_train.csv")["class"].to_numpy()
groups = raw.drop(columns=NOT_IDENTITY).astype(str).agg("|".join, axis=1).factorize()[0]
X = raw[selected_features()]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))

rows = []
for name in ("logistic_regression", "decision_tree", "random_forest"):
    model = joblib.load(f"models/{name}.joblib")
    for variant in ("raw", "isotonic"):
        score = np.zeros(len(y))
        for tr, te in folds:
            m = clone(model)
            if variant == "isotonic":
                inner = StratifiedGroupKFold(5, shuffle=True, random_state=42)
                m = CalibratedClassifierCV(m, method="isotonic",
                                           cv=list(inner.split(X.iloc[tr], y[tr], groups[tr])))
            score[te] = m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        ben, mal = score[y == 0], score[y == 1]
        base = {"model": name, "scores": variant, "brier": round(brier_score_loss(y, score), 4),
                "log_loss": round(log_loss(y, score), 4)}
        # lowest observed threshold whose false-positive rate is within the target
        cuts = np.unique(np.append(score, [0.5, np.inf]))
        for label, t in [("0.5", 0.5)] + [(f"FPR<={f:.1%}", next(c for c in cuts if (ben >= c).mean() <= f))
                                          for f in (0.01, 0.005)]:
            rows.append({**base, "rule": label, "threshold": round(float(t), 4),
                         "fpr": round(float((ben >= t).mean()), 4), "recall": round(float((mal >= t).mean()), 4)})

out = pd.DataFrame(rows)
out.to_csv("outputs/threshold_cv.csv", index=False)
print(out.to_string(index=False))
