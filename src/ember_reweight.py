"""Supplementary: can reweighting reduce the EMBER models' digital-signature shortcut?

Each training file gets weight P(signed) * P(label) / P(signed, label), which makes "signed" carry no information
about the label (signed malware and unsigned benign files count for more). Training data only: 3-fold CV on the
20,000-row tuning subset, Random Forest with its tuned settings. The reweighted forest is then refit on all
training rows and scored on the test weeks and the challenge set, at 0.5 and at the CV-chosen 1% threshold. Needs requirements-ember.txt.
Run from the project root:  python src/ember_reweight.py     (writes outputs/ember_reweight_*.csv)"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from ember_challenge import load_challenge
from ember_download import OUT as RAW
from ember_train import SEED, extractor, vectorize


def balance_weights(signed, y):
    w = np.empty(len(y))
    for s in (False, True):
        for c in (0, 1):
            cell = (signed == s) & (y == c)
            w[cell] = (signed == s).mean() * (y == c).mean() / cell.mean()
    return w


def main():
    X, y, _ = vectorize("train")
    Xs, _, ys, _ = train_test_split(X, y, train_size=20_000, stratify=y, random_state=SEED)
    sig = sum(f.dim for f in extractor.features[:[f.name for f in extractor.features].index("authenticode")])
    signed = Xs[:, sig] > 0  # number of certificates
    model = joblib.load(RAW.parent / "models" / "random_forest.joblib")
    rows = []
    for name, weigh in (("baseline", False), ("reweighted", True)):
        score = np.zeros(len(ys))
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xs, ys):
            w = balance_weights(signed[tr], ys[tr]) if weigh else None
            score[te] = clone(model).fit(Xs[tr], ys[tr], sample_weight=w).predict_proba(Xs[te])[:, 1]
        cuts = np.unique(np.append(score, np.inf))
        # compare at equal overall false-positive rates, since reweighting shifts the scores
        for target in (0.01, 0.043):
            t = next(c for c in cuts if (score[ys == 0] >= c).mean() <= target)
            pred = score >= t
            rows.append({"training": name, "overall_fpr": target, "threshold": round(float(t), 3),
                         "recall": round(pred[ys == 1].mean(), 4),
                         "recall_signed": round(pred[signed & (ys == 1)].mean(), 4),
                         "recall_unsigned": round(pred[~signed & (ys == 1)].mean(), 4),
                         "fpr_signed": round(pred[signed & (ys == 0)].mean(), 4),
                         "fpr_unsigned": round(pred[~signed & (ys == 0)].mean(), 4),
                         "roc_auc": round(roc_auc_score(ys, score), 4)})
    out = pd.DataFrame(rows)
    out.to_csv("outputs/ember_reweight_cv.csv", index=False)
    print(out.to_string(index=False))

    Xte, yte, _ = vectorize("test")
    Xch, _ = load_challenge()
    reweighted_cut = float(out[(out["training"] == "reweighted") & (out["overall_fpr"] == 0.01)]["threshold"].iloc[0])
    full = clone(model).fit(X, y, sample_weight=balance_weights(X[:, sig] > 0, y))
    joblib.dump(full, RAW.parent / "models" / "random_forest_reweighted.joblib", compress=3)
    final = []
    for name, m, cut_1pct in (("baseline", model, 0.71), ("reweighted", full, reweighted_cut)):
        st, sc = m.predict_proba(Xte)[:, 1], m.predict_proba(Xch)[:, 1]
        for t in (0.5, cut_1pct):
            signed_te, signed_ch = Xte[:, sig] > 0, Xch[:, sig] > 0
            final.append({"training": name, "threshold": t,
                          "test_recall": round((st[yte == 1] >= t).mean(), 4),
                          "test_fpr": round((st[yte == 0] >= t).mean(), 4),
                          "test_recall_signed": round((st[signed_te & (yte == 1)] >= t).mean(), 4),
                          "test_fpr_unsigned": round((st[~signed_te & (yte == 0)] >= t).mean(), 4),
                          "challenge_recall": round((sc >= t).mean(), 4),
                          "challenge_recall_signed": round((sc[signed_ch] >= t).mean(), 4),
                          "challenge_signed_files": int(signed_ch.sum())})
    final = pd.DataFrame(final)
    final.to_csv("outputs/ember_reweight_test.csv", index=False)
    print(final.T.to_string())

    # Reweighting shifts the scores, so also compare at equal test false-positive rates. The thresholds here are
    # read from the test weeks: a diagnostic comparison, not a way to choose a threshold.
    matched = []
    for name, m in (("baseline", model), ("reweighted", full)):
        st, sc = m.predict_proba(Xte)[:, 1], m.predict_proba(Xch)[:, 1]
        signed_te = Xte[:, sig] > 0
        for f in (0.0236, 0.0053):
            t = next(c for c in np.unique(np.append(st, np.inf)) if (st[yte == 0] >= c).mean() <= f)
            matched.append({"training": name, "test_fpr": f, "threshold": round(float(t), 3),
                            "test_recall": round((st[yte == 1] >= t).mean(), 4),
                            "test_recall_signed": round((st[signed_te & (yte == 1)] >= t).mean(), 4),
                            "challenge_recall": round((sc >= t).mean(), 4)})
    matched = pd.DataFrame(matched)
    matched.to_csv("outputs/ember_reweight_matched.csv", index=False)
    print(matched.to_string(index=False))


if __name__ == "__main__":
    main()
