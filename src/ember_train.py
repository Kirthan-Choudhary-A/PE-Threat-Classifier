"""Second experiment: the same three models on the EMBER2024 sample (see ember_download.py).

Train = files first seen Sep 2023 to Sep 2024; test = the later weeks, to Dec 2024. Hyperparameters and the
1% false-positive threshold come from cross-validation inside the training data; the test weeks are scored once.
Vectors and models stay outside the repo (EMBER_DIR). Needs requirements-ember.txt.
Run from the project root:  python src/ember_train.py     (writes outputs/ember_*)"""
import gzip
import json
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from thrember.features import PEFeatureExtractor
from ember_download import OUT as RAW

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
DATA = RAW.parent
extractor = PEFeatureExtractor()


def vectorize(split):
    """(X, y, meta) for one split, cached as .npy/.csv next to the raw files."""
    xp, mp = DATA / f"X_{split}.npy", DATA / f"meta_{split}.csv"
    if not (xp.exists() and mp.exists()):
        files = sorted(RAW.glob(f"*_{split}.jsonl.gz"))
        n = sum(sum(1 for _ in gzip.open(f, "rt", encoding="utf-8")) for f in files)
        X, meta, i = np.empty((n, extractor.dim), dtype=np.float32), [], 0
        for f in files:
            for line in gzip.open(f, "rt", encoding="utf-8"):
                r = json.loads(line)
                X[i] = extractor.process_raw_features(r)
                meta.append((r["sha256"], r["label"], r["file_type"], f.name[:10]))
                i += 1
        np.save(xp, np.nan_to_num(X))
        pd.DataFrame(meta, columns=["sha256", "label", "file_type", "week"]).to_csv(mp, index=False)
    meta = pd.read_csv(mp)
    return np.load(xp), meta["label"].to_numpy(), meta


def metrics(y, score, threshold=0.5):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "fpr": fp / (fp + tn), "roc_auc": roc_auc_score(y, score), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def main():
    Xtr, ytr, mtr = vectorize("train")
    Xte, yte, mte = vectorize("test")
    overlap = len(set(mtr["sha256"]) & set(mte["sha256"]))
    print(f"train {Xtr.shape}, malware {ytr.mean():.1%} | test {Xte.shape}, malware {yte.mean():.1%} | "
          f"files in both: {overlap}", flush=True)
    assert overlap == 0

    # hyperparameters: 3-fold CV on a stratified 20,000-row subset of train
    Xs, _, ys, _ = train_test_split(Xtr, ytr, train_size=min(20_000, len(ytr) // 2), stratify=ytr, random_state=SEED)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    models = {
        "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
                                {"logisticregression__C": [0.001, 0.01, 0.1]}),
        "decision_tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [12, 20, None], "min_samples_leaf": [1, 5, 20]}),
        "random_forest": (RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
                          {"max_features": ["sqrt", 0.1], "min_samples_leaf": [1, 3]}),
    }
    (DATA / "models").mkdir(exist_ok=True)
    rows, scores = [], {}
    for name, (model, grid) in models.items():
        t = time.time()
        gs = GridSearchCV(model, grid, cv=cv, scoring="f1").fit(Xs, ys)
        best = gs.best_estimator_
        if name == "random_forest":
            best.set_params(n_estimators=200)
        # 1% false-positive threshold from out-of-fold scores on the same subset
        oof = cross_val_predict(best, Xs, ys, cv=cv, method="predict_proba")[:, 1]
        cuts = np.unique(np.append(oof, np.inf))
        threshold = float(next(c for c in cuts if (oof[ys == 0] >= c).mean() <= 0.01))
        best.fit(Xtr, ytr)
        joblib.dump(best, DATA / "models" / f"{name}.joblib", compress=3)
        scores[name] = best.predict_proba(Xte)[:, 1]
        base = {"model": name, "cv_f1": gs.best_score_, "best_params": json.dumps(gs.best_params_)}
        for rule, cut in (("0.5", 0.5), ("fpr_1pct", threshold)):
            if not np.isfinite(cut):  # the model's scores are too coarse to reach 1% false positives
                continue
            for group in ("all", "Win32", "Win64"):
                m = np.ones(len(yte), bool) if group == "all" else (mte["file_type"] == group).to_numpy()
                rows.append({**base, "rule": rule, "threshold": cut, "group": group, "files": int(m.sum()),
                             **metrics(yte[m], scores[name][m], cut)})
        print(f"done {name} in {time.time() - t:.0f}s: {gs.best_params_}", flush=True)
        if name == "random_forest":
            sizes = {f.name: f.dim for f in extractor.features}
            edges = np.cumsum([0, *sizes.values()])
            imp = pd.Series([best.feature_importances_[a:b].sum() for a, b in zip(edges, edges[1:])], index=sizes)
            imp.sort_values().plot.barh(figsize=(8, 5), title="EMBER2024 Random Forest: importance by feature group")
            plt.tight_layout()
            plt.savefig("outputs/ember_feature_groups.png", dpi=150)

    out = pd.DataFrame(rows)
    out.round(4).to_csv("outputs/ember_metrics.csv", index=False)
    print(out[out["group"] == "all"][["model", "rule", "precision", "recall", "f1", "fpr", "roc_auc", "fp", "fn"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
