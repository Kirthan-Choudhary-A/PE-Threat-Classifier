"""Score the EMBER2024 "challenge set": malicious files that ~70 antivirus products initially missed.

Extracted features only, no binaries. Only its Win32/Win64 files are used, since the models were trained on those.
The set is all malware, so only the detection rate (recall) can be measured. Thresholds are the ones already
fixed by ember_train.py. Needs requirements-ember.txt and the trained models.
Run from the project root:  python src/ember_challenge.py     (writes outputs/ember_challenge.csv)"""
import io
import json
import urllib.request
import zipfile
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from thrember.features import PEFeatureExtractor
from ember_download import BASE, OUT as RAW

DATA = RAW.parent


def load_challenge():
    """(X, file types) for the Win32/Win64 challenge files, downloading the zip once."""
    path = DATA / "challenge.zip"
    if not path.exists():
        urllib.request.urlretrieve(BASE + "challenge.zip", path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)

    extractor = PEFeatureExtractor()
    X, kinds, seen = [], [], Counter()
    with zipfile.ZipFile(path) as z:  # read in memory, nothing is unpacked to disk
        for name in z.namelist():
            for line in io.TextIOWrapper(z.open(name), encoding="utf-8"):
                r = json.loads(line)
                assert r["label"] == 1
                seen[r["file_type"]] += 1
                if r["file_type"] in ("Win32", "Win64"):
                    X.append(extractor.process_raw_features(r))
                    kinds.append(r["file_type"])
    X, kinds = np.nan_to_num(np.array(X, dtype=np.float32)), np.array(kinds)
    print("file types in the set:", dict(seen), "| used:", len(X))
    return X, kinds


def main():
    X, kinds = load_challenge()
    metrics = pd.read_csv("outputs/ember_metrics.csv")
    rows = []
    for _, m in metrics[metrics["group"] == "all"].iterrows():
        score = joblib.load(DATA / "models" / f"{m['model']}.joblib").predict_proba(X)[:, 1]
        for group in ("all", "Win32", "Win64"):
            s = score if group == "all" else score[kinds == group]
            rows.append({"model": m["model"], "rule": m["rule"], "threshold": m["threshold"], "group": group,
                         "files": len(s), "recall_challenge": round(float((s >= m["threshold"]).mean()), 4),
                         "recall_test": round(float(metrics[(metrics["model"] == m["model"]) & (metrics["rule"] == m["rule"])
                                                            & (metrics["group"] == group)]["recall"].iloc[0]), 4)})
    out = pd.DataFrame(rows)
    out.to_csv("outputs/ember_challenge.csv", index=False)
    print(out[out["group"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
