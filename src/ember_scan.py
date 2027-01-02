"""Score real PE files with the EMBER2024 models. Static parsing only; nothing is executed.

The features come from the same extractor as the training data, so none are guessed.
Needs the requirements-ember.txt environment and the models written by ember_train.py.
    python src/ember_scan.py <file>...   JSON on stdout (used by the dashboard)
    python src/ember_scan.py --probe     false-alarm test on installed programs -> outputs/ember_probe.txt"""
import json
import os
import random
import sys
from pathlib import Path

import joblib

MODELS = {"Logistic Regression": "logistic_regression", "Decision Tree": "decision_tree",
          "Random Forest": "random_forest"}
MODEL_DIR = Path(os.environ.get("EMBER_DIR", Path.home() / "datasets" / "ember2024")) / "models"


def scorer():
    from thrember.features import PEFeatureExtractor
    extractor = PEFeatureExtractor()
    models = {n: joblib.load(MODEL_DIR / f"{f}.joblib") for n, f in MODELS.items()}

    def score(path):
        x = extractor.feature_vector(Path(path).read_bytes()).reshape(1, -1)
        return {n: float(m.predict_proba(x)[0, 1]) for n, m in models.items()}

    return score


def probe():
    """Same files as probe_benign_files.py (assumed benign, not verified), so the two can be compared."""
    import pefile
    from probe_benign_files import candidates
    score = scorer()
    lines = ["EMBER2024 models on files installed on this PC (assumed benign; no malware used)", ""]
    for title, exts, seed, n, want_dll in [("EXE files", (".exe",), 7, 80, False), ("DLL files", (".dll",), 42, 60, True)]:
        random.seed(seed)
        pool = candidates(exts, 6000)
        res = []
        for p in random.sample(pool, min(n, len(pool))):
            try:
                with pefile.PE(p, fast_load=True) as pe:
                    if pe.is_dll() != want_dll:
                        continue
                res.append(score(p))
            except Exception as e:  # unreadable or malformed file: count what parses
                print(f"skipped {p}: {type(e).__name__}", file=sys.stderr)
        lines.append(f"{title}: {len(res)} scanned (sampling seed {seed})")
        for m in MODELS:
            lines.append(f"  {m}: flagged {sum(r[m] >= 0.5 for r in res)}/{len(res)} as potentially malicious; "
                         f"highest score {max(r[m] for r in res):.3f}")
        lines.append("")
    Path("outputs/ember_probe.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        probe()
    else:
        score = scorer()
        print(json.dumps([score(p) for p in sys.argv[1:]]))
