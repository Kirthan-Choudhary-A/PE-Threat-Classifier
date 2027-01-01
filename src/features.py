"""The 58 model features, read from outputs/selected_features.txt (first block of non-comment lines)."""
from pathlib import Path


def selected_features():
    feats = []
    path = Path(__file__).resolve().parent.parent / "outputs" / "selected_features.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line and feats:
            break
        if line and not line.startswith("#"):
            feats.append(line)
    return feats
