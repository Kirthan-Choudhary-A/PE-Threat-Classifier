"""Supplementary: how many EMBER test files have a near-twin in training? (ClaMP equivalent: grouped_cv.py)

Twins here match exactly on the header, section, import, export, data-directory and Rich-header features.
Needs requirements-ember.txt.  Run from the project root:  python src/ember_twins.py"""
import numpy as np
from ember_train import extractor, vectorize

GROUPS = ("header", "section", "imports", "exports", "datadirectories", "richheader")


def main():
    edges = np.cumsum([0] + [f.dim for f in extractor.features])
    cols = np.concatenate([np.arange(edges[i], edges[i + 1])
                           for i, f in enumerate(extractor.features) if f.name in GROUPS])
    Xtr, _, _ = vectorize("train")
    Xte, yte, _ = vectorize("test")
    train = {row[cols].tobytes() for row in Xtr}
    twin = np.array([row[cols].tobytes() in train for row in Xte])
    text = f"{twin.sum()} of {len(twin)} test files have a near-twin in training ({yte[twin].sum()} of them malware)\n"
    open("outputs/ember_twins.txt", "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
