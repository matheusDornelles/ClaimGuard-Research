"""Evaluate local repetition on source-disjoint held-out generator folds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def neighbor_similarities(vectors, edges):
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(norms == 0, 1, norms)
    left, right = np.asarray(edges).T
    return unit, np.einsum("ij,ij->i", unit[left], unit[right])


def repetition(vectors, edges):
    unit, similarities = neighbor_similarities(vectors, edges)
    n = len(unit)
    total = unit.sum(axis=0)
    expected = (total @ total - np.square(unit).sum()) / (n * (n - 1))
    return float(similarities.mean() - expected)


def neighbor_iqr(vectors, edges):
    _, similarities = neighbor_similarities(vectors, edges)
    lower, upper = np.quantile(similarities, [.25, .75])
    return float(upper - lower)


def ordering(seed, key):
    return hashlib.sha256(f"{seed}:{key}".encode()).digest()


def evaluate(rows, without_size=False, with_iqr=False):
    results = []
    for medium in sorted({r["medium"] for r in rows}):
        subset = sorted((r for r in rows if r["medium"] == medium), key=lambda r: r["id"])
        if without_size and medium not in {"images", "writing"}:
            continue
        generators = sorted({r["generator"] for r in subset} - {"human"})
        groups = sorted({r["group"] for r in subset}, key=lambda g: ordering(500, g))
        group_fold = {group: i % 4 for i, group in enumerate(groups)}
        for generator in generators:
            predictions = []
            for fold in range(4):
                train = [r for r in subset if group_fold[r["group"]] != fold and r["generator"] != generator]
                test = [r for r in subset if group_fold[r["group"]] == fold and r["generator"] in ("human", generator)]
                if not test:
                    continue
                start = int(without_size)
                def features(row):
                    values = row["features"][start:]
                    return values + [row["neighbor_iqr"]] if with_iqr else values

                x_train = np.array([features(r) for r in train])
                x_test = np.array([features(r) for r in test])
                y_train = [r["generator"] != "human" for r in train]
                scores = []
                for end in (-1, None):
                    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
                    model.fit(x_train[:, :end], y_train)
                    scores.append(model.predict_proba(x_test[:, :end])[:, 1])
                predictions.extend((r["group"], r["generator"] != "human", b, a)
                                   for r, b, a in zip(test, *scores))
            rng = np.random.default_rng(500)
            labels, baseline, augmented = np.asarray([p[1:] for p in predictions]).T
            base_auc = roc_auc_score(labels, baseline)
            aug_auc = roc_auc_score(labels, augmented)
            blocks = {}
            for i, (group, *_) in enumerate(predictions):
                blocks.setdefault(group, []).append(i)
            blocks = list(blocks.values())
            differences = []
            for _ in range(1000):
                idx = [i for b in rng.integers(len(blocks), size=len(blocks)) for i in blocks[b]]
                if np.unique(labels[idx]).size == 2:
                    differences.append(roc_auc_score(labels[idx], augmented[idx]) -
                                       roc_auc_score(labels[idx], baseline[idx]))
            results.append(dict(analysis="size-free" if without_size else "primary",
                                medium=medium, generator=generator, human=int(sum(labels == 0)),
                                generated=int(sum(labels == 1)), baseline=base_auc, augmented=aug_auc,
                                delta=aug_auc-base_auc, ci_low=float(np.quantile(differences, .025)),
                                ci_high=float(np.quantile(differences, .975))))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("research/results"))
    parser.add_argument("--neighbor-iqr", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for file in sorted(args.directory.glob("*-features.jsonl"))
            for line in file.read_text(encoding="utf-8").splitlines()]
    if not rows:
        parser.error("No feature files found")
    results = evaluate(rows, with_iqr=args.neighbor_iqr) + evaluate(
        rows, without_size=True, with_iqr=args.neighbor_iqr
    )
    filename = "neighbor-iqr-metrics.csv" if args.neighbor_iqr else "metrics.csv"
    with (args.directory / filename).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2))
