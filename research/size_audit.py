"""Measure how explicit size affects calibrated image and writing decisions."""

import json
from pathlib import Path

from media_models import fit_variant, grouped_split, matrix


def audit(rows):
    assignments = grouped_split(rows)
    assigned = [{**row, "split": assignments[row["group"]]} for row in rows]
    generators = sorted({row["generator"] for row in assigned} - {"human"})
    split_names = ("train", "calibration", "test")
    results = []
    for generator in generators:
        splits = [matrix(assigned, name, generator) for name in split_names]
        results.append({
            "generator": generator,
            "sample_counts": {
                name: len(labels) for name, (_, labels) in zip(split_names, splits, strict=True)
            },
            # Use the manuscript's unordered baseline, excluding local repetition.
            "baseline": fit_variant(*splits, [0, 1, 2, 3])[1],
            "size_only": fit_variant(*splits, [0])[1],
            "without_size": fit_variant(*splits, [1, 2, 3])[1],
        })
    return results


if __name__ == "__main__":
    directory = Path(__file__).parent / "results"
    results = {}
    for medium in ("images", "writing"):
        path = directory / f"{medium}-features.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        results[medium] = audit(rows)
    print(json.dumps(results, indent=2, allow_nan=False))
