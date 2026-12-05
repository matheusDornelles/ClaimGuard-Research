"""Group-disjoint training, calibration, and held-out-generator evaluation."""

import json
from collections import defaultdict

import joblib
import numpy as np
from benchmark import ordering
from media_features import FEATURE_NAMES
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HUMAN, AI, ABSTAIN = "Likely human-created", "Likely AI-generated", "Inconclusive"


def grouped_split(rows):
    groups = defaultdict(set)
    for row in rows:
        groups[row["group"]].add(row["generator"])
    strata = defaultdict(list)
    for group, sources in groups.items():
        strata[tuple(sorted(sources))].append(group)
    assignments = {}
    for stratum in strata.values():
        ordered = sorted(stratum, key=lambda group: ordering(42, group))
        train_end, calibration_end = len(ordered) // 2, 3 * len(ordered) // 4
        assignments.update(dict.fromkeys(ordered[:train_end], "train"))
        assignments.update(dict.fromkeys(ordered[train_end:calibration_end], "calibration"))
        assignments.update(dict.fromkeys(ordered[calibration_end:], "test"))
    return assignments


def included(row, split, heldout):
    if row["split"] != split or split == "excluded_duplicate":
        return False
    if split == "test":
        return row["generator"] in ("human", heldout)
    return row["generator"] != heldout


def matrix(rows, split, heldout):
    selected = [row for row in rows if included(row, split, heldout)]
    labels = np.asarray([row["generator"] != "human" for row in selected])
    if len(np.unique(labels)) != 2:
        raise ValueError(f"{split} needs both classes for holdout {heldout}")
    return np.asarray([row["features"] for row in selected]), labels


def decisions(scores, width, in_bounds):
    result = np.full(len(scores), ABSTAIN, dtype=object)
    result[(scores < 0.5 - width) & in_bounds] = HUMAN
    result[(scores > 0.5 + width) & in_bounds] = AI
    return result


def in_range(features, minimum, maximum):
    margin = 0.05 * (maximum - minimum)
    return ((features >= minimum - margin) & (features <= maximum + margin)).all(axis=1)


def choose_width(labels, scores, support):
    # Require at most 20% empirical mistakes in each true class on calibration.
    # The minimum width rejects scores near the decision boundary even on easy data.
    candidates = sorted(
        {0.05, 0.5, *(abs(value - 0.5) for value in scores if abs(value - 0.5) > 0.05)}
    )
    for width in candidates:
        prediction = decisions(scores, width, support)
        if (
            np.mean(prediction[~labels] == AI) <= 0.20
            and np.mean(prediction[labels] == HUMAN) <= 0.20
        ):
            return float(width)
    return 0.5


def summarize(labels, scores, prediction):
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "brier": brier_score_loss(labels, scores),
        "false_positive_rate": float(np.mean(prediction[~labels] == AI)),
        "recall": float(np.mean(prediction[labels] == AI)),
        "inconclusive_rate": float(np.mean(prediction == ABSTAIN)),
        "human": int((~labels).sum()),
        "generated": int(labels.sum()),
        "false_positives": int(np.sum(prediction[~labels] == AI)),
        "true_positives": int(np.sum(prediction[labels] == AI)),
    }


def fit_variant(train, calibration, test, columns):
    x_train, y_train = train
    x_cal, y_cal = calibration
    x_test, y_test = test
    x_train, x_cal, x_test = (x[:, columns] for x in (x_train, x_cal, x_test))
    classifier = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
    classifier.fit(x_train, y_train)
    calibrated = CalibratedClassifierCV(FrozenEstimator(classifier), method="sigmoid")
    calibrated.fit(x_cal, y_cal)
    minimum = np.vstack((x_train, x_cal)).min(axis=0)
    maximum = np.vstack((x_train, x_cal)).max(axis=0)
    cal_scores = calibrated.predict_proba(x_cal)[:, 1]
    width = choose_width(y_cal, cal_scores, in_range(x_cal, minimum, maximum))
    scores = calibrated.predict_proba(x_test)[:, 1]
    pred = decisions(scores, width, in_range(x_test, minimum, maximum))
    report = summarize(y_test, scores, pred)
    report["brier_before_calibration"] = brier_score_loss(
        y_test, classifier.predict_proba(x_test)[:, 1]
    )
    report["at_0.5_without_abstention"] = summarize(
        y_test, scores, np.where(scores >= 0.5, AI, HUMAN)
    )
    report["thresholds"] = [0.5 - width, 0.5 + width]
    artifact = dict(
        model=calibrated, width=width, minimum=minimum, maximum=maximum, columns=columns
    )
    return artifact, report


def train_medium(medium, directory):
    source = directory / "data" / f"{medium}.jsonl"
    original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    by_hash = defaultdict(list)
    for row in original:
        by_hash[row["sha256"]].append(row)
    # Exclude byte duplicates conservatively, including any conflicting labels.
    rows = [copies[0] for copies in by_hash.values() if len(copies) == 1]
    assignments = grouped_split(rows)
    for row in original:
        row["split"] = (
            assignments[row["group"]] if len(by_hash[row["sha256"]]) == 1 else "excluded_duplicate"
        )
    generators = sorted({row["generator"] for row in rows} - {"human"})
    if len(generators) < 2:
        raise ValueError(f"{medium}: generator holdout needs two distinct generators")
    for row in original:
        row["holdout_roles"] = {
            generator: row["split"] if included(row, row["split"], generator) else "excluded"
            for generator in generators
        }
    (directory / f"{medium}-manifest.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in original), encoding="utf-8"
    )
    baseline, extra = FEATURE_NAMES[medium]
    results = []
    with threadpool_limits(limits=4):
        for generator in generators:
            splits = [matrix(rows, split, generator) for split in ("train", "calibration", "test")]
            result = {
                "heldout_generator": generator,
                "sample_counts": {
                    name: len(pair[1])
                    for name, pair in zip(("train", "calibration", "test"), splits, strict=True)
                },
            }
            names = baseline + extra
            base_columns = list(range(len(baseline)))
            for variant, columns in (
                ("baseline", base_columns),
                ("augmented", list(range(len(names)))),
            ):
                artifact, metrics = fit_variant(*splits, columns)
                artifact.update(medium=medium, heldout_generator=generator, feature_names=names)
                artifact["feature_names"] = [names[column] for column in columns]
                joblib.dump(artifact, directory / f"{medium}-{generator}-{variant}.joblib")
                result[variant] = metrics
            result["single_feature_additions"] = {
                name: fit_variant(*splits, [*base_columns, column])[1]
                for column, name in enumerate(extra, len(baseline))
            }
            result["delta_auc"] = result["augmented"]["roc_auc"] - result["baseline"]["roc_auc"]
            results.append(result)
    report = {
        "medium": medium,
        "processing": original[0]["processing"],
        "excluded_duplicate_rows": len(original) - len(rows),
        "default_inspector_generator_holdout": generators[0],
        "holdouts": results,
    }
    (directory / f"{medium}-metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{medium}: {[(r['heldout_generator'], round(r['delta_auc'], 3)) for r in results]}")
