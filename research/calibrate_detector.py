"""Train and calibrate a binary image detector on matched Synthbuster Plus images."""

import argparse
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from benchmark import ordering
from collect import download, image_features
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from cifake_detector import features  # noqa: E402

TRAIN_GENERATOR = "FLUX.1-schnell"
TEST_GENERATOR = "SD3-medium"
REAL = "raise1k"


def jpeg_features(raw):
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        rgb = rgb.resize((512, 512), Image.Resampling.LANCZOS)
        with io.BytesIO() as buffer:
            rgb.save(buffer, format="JPEG", quality=75)
            return features(buffer.getvalue())


def extract(entry):
    row = entry["row"]
    raw = download(row["image"]["src"])
    return {
        "id": entry["row_idx"],
        "group": row["image_id"],
        "source": row["source"],
        "original": features(raw).tolist(),
        "normalized": jpeg_features(raw).tolist(),
    }


def evaluate(labels, scores):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= 0.5, labels=[False, True]).ravel()
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "brier": brier_score_loss(labels, scores),
        "false_positives": int(fp),
        "real_images": int(tn + fp),
        "true_positives": int(tp),
        "generated_images": int(fn + tp),
    }


def train(output):
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "synthbuster-features.jsonl"
    if cache.exists():
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    else:
        rows = image_features(extract)
        cache.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    groups = sorted({row["group"] for row in rows}, key=lambda group: ordering(42, group))
    observed = {(row["group"], row["source"]) for row in rows}
    expected = {
        (group, source) for group in groups for source in (REAL, TRAIN_GENERATOR, TEST_GENERATOR)
    }
    if len(groups) != 60 or len(rows) != 180 or observed != expected:
        raise ValueError("Expected 60 distinct source groups with three images each")
    splits = {"train": groups[:30], "calibration": groups[30:45], "test": groups[45:]}

    def sample(split, generator):
        subset = [
            row
            for row in rows
            if row["group"] in splits[split] and row["source"] in (REAL, generator)
        ]
        return (
            np.asarray([row["normalized"] for row in subset]),
            np.asarray([row["source"] != REAL for row in subset]),
            np.asarray([row["original"] for row in subset]),
        )

    x_train, y_train, _ = sample("train", TRAIN_GENERATOR)
    x_cal, y_cal, _ = sample("calibration", TRAIN_GENERATOR)
    x_test, y_test, x_original = sample("test", TEST_GENERATOR)
    baseline = joblib.load(ROOT / "artifacts" / "cifake-detector.joblib")
    with threadpool_limits(limits=4):
        classifier = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
        classifier.fit(x_train, y_train)
        calibrated = CalibratedClassifierCV(FrozenEstimator(classifier), method="sigmoid")
        calibrated.fit(x_cal, y_cal)
        scores = {
            "cifake": baseline.predict_proba(x_original)[
                :, list(baseline.classes_).index("ai_generated")
            ],
            "retrained": classifier.predict_proba(x_test)[:, 1],
            "calibrated": calibrated.predict_proba(x_test)[:, 1],
        }
    report = {
        "dataset": "marco-willi/synthbuster-plus",
        "resize": [512, 512],
        "jpeg_quality": 75,
        "train_and_calibration_generator": TRAIN_GENERATOR,
        "test_generator": TEST_GENERATOR,
        "groups": splits,
        "metrics_at_threshold_0.5": {
            name: evaluate(y_test, score) for name, score in scores.items()
        },
    }
    joblib.dump(calibrated, output / "detector.joblib")
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics_at_threshold_0.5"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "synthbuster-detector")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    predict = commands.add_parser("predict")
    predict.add_argument("image", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args.output)
    else:
        model = joblib.load(args.output / "detector.joblib")
        score = model.predict_proba([jpeg_features(args.image.read_bytes())])[0, 1]
        print(json.dumps({"ai_generated_score": float(score)}))


if __name__ == "__main__":
    main()
