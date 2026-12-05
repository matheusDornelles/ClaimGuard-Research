"""Train and run a binary CIFAKE image classifier using local files."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

LABELS = ("real", "ai_generated")
SEED = 42


def features(raw: bytes) -> np.ndarray:
    with Image.open(BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels = np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS)) / 255

    # Summarize color and local changes separately from frequency content.
    values = [pixels.mean(axis=(0, 1)), pixels.std(axis=(0, 1))]
    for axis in (0, 1):
        differences = np.abs(np.diff(pixels, axis=axis))
        values.append(np.quantile(differences, [0.25, 0.5, 0.75, 0.9, 0.99], axis=(0, 1)).ravel())
    spectrum = np.log1p(np.abs(dctn(pixels, axes=(0, 1), norm="ortho")) ** 2)
    for vertical in np.array_split(spectrum, 8, axis=0):
        for band in np.array_split(vertical, 8, axis=1):
            values.append(band.mean(axis=(0, 1)))
    return np.concatenate(values)


def train(manifest: Path, artifact: Path, report: Path) -> None:
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    rng = np.random.default_rng(SEED)
    seen = set()
    duplicates = Counter()
    samples = {}
    for split, per_label in (("train", 5000), ("test", 2000)):
        matrix, labels = [], []
        for label in LABELS:
            candidates = sorted(
                row["image_path"] for row in rows if row["split"] == split and row["label"] == label
            )
            count = 0
            for index in rng.permutation(len(candidates)):
                raw = (manifest.parent / candidates[index]).read_bytes()
                digest = hashlib.sha256(raw).digest()
                if digest in seen:
                    duplicates[split] += 1
                    continue
                seen.add(digest)
                matrix.append(features(raw))
                labels.append(label)
                count += 1
                if count == per_label:
                    break
            if count != per_label:
                raise ValueError(
                    f"{split}: expected {per_label} distinct {label} images, got {count}"
                )
        samples[split] = np.asarray(matrix), np.asarray(labels)
        print(f"Prepared {len(labels)} {split} images", flush=True)

    classifier = HistGradientBoostingClassifier(
        max_iter=160, early_stopping=False, random_state=SEED
    )
    x_test, y_test = samples["test"]
    with threadpool_limits(limits=4):
        classifier.fit(*samples["train"])
        predicted = classifier.predict(x_test)
        score = classifier.predict_proba(x_test)[:, list(classifier.classes_).index("ai_generated")]
    metrics = {
        "dataset": "CIFAKE",
        "seed": SEED,
        "train_images": 10000,
        "test_images": 4000,
        "byte_identical_images_skipped": dict(duplicates),
        "accuracy": accuracy_score(y_test, predicted),
        "roc_auc": roc_auc_score(y_test == "ai_generated", score),
        "label_order": LABELS,
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=LABELS).tolist(),
        "evaluation": "Separate CIFAKE test images. Same generator family as the training set.",
    }
    artifact.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, artifact)
    report.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/cifake-detector.joblib"))
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--manifest", type=Path, default=Path("datasets/cifake-manifest.csv"))
    training.add_argument("--report", type=Path, default=Path("reports/cifake-detector.json"))
    prediction = commands.add_parser("predict")
    prediction.add_argument("image", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train(args.manifest, args.model, args.report)
    else:
        classifier = joblib.load(args.model)
        with threadpool_limits(limits=4):
            probabilities = classifier.predict_proba([features(args.image.read_bytes())])[0]
        print(
            json.dumps(
                dict(zip(classifier.classes_, probabilities.tolist(), strict=True)), indent=2
            )
        )


if __name__ == "__main__":
    main()
