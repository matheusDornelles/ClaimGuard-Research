"""Train a reference-based detector for AI recolors versus conventional color edits."""

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import requests
from collect import download
from PIL import Image, ImageOps
from PIL.ImageFilter import GaussianBlur
from scipy.ndimage import gaussian_filter
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET = "osunlp/MagicBrush"
COLORS = r"red|blue|green|yellow|orange|pink|purple|black|white|brown|gray|grey|gold|silver|beige"
COLOR_WORD = re.compile(rf"\b({COLORS})\b", re.IGNORECASE)
EDIT = re.compile(
    rf"\b(?:recolou?r|(?:change|make|turn|paint|color|colour)\b.*\b(?:{COLORS}))\b", re.IGNORECASE
)
OTHER_EDIT = re.compile(
    r"\b(add|remove|replace|delete|insert|put|text|write|logo|letters?)\b", re.IGNORECASE
)
SIZE = (256, 256)
# Manual label audit of the initial sample. These instructions replace content or material.
REPLACEMENT_INSTRUCTIONS = {
    "change the bigger bear into a brown grizzly bear",
    "change the bowl of soup to a bowl of white rice",
    "change the wooden floor into a red tile floor",
}


def load_image(raw):
    with Image.open(io.BytesIO(raw)) as image:
        return ImageOps.exif_transpose(image).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)


def normalize(image):
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return np.asarray(decoded, dtype=float) / 255


def pair_features(reference, candidate):
    lum_ref = reference @ [0.299, 0.587, 0.114]
    lum_edit = candidate @ [0.299, 0.587, 0.114]
    # Remove achromatic intensity from RGB to isolate the strongest color changes.
    color_delta = (candidate - candidate.mean(axis=2, keepdims=True)) - (
        reference - reference.mean(axis=2, keepdims=True)
    )
    color = np.linalg.norm(color_delta, axis=2)
    light = np.abs(lum_ref - lum_edit)
    high_ref = lum_ref - gaussian_filter(lum_ref, 1.2)
    high_edit = lum_edit - gaussian_filter(lum_edit, 1.2)
    structure = np.abs(high_ref - high_edit)
    affected = color >= max(0.015, np.quantile(color, 0.85))
    stable = color <= np.median(color)
    return [
        float(value)
        for value in (
            color.mean(),
            np.quantile(color, 0.95),
            affected.mean(),
            light.mean(),
            light[affected].mean() if affected.any() else 0,
            light[stable].mean(),
            structure.mean(),
            structure[affected].mean() if affected.any() else 0,
            structure[stable].mean(),
        )
    ]


def conventional_edit(source, target, mask, mode):
    # Construct ordinary masked hue/tint controls using the target color as reference.
    hsv = np.asarray(source.convert("HSV")).copy()
    target_hsv = np.asarray(target.convert("HSV"))
    colored = mask & (target_hsv[..., 1] > 35)
    if colored.sum() >= 0.1 * mask.sum():
        angle = target_hsv[..., 0][colored] * (2 * np.pi / 255)
        hue = np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) % (2 * np.pi)
        hsv[..., 0] = round(hue * 255 / (2 * np.pi))
    target_sat = float(np.median(target_hsv[..., 1][mask]))
    mix = 0.55 if mode == "hue" else 0.85
    hsv[..., 1] = np.clip((1 - mix) * hsv[..., 1] + mix * target_sat, 0, 255)
    if mode == "tint":
        # Also vary local brightness in a conventional edit so brightness alone is insufficient.
        delta = float(np.median(target_hsv[..., 2][mask])) - float(np.median(hsv[..., 2][mask]))
        hsv[..., 2] = np.clip(hsv[..., 2] + delta, 0, 255)
    colored_image = Image.frombytes("HSV", SIZE, hsv.tobytes()).convert("RGB")
    opacity = Image.fromarray((mask * 255).astype(np.uint8)).filter(GaussianBlur(1))
    return Image.composite(colored_image, source, opacity)


def collect(directory):
    import pyarrow.parquet as parquet

    directory.mkdir(parents=True, exist_ok=True)
    revision = json.loads(download(f"https://huggingface.co/api/datasets/{DATASET}"))["sha"]
    files = json.loads(
        download(f"https://huggingface.co/api/datasets/{DATASET}/tree/{revision}/data")
    )

    def extract(split, item, identifier):
        source_raw, edit_raw, mask_raw = [
            item[key]["bytes"] for key in ("source_img", "target_img", "mask_img")
        ]
        source, target = load_image(source_raw), load_image(edit_raw)
        with Image.open(io.BytesIO(mask_raw)) as mask_image:
            mask = np.asarray(mask_image.convert("L").resize(SIZE, Image.Resampling.NEAREST)) >= 128
        if not 0.005 <= mask.mean() <= 0.90:
            return []
        reference = normalize(source)
        meta = {
            "dataset": DATASET,
            "revision_observed": revision,
            "group": str(item["img_id"]),
            "id": identifier,
            "split": split,
            "instruction": item["instruction"],
            "reference_sha256": hashlib.sha256(source_raw).hexdigest(),
            "target_sha256": hashlib.sha256(edit_raw).hexdigest(),
        }
        alternatives = [
            ("ai_recolor", target),
            ("conventional_hue", conventional_edit(source, target, mask, "hue")),
            ("conventional_tint", conventional_edit(source, target, mask, "tint")),
        ]
        return [
            dict(meta, operation=operation, features=pair_features(reference, normalize(candidate)))
            for operation, candidate in alternatives
        ]

    def collect_split(task):
        split, goal = task
        rows, seen = [], set()
        for file in sorted(files, key=lambda item: item["path"]):
            name = file["path"]
            if not name.startswith(f"data/{split}-"):
                continue
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{name}"
            with RangeFile(url, file["size"]) as stream:
                source = parquet.ParquetFile(stream)
                candidates = []
                for group in range(source.num_row_groups):
                    fields = source.read_row_group(
                        group, columns=["turn_index", "instruction"], use_threads=False
                    )
                    selected = [
                        index
                        for index, item in enumerate(fields.to_pylist())
                        if item["turn_index"] == 1
                        and EDIT.search(item["instruction"])
                        and COLOR_WORD.search(item["instruction"])
                        and not OTHER_EDIT.search(item["instruction"])
                    ]
                    if selected:
                        candidates.append((group, selected))
                for group, selected in sorted(candidates, key=lambda pair: -len(pair[1])):
                    items = (
                        source.read_row_group(group, use_threads=False).take(selected).to_pylist()
                    )
                    for index, item in zip(selected, items, strict=True):
                        item_id = str(item["img_id"])
                        if item_id not in seen:
                            batch = extract(split, item, f"{name}:{group}:{index}")
                            rows.extend(batch)
                            seen.add(item_id)
                        if len(rows) >= 3 * goal:
                            print(f"{split}: {len(rows) // 3} pairs", flush=True)
                            return rows
            print(f"{split}: {len(rows) // 3} pairs after {name}", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [
            row
            for batch in pool.map(collect_split, [("train", 16), ("dev", 8), ("test", 8)])
            for row in batch
        ]
    path = directory / "manifest.jsonl"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    temporary.replace(path)
    print("Extracted:", dict(Counter(row["split"] for row in rows)), flush=True)


class RangeFile(io.RawIOBase):
    """Read only Parquet ranges needed for selected benchmark columns and groups."""

    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        end = min(self.size, self.position + size) if size >= 0 else self.size
        if self.position >= end:
            return b""
        span = f"{self.position}-{end - 1}"
        with requests.get(
            self.url, headers={"Range": f"bytes={span}"}, stream=True, timeout=45
        ) as response:
            response.raise_for_status()
            if response.status_code != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {span}/"):
                raise OSError(f"Archive did not return requested byte range {span}")
            data = response.content
        self.position += len(data)
        return data


def train(directory):
    rows = [
        json.loads(line)
        for line in (directory / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    filtered = [
        row for row in rows if row["instruction"].strip().lower() not in REPLACEMENT_INSTRUCTIONS
    ]
    excluded_pairs = (len(rows) - len(filtered)) // 3
    rows = filtered
    splits = {}
    for row in rows:
        for key in (row["group"], row["reference_sha256"], row["target_sha256"]):
            if splits.setdefault(key, row["split"]) != row["split"]:
                raise ValueError("A related image crossed splits")

    def sample(split):
        subset = [row for row in rows if row["split"] == split]
        labels = np.array([row["operation"] == "ai_recolor" for row in subset])
        if labels.sum() < 5:
            raise ValueError(f"Too few recolors in {split}")
        return np.asarray([row["features"] for row in subset]), labels

    x_train, y_train = sample("train")
    x_cal, y_cal = sample("dev")
    x_test, y_test = sample("test")
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42)
    )
    classifier.fit(x_train, y_train)
    calibrated = CalibratedClassifierCV(FrozenEstimator(classifier), method="sigmoid")
    calibrated.fit(x_cal, y_cal)
    score = calibrated.predict_proba(x_test)[:, 1]
    report = {
        "ai_source_pairs": {
            "train": int(y_train.sum()),
            "calibration": int(y_cal.sum()),
            "test": int(y_test.sum()),
        },
        "conventional_controls_per_pair": 2,
        "generator_holdout": False,
        "excluded_replacement_pairs": excluded_pairs,
        "auroc": roc_auc_score(y_test, score),
        "brier": brier_score_loss(y_test, score),
        "confusion_matrix_at_0.5": confusion_matrix(y_test, score >= 0.5).tolist(),
    }
    joblib.dump(calibrated, directory / "detector.joblib")
    (directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/recolor-detector"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect")
    commands.add_parser("train")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("original", type=Path)
    inspect.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.output)
    elif args.command == "train":
        train(args.output)
    else:
        original, candidate = [
            normalize(load_image(path.read_bytes())) for path in (args.original, args.candidate)
        ]
        model = joblib.load(args.output / "detector.joblib")
        score = model.predict_proba([pair_features(original, candidate)])[0, 1]
        print(
            json.dumps(
                {
                    "ai_recolor_score": float(score),
                    "decision": "Inconclusive",
                    "reason": "Pilot lacks validation on other AI editors and manual workflows",
                }
            )
        )


if __name__ == "__main__":
    main()
