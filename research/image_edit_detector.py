"""Train a three-class image pilot with a held-out editing tool and generator."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
from benchmark import ordering
from collect import HF, download, viewer
from collect import image_features as synthbuster
from media_features import PROCESSING, image_features
from media_models import in_range
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CLASSES = ["ai_edited", "ai_generated", "human_created"]
DISPLAY = ["Likely AI-edited", "Likely AI-generated", "Likely human-created"]
FRAGFAKE = "Vincent-HKUSTGZ/FragFake"
FRAG_REVISION = "dbc9ad825789bb11f1cbe34d91affa89c5e9ec3d"
SYNTHBUSTER = "marco-willi/synthbuster-plus"
TEST_TOOL = "Gemini-IG"
FIT_TOOL = "MagicBrush"
TEST_GENERATOR = "SD3-medium"
FIT_GENERATOR = "FLUX.1-schnell"


def feature_row(url, label, tool, group, item, dataset, revision, split):
    raw = download(url)
    return {
        "dataset": dataset,
        "revision": revision,
        "id": str(item),
        "group": group,
        "label": label,
        "tool": tool,
        "split": split,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "processing": PROCESSING["images"],
        "features": [float(value) for value in image_features(raw, local_residual=True)],
    }


def fragfake_jobs():
    pages = [
        (tool, difficulty, offset)
        for tool in (FIT_TOOL, TEST_TOOL)
        for difficulty in ("easy", "hard")
        for offset in (0, 50, 100, 150)
    ]

    def fetch(page):
        tool, difficulty, offset = page
        entries = viewer("rows", FRAGFAKE, f"{tool}-{difficulty}", "test", offset=offset, length=50)
        return [(tool, row["row"]["images"][0]) for row in entries]

    originals, edits = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in pool.map(fetch, pages):
            for tool, path in page:
                match = re.search(r"_(\d{12})(?:_|\.)", path)
                if match is None:
                    continue
                group = match[1]
                if path.startswith("Image/original/"):
                    originals[group] = path
                elif path.startswith(f"Image/{tool}/"):
                    edits.setdefault((tool, group), set()).add(path)

    groups = sorted(originals, key=lambda group: ordering(42, group))
    used = Counter()
    targets = {"train": 40, "calibration": 20, "test": 24}
    for group in groups:
        bucket = int.from_bytes(ordering(17, group)[:2], "big") % 4
        split = ("train", "train", "calibration", "test")[bucket]
        tool = TEST_TOOL if split == "test" else FIT_TOOL
        candidates = edits.get((tool, group))
        if not candidates or used[split] >= targets[split]:
            continue
        used[split] += 1
        edited = min(candidates, key=lambda item: ordering(42, item))
        for item, label, producer in (
            (originals[group], "human_created", "camera"),
            (edited, "ai_edited", tool),
        ):
            url = f"{HF}{FRAGFAKE}/resolve/{FRAG_REVISION}/{quote(item)}"
            yield url, label, producer, f"coco:{group}", item, FRAGFAKE, FRAG_REVISION, split
    if any(used[split] < 10 for split in targets):
        raise ValueError(f"Too few FragFake pairs: {dict(used)}")


def collect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    jobs = list(fragfake_jobs())
    print(f"Selected {len(jobs) // 2} original/edit pairs", flush=True)
    revision = json.loads(download(f"https://huggingface.co/api/datasets/{SYNTHBUSTER}"))["sha"]

    def extract(entry):
        row = entry["row"]
        group = str(row["image_id"])
        bucket = int.from_bytes(ordering(42, group)[:2], "big") % 4
        split = ("train", "train", "calibration", "test")[bucket]
        generator = TEST_GENERATOR if split == "test" else FIT_GENERATOR
        if row["label"] != 0 and row["source"] != generator:
            return None
        label = "human_created" if row["label"] == 0 else "ai_generated"
        tool = "camera" if label == "human_created" else generator
        return feature_row(
            row["image"]["src"],
            label,
            tool,
            f"raise:{group}",
            entry["row_idx"],
            SYNTHBUSTER,
            f"{revision} (observed; indexed rows)",
            split,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda job: feature_row(*job), jobs))
    rows.extend(row for row in synthbuster(extract) if row is not None)
    target = directory / "manifest.jsonl"
    staged = target.with_suffix(".tmp")
    staged.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    staged.replace(target)
    print(f"Collected {len(rows)} feature rows", flush=True)


def train(directory):
    manifest = directory / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    groups, hashes = {}, {}
    for row in rows:
        split = row["split"]
        if (
            groups.setdefault(row["group"], split) != split
            or hashes.setdefault(row["sha256"], split) != split
        ):
            raise ValueError("A source group or exact duplicate crossed splits")
    samples = {}
    for split in ("train", "calibration", "test"):
        subset = [r for r in rows if r["split"] == split]
        labels = np.asarray([r["label"] for r in subset])
        if sorted(set(labels)) != CLASSES:
            raise ValueError(f"Expected all three classes in {split}")
        samples[split] = np.asarray([r["features"] for r in subset]), labels
    x_train, y_train = samples["train"]
    x_cal, y_cal = samples["calibration"]
    x_test, y_test = samples["test"]
    minimum = np.vstack((x_train, x_cal)).min(axis=0)
    maximum = np.vstack((x_train, x_cal)).max(axis=0)
    with threadpool_limits(limits=4):
        base = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42)
        )
        base.fit(x_train, y_train)
        model = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        model.fit(x_cal, y_cal)
        cal_scores = model.predict_proba(x_cal)
        scores = model.predict_proba(x_test)
        raw_scores = base.predict_proba(x_test)
    selected = cal_scores.argmax(axis=1)
    thresholds = []
    for index, label in enumerate(CLASSES):
        best = 1.0
        for candidate in sorted({0.55, *cal_scores[selected == index, index]}):
            accepted = (selected == index) & (cal_scores[:, index] >= candidate)
            if (
                candidate >= 0.55
                and accepted.sum() >= 3
                and np.mean(y_cal[accepted] == label) >= 0.80
            ):
                best = float(candidate)
                break
        thresholds.append(best)
    predicted = scores.argmax(axis=1)
    decision = (scores.max(axis=1) >= np.asarray(thresholds)[predicted]) & in_range(
        x_test, minimum, maximum
    )
    forced = np.asarray(CLASSES)[predicted]
    target = y_test[:, None] == np.asarray(CLASSES)
    report = {
        "class_order": CLASSES,
        "heldout_edit_tool": TEST_TOOL,
        "heldout_generator": TEST_GENERATOR,
        "counts": {split: dict(Counter(labels.tolist())) for split, (_, labels) in samples.items()},
        "confusion_matrix_without_abstention": confusion_matrix(
            y_test, forced, labels=CLASSES
        ).tolist(),
        "accuracy_without_abstention": float(np.mean(forced == y_test)),
        "macro_ovr_auroc": roc_auc_score(y_test, scores, labels=CLASSES, multi_class="ovr"),
        "multiclass_brier_before": float(np.mean(np.sum((raw_scores - target) ** 2, axis=1))),
        "multiclass_brier_after": float(np.mean(np.sum((scores - target) ** 2, axis=1))),
        "thresholds": dict(zip(CLASSES, thresholds, strict=True)),
        "accepted": int(decision.sum()),
        "correct_accepted": int(np.sum(decision & (forced == y_test))),
        "inconclusive": int((~decision).sum()),
    }
    joblib.dump(
        dict(model=model, thresholds=thresholds, minimum=minimum, maximum=maximum),
        directory / "detector.joblib",
    )
    (directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def predict(raw, directory, confirmed_scope):
    artifact = joblib.load(directory / "detector.joblib")
    values = np.asarray([image_features(raw, local_residual=True)])
    scores = artifact["model"].predict_proba(values)[0]
    best = int(scores.argmax())
    within_range = in_range(values, artifact["minimum"], artifact["maximum"])[0]
    accepted = confirmed_scope and within_range and scores[best] >= artifact["thresholds"][best]
    return {
        "decision": DISPLAY[best] if accepted else "Inconclusive",
        "class_scores": dict(zip(CLASSES, scores.tolist(), strict=True)),
        "calibration_scope": "Synthbuster Plus photos and generated images; FragFake object edits",
        "calibration_limits": "Exploratory; recolors may differ from benchmark edits",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "train"])
    parser.add_argument("--output", type=Path, default=Path("artifacts/image-edit-detector"))
    args = parser.parse_args()
    (collect if args.command == "collect" else train)(args.output)


if __name__ == "__main__":
    main()
