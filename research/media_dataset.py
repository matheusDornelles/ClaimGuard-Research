"""Extract a versioned feature manifest from the existing public pilot samples."""

import hashlib
import json
from collections import Counter

from collect import download, image_features, music_features, text_features, video_features
from media_features import EXTRACTORS, PROCESSING

DATASETS = {
    "images": "marco-willi/synthbuster-plus",
    "music": "Octavian97/Echoes + Free Music Archive (large)",
    "video": "OmerXYZ/comgenvid",
    "writing": "liamdugan/raid",
}
HF_DATASET_API = "https://huggingface.co/api/datasets/"


def dataset_version(medium):
    if medium == "video":
        return "17f9ab6c548d9a30f5b22c09e17daee74536b653"
    source = "Octavian97/Echoes" if medium == "music" else DATASETS[medium]
    revision = json.loads(download(HF_DATASET_API + source))["sha"]
    if medium == "music":
        return f"Echoes {revision} (observed); FMA large.zip with per-item SHA-256"
    return f"HF repository {revision} (observed); indexed rows with per-item SHA-256"


def retrieve(medium):
    version = dataset_version(medium)

    def row(media, generator, item, group):
        values = EXTRACTORS[medium](media)
        raw = media.encode("utf-8") if isinstance(media, str) else media
        return {
            "medium": medium,
            "dataset": DATASETS[medium],
            "dataset_version": version,
            "id": str(item),
            "group": str(group),
            "generator": generator,
            "label": "human_created" if generator == "human" else "ai_generated",
            "processing": PROCESSING[medium],
            "sha256": hashlib.sha256(raw).hexdigest(),
            "features": [float(value) for value in values],
        }

    def image(entry):
        item = entry["row"]
        return row(
            download(item["image"]["src"]),
            "human" if item["label"] == 0 else item["source"],
            entry["row_idx"],
            item["image_id"],
        )

    def writing(text, generator, item, group):
        try:
            return row(text, generator, item, group)
        except ValueError:
            return None

    collectors = {
        "images": (image_features, image),
        "writing": (text_features, writing),
        "video": (video_features, row),
        "music": (music_features, row),
    }
    collect, extract = collectors[medium]
    return collect(extract)


def collect_manifest(medium, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{medium}.jsonl"
    rows = retrieve(medium)
    counts = Counter(row["generator"] for row in rows)
    if len(counts) != 3 or "human" not in counts or min(counts.values()) < 20:
        raise ValueError(f"Insufficient benchmark rows for {medium}: {counts}")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    temporary.replace(path)
    print(f"{medium}: {dict(counts)}", flush=True)
