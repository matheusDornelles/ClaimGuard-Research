"""Dataset manifest validation with explicit labels and leakage checks."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

LABELS = ("real", "ai_generated", "ai_edited")
REQUIRED_COLUMNS = {"image_path", "label", "dataset", "generator", "split", "group_id"}
SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class DatasetRow:
    image_path: Path
    label: str
    dataset: str
    generator: str
    split: str
    group_id: str


def load_manifest(manifest_path: Path, require_files: bool = True) -> list[DatasetRow]:
    """Load a CSV manifest, validate labels/paths, and prevent group leakage."""
    manifest_path = manifest_path.resolve()
    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Dataset manifest is missing columns: {', '.join(sorted(missing))}")
        rows: list[DatasetRow] = []
        for line_number, raw in enumerate(reader, start=2):
            image_path = Path(raw["image_path"].strip())
            image_path = (manifest_path.parent / image_path).resolve()
            label = raw["label"].strip().lower()
            split = raw["split"].strip().lower()
            dataset = raw["dataset"].strip()
            generator = raw["generator"].strip()
            group_id = raw["group_id"].strip()
            if label not in LABELS:
                raise ValueError(f"Line {line_number}: label must be one of {LABELS}.")
            if split not in SPLITS:
                raise ValueError(f"Line {line_number}: split must be one of {sorted(SPLITS)}.")
            if not dataset or not generator or not group_id:
                raise ValueError(
                    f"Line {line_number}: dataset, generator, and group_id are required."
                )
            if require_files and not image_path.is_file():
                raise ValueError(f"Line {line_number}: image file does not exist: {image_path}")
            rows.append(DatasetRow(image_path, label, dataset, generator, split, group_id))

    if not rows:
        raise ValueError("Dataset manifest contains no image rows.")
    _validate_splits(rows)
    _validate_image_identity(rows, require_files)
    return rows


def _validate_image_identity(rows: list[DatasetRow], require_files: bool) -> None:
    seen_paths: dict[Path, str] = {}
    seen_digests: dict[bytes, DatasetRow] = {}
    for row in rows:
        previous_split = seen_paths.get(row.image_path)
        if previous_split is not None:
            if previous_split != row.split:
                raise ValueError(
                    f"Data leakage: {row.image_path} appears in both "
                    f"{previous_split!r} and {row.split!r}."
                )
            continue
        seen_paths[row.image_path] = row.split
        if not require_files:
            continue

        digest = hashlib.sha256()
        with row.image_path.open("rb") as image:
            for chunk in iter(lambda: image.read(1024 * 1024), b""):
                digest.update(chunk)
        previous = seen_digests.setdefault(digest.digest(), row)
        if previous.split != row.split:
            raise ValueError(
                f"Data leakage: {previous.image_path} ({previous.split}) and "
                f"{row.image_path} ({row.split}) have identical bytes."
            )


def _validate_splits(rows: list[DatasetRow]) -> None:
    split_groups: dict[str, set[str]] = {}
    for row in rows:
        split_groups.setdefault(row.split, set()).add(row.group_id)
    for split_a, groups_a in split_groups.items():
        for split_b, groups_b in split_groups.items():
            if split_a >= split_b:
                continue
            overlap = groups_a & groups_b
            if overlap:
                examples = ", ".join(sorted(overlap)[:5])
                raise ValueError(
                    f"Data leakage: group_id values occur in both {split_a!r} and "
                    f"{split_b!r}: {examples}"
                )
