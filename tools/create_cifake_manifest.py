"""Create a ClaimGuard manifest from the CIFAKE dataset layout."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(r"C:\Datasets\CIFAKE\DATASET"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/cifake-manifest.csv"),
    )
    parser.add_argument("--validation-fraction", type=int, default=10)
    args = parser.parse_args()

    if not 1 <= args.validation_fraction <= 50:
        parser.error("--validation-fraction must be between 1 and 50")

    dataset_root = args.dataset.resolve()
    if not dataset_root.is_dir():
        parser.error(f"Dataset directory does not exist: {dataset_root}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=["image_path", "label", "dataset", "generator", "split", "group_id"],
        )
        writer.writeheader()

        for split in ("train", "test"):
            for directory_name, label, generator in (
                ("REAL", "real", "real"),
                ("FAKE", "ai_generated", "stable-diffusion-1.4"),
            ):
                image_dir = dataset_root / split / directory_name
                if not image_dir.is_dir():
                    parser.error(f"Missing CIFAKE directory: {image_dir}")

                for image_path in sorted(image_dir.iterdir()):
                    if not image_path.is_file() or image_path.suffix.lower() not in {
                        ".jpg",
                        ".jpeg",
                        ".png",
                        ".webp",
                    }:
                        continue

                    manifest_split = split
                    if split == "train":
                        digest = hashlib.sha256(image_path.stem.encode("utf-8")).digest()
                        bucket = int.from_bytes(digest[:2], "big") % 100
                        manifest_split = (
                            "validation" if bucket < args.validation_fraction else "train"
                        )

                    writer.writerow(
                        {
                            "image_path": str(image_path.resolve()),
                            "label": label,
                            "dataset": "cifake-v1",
                            "generator": generator,
                            "split": manifest_split,
                            "group_id": f"{split.lower()}-{image_path.stem}",
                        }
                    )
                    row_count += 1

    print(f"Wrote {row_count:,} rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
