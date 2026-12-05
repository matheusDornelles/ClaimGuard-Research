"""Acquire the public pilot sample and export derived features without redistributing media."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.parse import quote

import imageio_ffmpeg
import numpy as np
from PIL import Image
import requests
from remotezip import RemoteZip

from benchmark import neighbor_iqr, ordering, repetition

HF = "https://huggingface.co/datasets/"
VIEWER = "https://datasets-server.huggingface.co/"
VIDEO = HF + "OmerXYZ/comgenvid/resolve/17f9ab6c548d9a30f5b22c09e17daee74536b653/"
COUNT = 60
SEED = 20261201


def download(url, **kwargs):
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=40, **kwargs)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def viewer(endpoint, dataset, config, split, **query):
    params = dict(dataset=dataset, config=config, split=split, **query)
    return json.loads(download(VIEWER + endpoint, params=params))["rows"]


def feature_row(medium, generator, item, group, vectors, size, edges=None):
    vectors = np.asarray(vectors)
    if len(vectors) < 3:
        raise ValueError(f"Too few units for {item}")
    if edges is None:
        edges = [(i, i + 1) for i in range(len(vectors) - 1)]
    norms = np.linalg.norm(vectors, axis=1)
    unit = vectors / np.where(norms == 0, 1, norms)[:, None]
    mean = unit.mean(axis=0)
    features = [np.log1p(size), np.log1p(norms.mean()), np.log1p(norms.std()),
                np.linalg.norm(mean), repetition(vectors, edges)]
    return dict(medium=medium, generator=generator, id=item, group=group,
                features=[float(value) for value in features],
                neighbor_iqr=neighbor_iqr(vectors, edges))


def text_features(extract=None):
    by_source = {}
    for model in ("human", "gpt4", "llama-chat"):
        where = f'"domain" = \'abstracts\' AND "attack" = \'none\' AND "model" = \'{model}\''
        if model != "human":
            where += ' AND "decoding" = \'greedy\' AND "repetition_penalty" = \'no\''
        for offset in (0, 100):
            rows = viewer("filter", "liamdugan/raid", "raid", "train",
                          where=where, offset=offset, length=100)
            for entry in rows:
                row = entry["row"]
                units = [re.findall(r"[a-z]+", s.lower())
                         for s in re.split(r"(?<=[.!?])\s+", row["generation"])]
                units = [words for words in units if words]
                if len(units) < 3:
                    continue
                if extract is not None:
                    item = extract(row["generation"], model, row["id"], row["source_id"])
                    if item is not None:
                        by_source.setdefault(row["source_id"], {})[model] = item
                    continue
                vectors = np.zeros((len(units), 2048))
                for i, words in enumerate(units):
                    for word, count in Counter(words).items():
                        index = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4]) % 2048
                        vectors[i, index] += count
                item = feature_row("writing", model, row["id"], row["source_id"], vectors,
                                   sum(map(len, units)))
                by_source.setdefault(row["source_id"], {})[model] = item
    groups = sorted((g for g, rows in by_source.items() if len(rows) == 3),
                    key=lambda g: ordering(SEED, g))
    return [item for g in groups[:COUNT] for item in by_source[g].values()]


def ffmpeg(raw, args):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input"
        path.write_bytes(raw)
        return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "1",
                               "-i", str(path), *args, "pipe:1"], capture_output=True,
                              check=True, timeout=45).stdout


def video_features(extract_media=None):
    entries = [json.loads(line) for line in download(VIDEO + "metadata.jsonl").splitlines()]
    groups = {}
    for row in entries:
        path = row["file_name"]
        if row["duration_seconds"] < 4:
            continue
        source = row["source_model"]
        group = row["filename"].rsplit("_", 2)[0] if source == "MSVD" else path
        groups.setdefault(source, {}).setdefault(group, row)

    def extract(pair):
        group, row = pair
        path = row["file_name"]
        data = download(VIDEO + quote(path))
        source = row["source_model"]
        if extract_media is not None:
            return extract_media(data, "human" if source == "MSVD" else source, path, group)
        decoded = ffmpeg(data, ["-an", "-vf", "fps=4,scale=16:16,format=gray",
                                "-frames:v", "16", "-threads", "1", "-f", "rawvideo"])
        frames = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 256).astype(float) / 255
        if len(frames) != 16:
            raise ValueError(f"Expected 16 decoded frames for {path}")
        return feature_row("video", "human" if source == "MSVD" else source, path, group,
                           frames - frames.mean(axis=1, keepdims=True), len(frames))

    sample = [pair for source in sorted(groups) for pair in
              sorted(groups[source].items(), key=lambda p: ordering(SEED, p[0]))[:COUNT]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(extract, sample))


def image_row(entry):
    row = entry["row"]
    asset = row["image"]
    data = download(asset["src"])
    with Image.open(io.BytesIO(data)) as im:
        pixels = np.asarray(im.convert("L").resize((64, 64), Image.Resampling.LANCZOS)) / 255
    vectors = pixels.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
    edges = [(y * 8 + x, ny * 8 + nx) for y in range(8) for x in range(8)
             for ny, nx in ((y + 1, x), (y, x + 1)) if ny < 8 and nx < 8]
    source = str(row["source"])
    return feature_row("images", "human" if row["label"] == 0 else source, str(entry["row_idx"]),
                       str(row["image_id"]), vectors - vectors.mean(axis=1, keepdims=True),
                       asset["height"] * asset["width"], edges)


def image_features(extract=image_row):
    dataset = "marco-willi/synthbuster-plus"
    pages = [(source, start + i) for source, start in
             [("raise1k", 1800), ("FLUX.1-schnell", 2000), ("SD3-medium", 2600)]
             for i in range(0, 80, 10)]

    def fetch(page):
        source, offset = page
        rows = viewer("rows", dataset, "default", "test", offset=offset, length=10)
        if any(row["row"]["source"] != source for row in rows):
            raise ValueError(f"Dataset ordering changed at {offset}")
        return rows

    with ThreadPoolExecutor(max_workers=8) as pool:
        by_reference = {}
        for entries in pool.map(fetch, pages):
            for entry in entries:
                by_reference.setdefault(entry["row"]["image_id"], []).append(entry)
        groups = sorted((g for g in by_reference if len(by_reference[g]) == 3),
                        key=lambda g: ordering(SEED, g))[:COUNT]
        return list(pool.map(extract, [entry for g in groups for entry in by_reference[g]]))


ECHOES = HF + "Octavian97/Echoes/resolve/main/Echoes.zip?download=true"
FMA = "https://os.unil.cloud.switch.ch/fma/fma_"


def music_features(extract_media=None):
    with RemoteZip(ECHOES, timeout=45) as archive:
        manifest = archive.read("Echoes/dataset_manifest.csv").decode("utf-8-sig")
    references = {}
    for row in csv.DictReader(io.StringIO(manifest)):
        if row["type"] == "TTA" and row["generator"] in ("suno", "udio") and float(row["duration"]) >= 20:
            references.setdefault(row["original_audio"].casefold(), {})[row["generator"]] = row

    matched = {}
    with RemoteZip(FMA + "metadata.zip", timeout=60) as archive:
        with archive.open("fma_metadata/tracks.csv") as tracks:
            reader = csv.reader(io.TextIOWrapper(tracks, encoding="utf-8"))
            categories, fields = next(reader), next(reader)
            next(reader)
            columns = {(category, field): i for i, (category, field) in enumerate(zip(categories, fields))}
            for row in reader:
                title = row[columns["track", "title"]]
                artist = row[columns["artist", "name"]]
                key = f"{title} - {artist}".casefold()
                if key in references and len(references[key]) == 2:
                    track = f"{int(row[0]):06d}"
                    group = row[columns["artist", "id"]] or artist.casefold()
                    matched.setdefault(key, []).append((track, group))

    def extract(batch):
        features = []
        with RemoteZip(ECHOES, timeout=60) as generated, RemoteZip(FMA + "large.zip", timeout=60) as human:
            for key, track, group in batch:
                path = f"fma_large/{track[:3]}/{track}.mp3"
                variants = [("human", path, human)]
                variants += [(model, "Echoes/" + row["path_in_dataset"], generated)
                             for model, row in sorted(references[key].items())]
                for model, item, archive in variants:
                    media = archive.read(item)
                    if extract_media is not None:
                        features.append(extract_media(media, model, item, group))
                        continue
                    raw = ffmpeg(media, ["-vn", "-ac", "1", "-ar", "8000",
                                                     "-t", "20", "-f", "f32le"])
                    samples = np.frombuffer(raw, dtype="<f4")
                    if len(samples) < 160000:
                        raise ValueError(f"Music file shorter than 20 seconds: {item}")
                    windows = samples[:160000].reshape(20, 8, 1000) * np.hanning(1000)
                    power = np.abs(np.fft.rfft(windows, axis=-1)).mean(axis=1)[:, 1:]
                    bands = np.stack([part.mean(axis=1) for part in np.array_split(power, 25, axis=1)], axis=1)
                    features.append(feature_row("music", model, item, group, np.log1p(bands), 20))
        return features

    with RemoteZip(FMA + "large.zip", timeout=60) as archive:
        available = set(archive.namelist())
    sample = []
    for key in sorted(matched, key=lambda g: ordering(SEED, g)):
        candidates = [(track, group) for track, group in matched[key]
                      if f"fma_large/{track[:3]}/{track}.mp3" in available]
        if len(candidates) == 1:
            sample.append((key, *candidates[0]))
    print(f"Matched {len(sample)} music references", flush=True)
    sample = sample[:COUNT]
    with ThreadPoolExecutor(max_workers=6) as pool:
        return [item for batch in pool.map(extract, [sample[i::6] for i in range(6)]) for item in batch]


def main():
    functions = dict(writing=text_features, video=video_features, images=image_features, music=music_features)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("medium", choices=functions)
    parser.add_argument("--output", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    rows = functions[args.medium]()
    counts = Counter(row["generator"] for row in rows)
    if len(counts) < 3 or min(counts.values()) < 20 or "human" not in counts:
        raise ValueError(f"Insufficient usable examples for {args.medium}: {counts}")
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / f"{args.medium}-features.jsonl"
    file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(args.medium, counts)


if __name__ == "__main__":
    main()
