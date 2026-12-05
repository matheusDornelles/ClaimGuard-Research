# Reproduce the ClaimGuard cross-media pilot

The [four-format detector experiment](media-detector.md) has its own collection,
training, inspection commands, and results.

### Binary image detector calibration

This experiment reuses the 60 matched Synthbuster Plus groups from the pilot and
compares against the trained CIFAKE artifact. It resizes and JPEG-encodes both
classes identically before fitting a logistic regression and a separate sigmoid
calibrator. Train, calibration, and test use 30, 15, and 15 disjoint source groups.
Training and calibration use FLUX.1-schnell variants. The test uses SD3-medium.
JPEG re-encoding is a controlled transformation, with no claim of matching WhatsApp.

```powershell
.\.venv\Scripts\python tools/cifake_detector.py train
.\.venv\Scripts\python research/calibrate_detector.py train
.\.venv\Scripts\python research/calibrate_detector.py predict 'C:\path\to\image.jpg'
```

The calibration script saves the fitted model, grouped split IDs, metrics, and
cached derived features under `artifacts/synthbuster-detector`. Raw benchmark
images are processed in memory. The 30-image test is exploratory, and the
predict command returns a model score without determining provenance.

### Follow-up experiment on local variation

The feature `neighbor_iqr` is the 75th percentile minus the 25th percentile of
adjacent-unit cosine similarities within one item. It uses the same patches,
audio windows, frames, sentences, and edges as the repetition experiment. Zero
vectors contribute zero similarity. The follow-up measures the gain from adding
this statistic to the original model **including** mean local repetition.

The original feature files store only the mean-based repetition statistic, so the
new feature must be extracted from the source media. Use a separate output directory.
To rerun the evaluation from the follow-up feature files, run the last two commands.

```powershell
foreach ($medium in 'images', 'music', 'video', 'writing') {
    .\research\.venv\Scripts\python research/collect.py $medium --output research/local-variation
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $medium" }
}
.\research\.venv\Scripts\python -m unittest discover -s research
.\research\.venv\Scripts\python research/benchmark.py research/local-variation --neighbor-iqr
```

The evaluator holds out each generator and keeps source groups in disjoint folds.
For images and writing, the `size-free` rows omit original pixel count and word
count respectively. Music and video use fixed-length excerpts. The bootstrap
intervals resample held-out predictions by source group. They describe uncertainty
within this sample and do not capture variation across datasets or training runs.

Run from the repository root with Python 3.12. On Windows, create a separate environment for the research dependencies.

```powershell
py -3.12 -m venv research/.venv
.\research\.venv\Scripts\python -m pip install -r research/requirements.txt
.\research\.venv\Scripts\python -m unittest discover -s research
.\research\.venv\Scripts\python research/benchmark.py
```

The evaluator reads the supplied feature rows and regenerates `research/results/metrics.csv`. Each JSONL row contains the dataset item identifier, generator, group identifier, and five features in the order documented in the manuscript. Rows represent the exact sample used for the reported experiment.

### Image comparison at a common input size

The bundled human and generated images have no overlap in original pixel area, so
exact matching on original area would leave zero pairs. The extractor resizes every
image to 64 × 64 before computing the image statistics. The `size-free` image rows
evaluate those statistics without the original pixel-area feature, using the same 60
source groups and held-out generator folds.

| Held-out generator | Baseline ROC-AUC | With repetition | Change (95% group bootstrap interval) |
| --- | ---: | ---: | ---: |
| FLUX.1-schnell | 0.493 | 0.518 | +0.025 (+0.001 to +0.049) |
| SD3-medium | 0.507 | 0.532 | +0.025 (−0.026 to +0.092) |

The common input size removes the original area as a direct model input. Resampling
or differences in source data can still affect the extracted features.

To repeat extraction from the public sources, add an output directory distinct from the supplied results.

```powershell
foreach ($medium in 'images', 'music', 'video', 'writing') {
    .\research\.venv\Scripts\python research/collect.py $medium --output research/reproduction
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $medium" }
}
.\research\.venv\Scripts\python research/benchmark.py research/reproduction
```

ComGenVid uses revision `17f9ab6c548d9a30f5b22c09e17daee74536b653`. The Hugging Face dataset viewer for SynthBuster Plus and RAID serves its active indexed revisions, observed as `dbfb72f1ee96e953ee5cff80c58832fe89e1d2b5` and `865cac74188466cb0c3b7574a10204007b57a459`. Echoes was observed at revision `14b0c76c6a691c42fadfab9fb6a4eb1ee8c628a2`. The two Free Music Archive ZIP files are fetched using HTTP byte ranges. Source availability and server indexing can affect repeated extraction. The bundled feature rows allow evaluation without accessing the source media.

The bundle distributes identifiers and aggregate numerical features. Retrieve source content from its original provider under the source's terms. This folder runs independently of the existing ClaimGuard image API and dashboard.

To render the PDF and figure from the manuscript and metrics:

```powershell
.\research\.venv\Scripts\python -m pip install Markdown==3.11.4 matplotlib==3.11.2 PyMuPDF==2.2
.\research\.venv\Scripts\python research/render_report.py
```
