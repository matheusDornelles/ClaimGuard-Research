# Cross-media detection pilot

The [three-class image follow-up](image-edit-detector.md) adds a separate AI-edited
class to the local inspection command.

This experiment asks whether artifact features add predictive information beyond
simple statistics when the test generator was absent from training and calibration.
The 720 benchmark items reuse the earlier pilot sample. This is an exploratory
follow-up on familiar datasets. The saved models cover only human-created and
fully generated media in the benchmark label scheme.

## Reproduce locally

From the repository root, use Python 3.12. Run the install once in the project
environment. Collection retrieves public benchmark files. Training from the saved
feature manifests and inspection of local files work offline.

```powershell
.\.venv\Scripts\python -m pip install -r research/requirements.txt c2pa-python==0.39.1
.\.venv\Scripts\python research/media_detector.py collect all
.\.venv\Scripts\python research/media_detector.py train all
.\.venv\Scripts\python -m unittest discover -s research
.\.venv\Scripts\python research/media_detector.py inspect 'C:\path\to\file.png' --variant augmented
```

Collection is unnecessary when `artifacts/media-detectors/data` already contains
the four feature manifests. Each command accepts a single medium in place of `all`.
Use `--output <directory>` before the subcommand to reproduce into a separate
directory. The output contains the four split manifests, four metrics reports, and
16 artifacts covering both variants and holdouts. The manifests identify the
dataset, observed revision or archive, source group, item, generator, label,
preprocessing, raw-content SHA-256 and split role for each holdout. They contain
features and identifiers. [Data sources and retrieval notes](README.md)

Inspect still images, common music and video formats, and UTF-8 `.txt` or `.md`
files. The CLI gives a model score and defaults to `Inconclusive`. Pass `--in-scope`
only when the input is comparable to the model's reported calibration scope. It
still abstains for scores within the rejection band, inputs outside the feature
range, or inputs that cannot be decoded. Use the 20-second music or four-second
video excerpt from the start of the file. Text uses the first 45 words. The score
reflects a small, balanced benchmark and can shift with different base rates or
content. The CLI defaults to the baseline and the alphabetically first generator
holdout. `--variant augmented` requests the proposed features explicitly.

The inspector reads files locally. Embedded C2PA validation disables network
access and reports the signature, file hash, and local certificate trust separately
from statistical inference. Trust results depend on the local trust settings.

## Controls and limitations

- **Images** use Synthbuster Plus reference groups, common grayscale dimensions,
  and matched JPEG encoding. The added features measure excess peaks in the
  spectrum of a Gaussian denoising residual, excluding JPEG grid harmonics.
- **Music** uses Echoes text-to-audio tracks and matching Free Music Archive
  references. Artist groups stay together. Matching references helps control style.
  The detector uses common sample rate, mono PCM, amplitude normalization and
  excerpt length. Source codecs, bitrates and mastering can still differ. The added
  features measure narrow peaks and their persistence across spectrogram windows.
- **Video** uses ComGenVid models and MSVD human videos with common frame rate,
  size, grayscale format, and excerpt length. Original codec and corpus differences
  can remain; the human and generated clips are not content-matched. The added
  features measure frame residual energy and how the residual changes over time.
- **Text** uses RAID English abstracts with matched source IDs and a fixed word
  budget under the same greedy decoding and no-attack filters. Added features
  measure sentence-length variation and bigram repetition.

All known linked variants stay together under the dataset's source identifiers.
The split excludes exact duplicate content hashes. Independently sourced near
duplicates that lack a shared source ID may remain. Train, calibration, and test
assignments are deterministic and stratified by generator composition at the group
level. Models use standardized logistic regression and a separate sigmoid
calibrator. The rejection band has a minimum half-width of 0.05 and is widened
until each class has at most 20% wrong decisions on calibration. That constraint
does not guarantee a test-set error rate. The reports include results without
abstention at 0.5, before-calibration Brier scores, and one-feature ablations.

## Results

Rates below use the augmented models and their calibration-set rejection bands.
False positives and recall use the full true class as the denominator, including
abstentions. Each test includes 15 human and 15 generated items, except music
which includes 19 of each.

| Medium | Held-out generator | Baseline → augmented AUROC | Augmented Brier | False positive | Recall | Inconclusive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Images | FLUX.1-schnell | 0.453 → 0.476 | 0.251 | 0% | 0% | 100% |
| Images | SD3-medium | 0.436 → 0.511 | 0.254 | 27% | 27% | 67% |
| Music | Suno | 0.864 → 0.795 | 0.186 | 37% | 89% | 16% |
| Music | Udio | 0.817 → 0.814 | 0.193 | 42% | 84% | 18% |
| Video | Sora | 0.516 → 0.573 | 0.240 | 40% | 20% | 43% |
| Video | VEO3 | 0.618 → 0.653 | 0.243 | 0% | 20% | 87% |
| Text | GPT-4 | 0.449 → 0.396 | 0.306 | 20% | 13% | 37% |
| Text | Llama Chat | 0.524 → 0.458 | 0.256 | 13% | 0% | 87% |

The added features improved ranking in the image and video holdouts, with weak
absolute performance. The music baseline ranked examples better than the version
with spectral peaks on both holdouts. The text features reduced AUROC on both
holdouts. Different recording corpora can contribute to apparent music and video
discrimination. These sample sizes and error rates limit the results to a pilot.
