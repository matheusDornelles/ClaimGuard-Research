# Three-class image detector

The [reference-based recolor experiment](recolor-detector.md) covers cases where
both the original photo and the candidate recolor are available.

This image-only pilot predicts `human_created`, `ai_generated`, and `ai_edited`.
The third class uses documented AI edits of existing photos. The earlier binary
models and reports remain available through their existing commands.

## Reproduce or inspect

Run from the repository root with the existing research dependencies.

```powershell
.\.venv\Scripts\python research/image_edit_detector.py collect
.\.venv\Scripts\python research/image_edit_detector.py train
.\.venv\Scripts\python research/media_detector.py inspect 'C:\path\to\photo.png' --variant three-class
```

The first command retrieves public benchmarks. It saves a feature manifest with
source groups, labels, producing tools, dataset revisions, hashes, and split roles.
If `artifacts/image-edit-detector/manifest.jsonl` exists, training can run from the
manifest offline. The inspector reads the input locally and reports Content
Credentials separately. It returns three model scores. Use `--in-scope` only for
inputs comparable to the benchmarks. The model also abstains on low scores and
features outside the fitting range.

## Datasets and model

- FragFake supplies paired original COCO photos and localized AI edits. The
  train and calibration groups use MagicBrush. Test groups use Gemini-IG and
  disjoint source photos. The collector selects one documented edit per photo.
  [FragFake dataset](https://huggingface.co/datasets/Vincent-HKUSTGZ/FragFake)
- Synthbuster Plus supplies paired RAISE photos and fully generated examples.
  The train and calibration groups use FLUX.1-schnell. Test groups use SD3-medium
  and disjoint photos. [Synthbuster Plus dataset](https://huggingface.co/datasets/marco-willi/synthbuster-plus)

All classes use the same 256-pixel grayscale JPEG preprocessing. The model uses
global image statistics, Fourier peaks, and variation in local residual energy.
The base model is balanced logistic regression, with separate sigmoid calibration.
Acceptance thresholds use only calibration scores and require at least three
accepted examples and 80% precision for that predicted class. This rule estimates
precision on the calibration data and does not guarantee it on new sources.

Benchmark sources differ by class and the model may pick up those differences.
The edit benchmark focuses on localized object edits and does not validate color
replacements or arbitrary editing workflows. The blue-elf photo is a qualitative
check outside training, calibration, and benchmark scoring.

## Held-out results

The manifest contains 278 images. Of these, 142 are in training, 66 in
calibration, and 70 in the test split. Forced-choice accuracy was 48.6%;
macro one-vs-rest AUROC was 0.661. The model recognized none of the 19 held-out
Gemini-IG edits as AI-edited. It abstained on 55 of the 70 test files, and only
7 of the 15 accepted decisions were correct. Calibration reduced multiclass
Brier score from 0.642 to 0.588 on this test but did not solve transfer to the
held-out editor. Treat this model as an exploratory baseline.
