# Reference-based AI recolor experiment

Use this pilot when you have an original photo and a candidate recolor. Both
images are resized and JPEG-encoded identically in memory. The detector compares
changes in color, luminance, and fine structure. It returns an exploratory score
and abstains from labeling arbitrary inputs.

## Run locally

```powershell
.\.venv\Scripts\python research/recolor_detector.py collect
.\.venv\Scripts\python research/recolor_detector.py train
.\.venv\Scripts\python research/recolor_detector.py inspect 'C:\path\to\original.jpg' 'C:\path\to\edited.png'
```

Collection uses PyArrow, which is installed by the project's Streamlit dependency.
The collector reads selected byte ranges from the indexed revision of the public
MagicBrush Parquet files. It saves feature rows, source IDs, hashes, instructions,
and split roles. Training and inspection can run offline after collection.

## Benchmark design

The collector selects first-turn edits of camera photos using color-change
instructions and excludes common insertion, deletion, and replacement language.
It uses each source photo in only its prescribed train, development, or test split.
For every AI-edited target, two controls apply conventional masked HSV adjustments
to the same original. The hue and saturation target come from the benchmark edit,
and one control also changes brightness. These are scripted controls for ordinary
color operations. They do not represent the diversity of human-made edits.

The development split calibrates a logistic regression with sigmoid scaling.
The test holds out source photographs. All positive labels come from MagicBrush,
so this experiment cannot establish transfer to Venice AI or other editing tools.
Differences in geometry, resampling, texture, and compression history can remain.
The original red-elf photo and the blue-elf candidate are outside the dataset.
The earlier single-image, three-class model remains available independently.

## Pilot result

After reviewing the selected instructions, three source groups were excluded
because the requested operation replaced an object or material. The final split
used 14 training, 8 calibration, and 7 test source photos. Against the two
scripted controls per test photo, the AUROC was 1.00, and the 0.5 cutoff flagged
5 of 7 AI recolors and 0 of 14 controls. The high ranking score is based on a
small and narrow test set. The separately inspected blue-elf pair scored 0.9762
and received an Inconclusive decision under the pilot's scope rule.

[MagicBrush dataset](https://huggingface.co/datasets/osunlp/MagicBrush)
