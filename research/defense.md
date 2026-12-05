# CS 500 thesis defense

## Five-minute presentation

| Time | What to show and say |
|---|---|
| 0:00–0:40 | Ask whether the same idea about local repetition survives a change of generator across images, music, videos, and writing. Define the limits of the claim. |
| 0:40–1:25 | Draw four blocks in an A–A–B–B sequence. Explain that the score compares actual neighbors with what we expect after mixing the same four blocks. Use the four media units as examples. |
| 1:25–2:10 | Show the sample design. There are 180 items per format, including 60 human examples and 60 per generator. Shared references stay in one split. Withhold an entire generator and compare the same baseline with and without the score. |
| 2:10–3:35 | Show the results figure and the size-free table. Music and video changes were small and uncertain. The image baseline dropped from 1.000 to around 0.50 without original pixel count. Removing word count improved both writing comparisons, and repetition then had mixed value. |
| 3:35–4:30 | Explain the length reversal in writing. The two generators fell on opposite sides of the human mean, so a length cue learned from one could mislead the model about the other. |
| 4:30–5:00 | State the contribution and show the reproduction bundle. This is a measured limit on the transfer of one statistic under a shared protocol across four benchmarks. |

## Likely questions

**Why use a shuffled reference?** The reference preserves the collection of units, including their overall similarity. The score isolates the difference associated with where those units occur.

**Why did the image model score perfectly?** Original pixel count alone separates the sampled classes. That result became a diagnostic. With it removed, the normalized-patch models were near chance.

**Is a below-chance AUROC meaningful?** It shows weak or reversed rankings under the direction learned on the training generator. Flipping scores using test labels would invalidate the transfer evaluation.

**What would establish a general principle?** Replicate the same effect direction on additional generator families and independently collected human corpora with controlled acquisition and preprocessing. This pilot estimates the effect for the tested datasets and representations.

**What are the main weaknesses?** Two generators per medium, a single source benchmark per medium, possible video collection confounds, simple unit representations, and a fixed-prediction bootstrap that does not capture training variability.

**What did AI do?** Codex assisted with the search, design, code, execution, and draft. The feature rows and rerunnable evaluation are the evidence.
