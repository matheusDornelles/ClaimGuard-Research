# Does variation in local similarity improve cross-media AI detection?

**Result.** In the same 720-item pilot, adding the interquartile range of adjacent-unit cosine similarity produced no consistent improvement on held-out generators. Every paired 95% source-group bootstrap interval included zero. Across comparisons that omit pixel count and word count or use fixed-length excerpts, the change in AUROC ranged from −0.013 to +0.024.

## Method

The first experiment measured the mean adjacent similarity relative to shuffling. This follow-up asks whether the spread of adjacent similarities adds predictive information beyond that original model. For each item, we computed the difference between the 75th and 25th percentiles of cosine similarities across neighboring units. The units are image patches, music windows, video frames, and sentences, using the original feature representations. The comparison adds exactly one feature to the original model, which already includes mean local repetition. Both models use the same training and test rows under the original four-fold source-group split for each held-out generator. Each comparison scores 60 human-created and 60 generated items.

## Results

The table uses the size-free image and writing comparisons and the fixed-excerpt music and video comparisons. Positive changes favor adding the new feature. [Full results](neighbor-iqr-metrics.csv) also include the original size-enabled comparisons.

| Medium | Held-out generator | Baseline AUROC | With IQR | Change (95% interval) |
| --- | --- | ---: | ---: | ---: |
| Images | FLUX.1-schnell | 0.518 | 0.541 | +0.024 [−0.004, +0.056] |
| Images | SD3-medium | 0.532 | 0.523 | −0.009 [−0.079, +0.050] |
| Music | Suno | 0.767 | 0.767 | −0.0003 [−0.014, +0.013] |
| Music | Udio | 0.663 | 0.659 | −0.004 [−0.015, +0.003] |
| Video | Sora | 0.451 | 0.439 | −0.013 [−0.050, +0.027] |
| Video | VEO3 | 0.424 | 0.431 | +0.007 [−0.010, +0.023] |
| Writing | GPT-4 | 0.928 | 0.918 | −0.010 [−0.025, +0.003] |
| Writing | Llama Chat | 0.826 | 0.825 | −0.001 [−0.014, +0.012] |

## Interpretation

The experiment estimates the incremental value of this statistic for these representations and samples. The intervals allow modest effects, particularly for images. Reusing the pilot makes the comparison with the original model direct. It also makes this an exploratory follow-up on familiar data. An independent replication would need new datasets and generators. The different source corpora for human and generated video, as well as residual differences in formatting and content, remain plausible influences on the results. The statistic can also reflect overall feature dispersion because this follow-up uses raw adjacent IQR without a shuffled-IQR control.

Multi-format detection is already studied in work such as FakeWorld. The contribution here is the controlled comparison of a specific statistic against the same baseline across four formats and held-out generators. [FakeWorld 1.0](https://proceedings.mlr.press/v306/gao26g.html)

## Reproduction and AI disclosure

The four feature files contain all 720 item identifiers, groups, labels, and derived measurements needed to rerun the evaluation. Item IDs, groups, labels, and all five original features were checked against the pilot before scoring. See the [reproduction commands](../README.md#follow-up-experiment-on-local-variation) and [research log](../research-log.md). OpenAI Codex helped design the comparison, implement and test the feature, run the experiment, and draft this note.
