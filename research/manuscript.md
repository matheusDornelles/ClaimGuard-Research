# Does Local Repetition Generalize Across AI-Generated Media?

*A held-out-generator pilot in images, music, video, and writing*

Matheus · CS 500 Mini-PhD research manuscript · December 2026

## Abstract

We evaluated whether local repetition provides a common signal for distinguishing human-created from fully AI-generated work across four media. The statistic subtracts the expected cosine similarity under within-item permutation from the observed similarity of adjacent image patches, audio windows, video frames, or sentences. We evaluated 720 items in eight source-grouped, held-out-generator comparisons. With size included, the image baseline reached an AUROC of 1.000, and adding repetition did not change it. Removing pixel count reduced the image baseline to approximately chance, and adding repetition yielded AUROCs of 0.518 and 0.532. Music and video showed small changes with intervals crossing zero. In writing, adding repetition improved both primary comparisons, but the augmented AUROCs remained below 0.5. Removing word count raised the writing baseline to 0.945 for GPT-4 and 0.809 for Llama Chat, with mixed incremental results for repetition. This pilot found no consistent benefit from the tested statistic across the four formats. Size explained much of the apparent image discrimination and obscured transfer in writing.

## 1. Introduction

Generative models can create photos, songs, videos, and passages of prose. A recurring question is whether there are measurable properties of these outputs that survive changes in the generator and that can be described in common terms across formats. Neighboring parts of an artifact provide a testable setting. Two adjacent image patches may share texture, nearby music windows may have similar spectra, successive frames may show the same scene, and neighboring sentences may reuse words. Human work also has these properties. Their value as detection evidence depends on how consistently they differ by origin.

This study asks whether local similarity beyond that expected under random rearrangement adds origin information to simple unordered features when the test generator is absent from training. It applies one statistical definition to four media while allowing the unit representation to reflect each format. It tests fully generated work against human reference samples and treats generalization as an empirical question for each generator.

The contribution is a controlled four-format comparison of one order-dependent statistic, alongside an audit of the value contributed by basic unordered controls. The full numerical evidence consists of dataset identifiers, features, and a rerunnable evaluation. The experiment is an exploratory pilot with two generator groups per medium.

<!-- PAGE -->

## 2. Related work

FakeWorld 1.0 benchmarks synthetic text, audio, images, and video alongside semantically inconsistent and factually incorrect content [1]. It establishes that evaluating four formats together is already an active research direction. The comparison here focuses specifically on whether the arrangement of units within an artifact improves held-out-generator discrimination.

In images, prior work has used autocorrelation and spectral structure to compare photographic and synthetic images [2]. Xiao et al. test self-similarity in the frequency domain for detection [3]. The image analysis here uses a spatial arrangement of centered pixel patches and explicit reference grouping. It tests whether the order-sensitive term adds value beyond the same unordered patch descriptors available to the baseline.

ComGenVid was introduced with a detector based on spatial and temporal likelihoods [4]. Prior work has also examined how factors tied to the origin of the real corpus can predict video labels [5]. Consequently, the present analysis decodes a fixed interval at a common frame rate and spatial size. It still inherits differences in topic, capture, and encoding between the collections.

Echoes pairs generated tracks with human tracks from the Free Music Archive [6, 7]. Its provider diversity supports reference-matched tests of generalization beyond one model. RAID studies whether writing detectors remain accurate under unseen model or decoding conditions and reports sensitivity to repetition penalties [8]. The present text experiment limits evaluation to one domain and one decoding setting to make the order test easier to interpret.

The literature search covered the four modalities, multimodal detection, autocorrelation, self-similarity, repetition, and generator holdout. It identified several close single-modality methods and a four-modality benchmark. It did not identify the specific comparison of an adjacency statistic versus its within-item permutation expectation in all four formats under one generator-holdout protocol. This assessment is conditional on the scope of the search.

<!-- PAGE -->

## 3. Dataset and sample construction

The sample comprises human reference items and examples from two available generators per medium. Selection used SHA-256 ordering with seed 20261201 after the eligibility checks below. The code records each used item and group. The study used existing benchmark data and public research archives.

**Images.** SynthBuster Plus provided the RAISE photographic reference and variants from FLUX.1-schnell and Stable Diffusion 3 Medium [9]. The script searched the first 80 rows of each source block in the indexed test split and selected complete triplets by the shared image identifier. This identifier defined the evaluation group. The accompanying analysis of original pixel counts is reported separately from the normalized-patch sensitivity check.

**Music.** Echoes provided Suno and Udio text-conditioned tracks with at least 20 seconds of audio [6]. Human reference tracks were recovered from the FMA large archive by exact case-insensitive title and artist matching [7]. Only references with both generated variants and an unambiguous available human match were eligible. Grouping by the FMA artist identifier kept different tracks by the same artist on the same side of each split.

**Video.** ComGenVid provided human MSVD, Sora, and Veo 3 clips [4]. Eligible clips had metadata duration of at least four seconds. One MSVD clip per source video was retained. Generated clips were grouped by file identifier because the available metadata did not define reliable shared prompt or author groups for both providers. Sampling was independent by source, so the two synthetic pools and MSVD may cover different content.

**Writing.** RAID provided human abstracts and greedy GPT-4 and Llama Chat variants without a repetition penalty or text perturbation [8]. The script examined up to 200 rows for each label and used complete source triplets with at least three parsed sentences per item. Documents with the same source ID stayed together.

<!-- PAGE -->

## 4. Method and validation

### Local repetition

Let each item have normalized unit vectors u₁, …, uₙ and let E contain the pairs of neighboring units. The repetition score is the mean cosine similarity on E minus the expected mean after randomly permuting unit locations. Each distinct ordered pair occurs with probability 1 / [n(n − 1)], so the expectation equals the sum of all distinct-pair dot products divided by n(n − 1). The code computes the equivalent expression [‖Σuᵢ‖² − Σ‖uᵢ‖²] / [n(n − 1)]. All-zero vectors contribute zero. A unit test verifies equality with exhaustive shuffling of a toy sequence.

Images were resized to 64 × 64 grayscale, split into 8 × 8 pixel patches, and centered within each patch. Horizontal and vertical grid neighbors defined E. Video used the first 16 grayscale 16 × 16 frames sampled at four frames per second, each centered by mean intensity. Music used the first 20 seconds decoded at 8 kHz mono. Each one-second window was represented by 25 mean spectral bands from eight Hann-windowed subframes, followed by log(1 + magnitude). Writing used sentences segmented by punctuation and a 2,048-bin hashed word-count vector per sentence. Music, video, and writing used immediate sequential neighbors.

### Predictive evaluation

The unordered baseline used log(1 + size), log(1 + mean unit norm), log(1 + standard deviation of unit norms), and the norm of the mean normalized unit vector. Size was the reported pixel count for images, word count for writing, and a constant for the fixed music and video excerpts. The augmented model added the repetition score. Both used the same standardized, class-weighted logistic regression. Scaling and fitting used training rows only.

For each held-out generator, source groups were assigned to four folds by sorted hash with seed 500, assigned in round-robin order. Each fit used the other generator and human samples in three folds, and predicted the held-out generator and human samples in the fourth. Results pool out-of-fold predictions. Intervals use 1,000 paired percentile bootstrap resamples of the test prediction groups. They reflect uncertainty in the evaluated prediction sample conditional on the fitted models. They do not estimate variation across new datasets or refitted training samples. The sensitivity analysis drops the size feature for images and writing.

<!-- PAGE -->

## 5. Results

The analysis includes 180 items per medium. Each held-out comparison evaluates 60 human items and 60 items from the target generator. Music has 43 artist groups, images and writing have 60 reference groups each, and video has 180 file or source-video groups across the three labels. The point estimate is the change in AUROC from adding the local repetition score to the same baseline.

| Medium | Held out | Baseline | + Repetition | Change | 95% interval |
|---|---|---:|---:|---:|---:|
| Images | FLUX.1-schnell | 1.000 | 1.000 | 0.000 | [0.000, 0.000] |
| Images | SD3-medium | 1.000 | 1.000 | 0.000 | [0.000, 0.000] |
| Music | Suno | 0.780 | 0.767 | −0.013 | [−0.040, 0.009] |
| Music | Udio | 0.670 | 0.663 | −0.007 | [−0.025, 0.011] |
| Video | Sora | 0.429 | 0.451 | +0.022 | [−0.007, 0.050] |
| Video | Veo 3 | 0.411 | 0.424 | +0.013 | [−0.003, 0.031] |
| Writing | GPT-4 | 0.407 | 0.484 | +0.077 | [0.035, 0.124] |
| Writing | Llama Chat | 0.328 | 0.356 | +0.028 | [0.015, 0.043] |

![Primary results. Dots show the paired AUROC change and lines show the 95% bootstrap intervals.](results/delta.png)

**Figure 1.** Primary changes in held-out AUROC with grouped bootstrap intervals. The two image intervals collapse at zero because both models perfectly ranked all test items.

### Size-free sensitivity analysis

| Medium | Held out | Baseline | + Repetition | Change | 95% interval |
|---|---|---:|---:|---:|---:|
| Images | FLUX.1-schnell | 0.493 | 0.518 | +0.025 | [0.001, 0.049] |
| Images | SD3-medium | 0.507 | 0.532 | +0.025 | [−0.026, 0.092] |
| Writing | GPT-4 | 0.945 | 0.928 | −0.018 | [−0.052, 0.020] |
| Writing | Llama Chat | 0.809 | 0.826 | +0.017 | [0.002, 0.035] |

<!-- PAGE -->

## 6. Discussion and conclusion

The most informative result was the dependence on size in two formats. In images, all sampled human pixel counts exceeded the generated pixel counts. The perfect primary AUROC is consistent with exploiting a dataset convention. Once pixel count was removed, both augmented image models were near chance. The lower interval bound for FLUX was just above zero, so its estimated gain merits a fresh sample before treating it as stable.

In writing, GPT-4 averaged 113.1 words, the human abstracts averaged 197.8, and Llama Chat averaged 286.3. A model trained on one generator can therefore associate length with origin in a direction that fails on the other. Removing the explicit size feature produced substantially better rankings for both targets. The nominal writing gains from adding repetition in the primary comparison were improvements over weak transfer. With size removed, only Llama Chat retained a positive point estimate and an interval above zero. Other unordered features can still encode length or style indirectly.

Adding repetition slightly reduced the music AUROCs, with both intervals including zero. Video point estimates increased modestly, but both intervals included zero and both augmented models ranked below chance. Differences in the two generator collections and the MSVD captures limit the attribution of these changes to generation itself.

The practical conclusion is that a common within-item statistic can be compared across media with one protocol, but its value depends on the representation, baseline, and held-out generator. In this pilot, a simple audit of size explained more about the apparent ability to transfer than the addition of local repetition. That is a bounded empirical result about these datasets, features, and folds.

The experiment has one benchmark and two generator groups per medium. Representation and scale are part of the tested hypothesis. The image result concerns small luminance patches, the music result concerns short-window spectra, the video result concerns centered frame intensity, and the writing result concerns lexical overlap. It does not directly test rhythm, scene physics, semantic coherence, or generation mechanisms. Cross-dataset transfer, additional generator families, and calibrated deployment thresholds are outside the evaluated evidence.

The intervals are descriptive and unadjusted across the comparisons. Fold models share training data. Resampling predictions by source group addresses within-group dependence in evaluation but does not capture the variability of refitting. A stronger confirmatory test would freeze this specification before acquisition, include independently constructed human pools, and repeat the comparison with more generators and matched capture or processing conditions.

### Reproducibility and AI disclosure

The accompanying bundle contains source-selection code, item and group IDs, derived features, test code, fold rules, and summary metrics. Raw media remains with the source providers. Python 3.12, FFmpeg, and the pinned research requirements reproduce the workflow. The evaluator can rerun entirely from the included features.

OpenAI Codex assisted with literature discovery, design, coding, execution, and drafting. The numerical claims come from the included data and evaluation code. This is a manuscript draft for author review.

<!-- PAGE -->

## References

1. Gao et al. (2026). FakeWorld 1.0: An Omni-modal Benchmark for Fake Media and Content. ICML. [Paper](https://proceedings.mlr.press/v306/gao26g.html)
2. Corvi et al. (2023). Intriguing Properties of Synthetic Images: From Generative Adversarial Networks to Diffusion Models. CVPR Workshops. [Paper](https://openaccess.thecvf.com/content/CVPR2023W/WMF/papers/Corvi_Intriguing_Properties_of_Synthetic_Images_From_Generative_Adversarial_Networks_to_CVPRW_2023_paper.pdf)
3. Xiao et al. (2025). Generalizable AI-Generated Image Detection Based on Fractal Self-Similarity in the Spectrum. [Preprint](https://arxiv.org/abs/2503.08484)
4. Ben Hayun et al. (2026). Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods. [Paper](https://arxiv.org/abs/2603.15026) · [ComGenVid](https://huggingface.co/datasets/OmerXYZ/comgenvid)
5. Where the Real Clips Came From: Corpus Identity in AI-Generated Video Detection (2026). [Preprint](https://arxiv.org/abs/2606.31004)
6. Echoes: A Semantically-Aligned Music Deepfake Detection Dataset (2026). [Paper](https://arxiv.org/abs/2603.23667) · [Dataset](https://huggingface.co/datasets/Octavian97/Echoes)
7. Defferrard et al. (2017). FMA: A Dataset For Music Analysis. ISMIR. [Paper](https://arxiv.org/abs/1612.01840) · [Dataset](https://github.com/mdeff/fma)
8. Dugan et al. (2024). RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. ACL. [Paper](https://aclanthology.org/2024.acl-long.674/) · [Dataset](https://huggingface.co/datasets/liamdugan/raid)
9. SynthBuster Plus. [Dataset](https://huggingface.co/datasets/marco-willi/synthbuster-plus) · [Original SynthBuster release](https://doi.org/10.5281/zenodo.10066460)
