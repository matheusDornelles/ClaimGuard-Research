# Do the detectors rely on size?

This exploratory audit reuses the saved SynthBuster Plus image and RAID writing features. A second independently collected dataset with comparable features is unavailable in the workspace, so this experiment tests transfer between generators within each dataset.

Each medium supplies 180 items in 60 matched source groups. The audit uses the same three unordered features as the manuscript plus the explicit size feature in the baseline. It compares that baseline with size alone and with the same baseline after removing size. Size means original pixel count for images and word count for writing.

For each generator, source groups are assigned to disjoint training, calibration, and test partitions. The held-out generator contributes only to the test partition. Each fit has 60 training items and 30 calibration items, and each test has 15 human and 15 generated items. Both generator comparisons within a medium reuse the same 15 human test items. The audit uses the existing media detector's logistic regression, sigmoid calibration, feature-range check, and calibration-selected abstention band. This fixed split differs from the manuscript's four-fold ranking evaluation.

From the repository root with the research dependencies installed in the project environment:

```powershell
.\.venv\Scripts\python research/size_audit.py
.\.venv\Scripts\python -m unittest discover -s research
```

| Medium | Held-out generator | Model | AUROC | Human items flagged | Inconclusive | Generated items flagged |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| images | FLUX.1-schnell | Baseline | 1.000 | 0/15 | 2/30 | 15/15 |
| images | FLUX.1-schnell | Size only | 1.000 | 0/15 | 0/30 | 15/15 |
| images | FLUX.1-schnell | Without size | 0.591 | 1/15 | 10/30 | 4/15 |
| images | SD3-medium | Baseline | 1.000 | 0/15 | 3/30 | 13/15 |
| images | SD3-medium | Size only | 1.000 | 0/15 | 0/30 | 15/15 |
| images | SD3-medium | Without size | 0.627 | 2/15 | 15/30 | 2/15 |
| writing | gpt4 | Baseline | 0.164 | 0/15 | 15/30 | 0/15 |
| writing | gpt4 | Size only | 0.000 | 0/15 | 16/30 | 0/15 |
| writing | gpt4 | Without size | 0.898 | 4/15 | 4/30 | 13/15 |
| writing | llama-chat | Baseline | 0.387 | 0/15 | 5/30 | 1/15 |
| writing | llama-chat | Size only | 0.169 | 0/15 | 4/30 | 1/15 |
| writing | llama-chat | Without size | 0.680 | 2/15 | 1/30 | 6/15 |

Pixel count alone reproduced perfect ranking on this image sample. With that single column removed, ranking fell and the models issued fewer AI flags. In writing, the size-only model ranked both holdouts below chance. Removing word count improved ranking and AI recall in both holdouts and increased false positives on human abstracts. The small test sets and reused benchmarks make these results exploratory.

## What to test next

- **Images.** ClaimGuard uses SynthBuster Plus and matched JPEG encoding in its detector follow-up. GenImage was considered during collection. Ojha et al. found that pretrained visual features with a simple classifier helped transfer to unseen generator families. Dual Data Alignment identified format and spatial-size biases. Compare one frozen-feature baseline with the existing size-free baseline on a second dataset with matched resizing and encoding. [Ojha et al.](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html) · [GenImage](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f4d4a021f9051a6c18183b059117e8b5-Abstract-Datasets_and_Benchmarks.html) · [Dual Data Alignment](https://proceedings.neurips.cc/paper_files/paper/2025/hash/991c9f1799cfeebb4217baaacc462d86-Abstract-Conference.html)
- **Music.** ClaimGuard already uses Echoes and FMA references with artist grouping. It normalizes excerpts, but source codecs and mastering can still differ. Echoes tests cross-dataset transfer and the newer MUSEBENCH preprint includes matched human and generated tracks with compression variants. Score the same tracks before and after matched compression and measure changes in human false positives. [Echoes](https://arxiv.org/abs/2603.23667) · [MUSEBENCH](https://arxiv.org/abs/2610.20310)
- **Video.** ClaimGuard already uses ComGenVid and checks low-resolution frame patterns. It previously considered GenVidBench. Differences in scene content and source corpus can affect the result. STALL reports gains from combining spatial and temporal evidence, and the newer Over-coherence paper reports gains using consecutive-frame embeddings. Compare those embeddings with the current pixel features on a content-matched subset from a second benchmark. [STALL and ComGenVid](https://arxiv.org/abs/2603.15026) · [GenVidBench](https://arxiv.org/abs/2501.11340) · [Over-coherence](https://openaccess.thecvf.com/content/WACV2026/papers/Brokman_Training-free_Detection_of_Text-to-video_Generations_via_Over-coherence_WACV_2026_paper.pdf)
- **Writing.** ClaimGuard already uses RAID abstracts with linked versions kept together. The original RAID study found sensitivity to unseen generators and decoding choices. The later RAID shared task reports substantial differences across domains even when those domains were represented in training. Hold out a non-abstract domain and a generator, and compare at the same word budget and with a calibration-selected threshold. [RAID](https://aclanthology.org/2024.acl-long.674/) · [RAID cross-domain shared task](https://aclanthology.org/2025.genaidetect-1.45/)
- **Provenance.** The browser reads C2PA credentials and the local inspector reports signature, file binding, and trust separately. The explainer notes that provenance can be incomplete and credentials can be removed. Test that the viewer communicates absent credentials, invalid file binding, and untrusted signers distinctly, using local fixtures. [C2PA Explainer](https://spec.c2pa.org/specifications/specifications/2.4/explainer/Explainer.html) · [C2PA 2.5 trust model](https://spec.c2pa.org/specifications/specifications/2.5/specs/C2PA_Specification.html)

## Presentation takeaway

“I tested whether ClaimGuard learned something about AI or picked up a shortcut in the dataset. Pixel count alone separated the held-out photos and generated images perfectly. For writing, removing word count helped the model rank AI-generated abstracts, but it also caused it to flag more human abstracts. That’s why I report both ranking and false positives.”

