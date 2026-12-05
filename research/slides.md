# Does local repetition generalize?

**Images · Music · Video · Writing**

Matheus · CS 500 thesis defense

**Research question**  
Does neighboring-unit similarity help identify AI-generated work when the generator has never appeared in training?

<!-- PAGE -->

# Measure the arrangement

**A – A – B – B**

1. Measure the average similarity between neighbors.
2. Compute the expected similarity after shuffling the same units.
3. Subtract the shuffled expectation.

The units are image patches, one-second music windows, video frames, and sentences.

<!-- PAGE -->

# Test on an unseen generator

**720 items across four media**

- 60 human items and 60 items from each of two generators per medium.
- Hold out a generator and keep source groups together across splits.
- Compare unordered features alone against the same features plus local repetition.
- Measure the difference in held-out AUROC.

<!-- PAGE -->

# Repetition gave mixed results

![Held-out AUROC changes and bootstrap intervals](results/delta.png)

Intervals cross zero for both music and both video comparisons. The writing gains were relative to baselines below chance.

<!-- PAGE -->

# Size changed the interpretation

| Size-free baseline | Held out | Before | After |
|---|---|---:|---:|
| Images | FLUX.1-schnell | 1.000 | 0.493 |
| Images | SD3-medium | 1.000 | 0.507 |
| Writing | GPT-4 | 0.407 | 0.945 |
| Writing | Llama Chat | 0.328 | 0.809 |

Original pixel counts separated the sampled image classes. The writing generators were on opposite sides of the human mean word count.

<!-- PAGE -->

# What the study establishes

The same statistical test can be applied across media. **This version of local repetition showed no consistent detection benefit across the four formats.**

One benchmark per format and two generators per benchmark limit the scope of the finding.

The reproducibility bundle includes item IDs, feature rows, evaluation code, and the full results.
