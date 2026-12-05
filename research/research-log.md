# Research log

**2026-12-04** · OpenAI Codex session for the local variation follow-up

- Reviewed the CS 500 guide and tested whether the spread of neighboring similarities improves the earlier repetition model across the four media.
- Added the interquartile-range feature and a test with known adjacent similarities. Re-extracted the public media and checked all 720 item IDs, source groups, labels, and original features against the pilot files.
- Used the original grouped generator holdouts and compared otherwise identical models. The follow-up reuses the exploratory pilot sample. A separate dataset would provide an independent replication.

**2026-12-01** · OpenAI Codex session for the CS 500 cross-media pilot

- Reviewed the assignment and the existing ClaimGuard image architecture. Defined the expansion as a research study with a common statistic and modality-specific feature extraction.
- Searched primary literature for multi-format detection, self-similarity, generator holdout, and corpus confounds. Identified FakeWorld as prior four-format work and recorded benchmark and method citations in the manuscript.
- Checked GenVidBench archive and viewer availability. Used ComGenVid because individually retrievable files made a decoded, source-labeled video subset practical.
- Checked GenImage and SynthBuster Plus availability. Used the reference-matched SynthBuster Plus blocks after discovering a viewer scan cap on the first original-image block.
- Read the Echoes archive manifest over byte ranges. Matched it to FMA metadata because the Echoes ZIP contains generated tracks, and verified that the FMA archive can serve individual entries by byte ranges.
- Verified the exact permutation expectation on a toy input. Decoded or parsed 720 samples, checked item and group counts, and compared models with and without repetition. Examined feature summaries after the primary image baseline reached 1.000. Added the size-free sensitivity check for images and writing based on that inspection, so it is exploratory.
- Drafted the manuscript and defense outline from the measured results. The supplied features and metrics support independent checks of the numerical claims.
