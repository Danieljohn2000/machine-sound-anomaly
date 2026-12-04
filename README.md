# Machine Sound Anomaly Detection

Detecting faulty industrial pumps from audio using novelty detection: train a model on normal sounds only, then flag anything that sounds different.

## Dataset
[MIMII DUE](https://zenodo.org/record/4740355) pump recordings (Tanabe et al., 2021), with `train`, `source_test` and `target_test` splits. Test clips are labeled normal or anomalous in the file name.

## Progress
- [x] Explore normal vs anomalous sounds with mel spectrograms
- [ ] Baseline models (Isolation Forest, One-Class SVM)
- [ ] Autoencoder
- [ ] Evaluate with AUC on `source_test`, then test on `target_test` (different conditions)

## Exploration notes
Mel spectrograms of one normal and one anomalous clip from each of three sections (about 10 seconds each).

![Section 00](normal_vs_anomaly.PNG)
![Section 01](section01_comparison.png)
![Section 02](section02_comparison.png)

**Observations**
- **Section 00:** the dominant frequency band sits slightly higher in the anomalous clip, with less low-frequency energy and sharper stripes.
- **Section 01:** the normal clip has smooth broadband energy with one band near 2.5 kHz. The anomalous clip has a distinct band near 1.2 kHz, a darker region between about 500 and 1000 Hz, and short bursts near 7 kHz.
- **Section 02:** the normal clip has a pulsing band near 1.2 kHz. The anomalous clip shows strong horizontal banding between about 2 and 5 kHz, and the energy between roughly 700 and 1000 Hz stops partway through the clip.

**Takeaways**
- The anomalous signature differs from section to section, so there is no single feature to look for.
- Short high-frequency blips also appear in a normal clip (section 02), so they are not a reliable indicator on their own.
- Some differences are obvious by eye, others are subtle. This is why a learned model of "normal" is a better fit than hand-picked rules.
- These are single clips per section, so they are illustrations, not evidence of general patterns.

## Next steps
1. Convert each clip to a feature vector (for example, averaged log-mel values).
2. Train Isolation Forest and One-Class SVM on the `train` split only, then score the test clips.
3. Train a small autoencoder and use reconstruction error as the anomaly score.
4. Compare methods with AUC, and check how they hold up on `target_test`.

## Setup
Developed in Google Colab with `librosa`, `numpy`, `matplotlib` and `scikit-learn`.
