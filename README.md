# Machine Sound Anomaly Detection

Detecting faulty industrial pumps from audio using novelty detection: train a model on normal sounds only, then flag anything that sounds different.

## Dataset
[MIMII DUE](https://zenodo.org/record/4740355) pump recordings (Tanabe et al., 2021), with `train`, `source_test` and `target_test` splits. Test clips are labeled normal or anomalous in the file name. All results below use `source_test`, with one model per machine section, trained on that section's normal clips only.

## Progress
- [x] Explore normal vs anomalous sounds with mel spectrograms
- [x] Baseline models (Isolation Forest, One-Class SVM)
- [x] Autoencoder on short spectrogram windows
- [x] Repeat the autoencoder with several random seeds and report the average
- [ ] Test on `target_test` (different conditions)
- [ ] Try a convolutional autoencoder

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
- Some differences are obvious by eye, others are subtle, which is why a learned model of "normal" is a better fit than hand-picked rules.
- These are single clips per section, so they are illustrations, not evidence of general patterns.

## Baseline results (source_test, AUC)
Clip-level features: mean and standard deviation of 64 mel bands per clip. One model per section, trained on normal clips only.

| Section | Isolation Forest | One-Class SVM |
|---|---|---|
| 00 | 0.649 | 0.662 |
| 01 | 0.586 | 0.645 |
| 02 | 0.520 | 0.537 |

AUC of 0.5 is random guessing. The baselines are only modestly better than chance, and section 02 is close to random. Averaging over a whole clip discards timing information, which the spectrograms suggest matters (for example, the anomalous clip in section 02 changes partway through).

## Autoencoder results (source_test, AUC)
Small fully connected autoencoder on windows of 5 spectrogram frames, trained on normal clips only (one model per section). Clip score = mean reconstruction error. Mean and standard deviation over 5 random seeds.

| Section | Best baseline | Autoencoder |
|---|---|---|
| 00 | 0.662 | 0.656 ± 0.002 |
| 01 | 0.645 | 0.810 ± 0.010 |
| 02 | 0.537 | 0.598 ± 0.005 |

Using short time windows clearly helped in section 01, helped a little in section 02, and made no difference in section 00. The seed-to-seed spread is small, but each section has only about 200 test clips, so real uncertainty is larger than the standard deviations suggest.


## Limitations
- Seed variation measured (5 runs), but no confidence intervals from the small test set
- Only `source_test` has been evaluated. `target_test` (different operating conditions) is still to do.
- Section 02 remains close to chance with every method so far.

## Next steps
1. Evaluate on `target_test` to see how the models hold up when conditions change.
2. Try a convolutional autoencoder and compare.

## Notebooks
- `01_explore_spectrograms.ipynb`: spectrogram exploration
- `02_baseline_models.ipynb`: Isolation Forest and One-Class SVM baselines
- `03_autoencoder.ipynb`: autoencoder on spectrogram windows

## Setup
Developed in Google Colab with `librosa`, `numpy`, `matplotlib`, `scikit-learn` and `torch`.
