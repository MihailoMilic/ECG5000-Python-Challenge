# Hyperparameter choices: reasoning and findings

This note explains how the final hyperparameters in `config.py` were chosen,
what the earlier choices were based on, and what the sweeps showed. It is
written as raw material for the methods and results sections of the report.

All numbers come from cross-validation on the **training set only**. The test
set was not used for any choice described here.

- Sweep code: `hyperparameter_sweeps.py` (`python hyperparameter_sweeps.py latent`,
  `python hyperparameter_sweeps.py architecture`)
- Results: `results/validation/` (`*_summary.csv`, `*_per_seed.csv`, `*_runs.csv`,
  `latent_sweep.png`, `architecture_sweep.png`)


## 1. Final choices

| Model | Hyperparameters | Validation PR-AUC | Validation F2 | Parameters |
|---|---|---|---|---|
| PCA | 2 components | 0.978 | 0.983 | 420 |
| MLP autoencoder | hidden [64, 32], latent 16 | 0.980 ± 0.001 | 0.978 | 23,388 |
| 1D CNN autoencoder | channels [16, 32], kernel 3, latent 8 | 0.979 ± 0.003 | 0.976 | 22,281 |

Shared training settings for both autoencoders: Adam, learning rate 0.001,
batch size 32, no weight decay, MSE loss, early stopping with patience 15
(min. improvement 0.0001), at most 500 epochs. The threshold quantile is still
chosen by the cross-validation in `final_evaluation.py`. In the sweeps it was
always 0.90 or 0.95.

"±" is the standard deviation over 3 random seeds (weight initialization).
PCA is deterministic, so it has no seed spread.


## 2. How the sweeps were run

**Same evaluation as the main pipeline.** The sweeps call the project's own
`cross_validation.run_cross_validation`, so everything matches
`final_evaluation.py`:

- 5-fold CV over the 292 normal training beats, with all 208 abnormal training
  beats added to every validation fold;
- validation metrics weighted back to the training class ratio (58% normal);
- thresholds at the 0.80-0.99 quantiles of the validation normals' errors.

**Metrics.**

- **PR-AUC** (precision-recall area) is the main criterion for choosing
  hyperparameters. It does not depend on a threshold, so it measures how well
  the reconstruction error separates normal from abnormal beats.
- **F2** is reported at the best threshold quantile, because the project
  selects thresholds with F2 (missing an abnormal beat costs more than a false
  alarm).

**Seeds.** Each autoencoder configuration was trained with 3 seeds. Changing
only the seed moves PR-AUC by up to 0.013, which is as large as many of the
differences between configurations. A single run cannot tell them apart.

**One factor at a time.** First the latent dimension was swept with the rest of
the architecture fixed. Then the architecture was swept at the chosen latent
size. Interactions between the two are therefore not explored (see section 6).

**Selection rule.** Take the highest validation PR-AUC. If several options are
within noise of the best, take the simplest one. Differences in the top group
were about 0.002, while PR-AUC varies 0.03-0.04 between folds and up to 0.013
between seeds.


## 3. The earlier choices and why they were made

Before the sweeps, `config.py` held a small hand-picked grid. This section
records where those values came from.

### PCA: {4, 6, 10} components

These numbers came from asking how many components carry real structure in
the normal beats:

| Criterion | Components suggested |
|---|---|
| Null-maximum scree test (`ecg_pca_null_scree.py`, 999 permutations, α = 0.05) | 4 |
| Rank-wise parallel analysis (`pca_visualization.py`, 95th percentile) | 6 |
| 90% / 95% cumulative explained variance | 8 / 12 |

Cumulative explained variance on the normal training beats:

| Components | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 16 |
|---|---|---|---|---|---|---|---|---|
| Variance explained | 31.5% | 54.8% | 65.3% | 74.5% | 84.0% | 90.1% | 93.2% | 96.8% |

The earlier trial script (`pca_reconstruction_trial.py`) used 4 components,
and `pca_visualization.py` uses 6. That reasoning is sound **for describing
normal heartbeats**. All of these criteria answer "how many components do I
need to reconstruct a normal beat well?"

### MLP: three widths, latent 8-32, two training variants

The grid came from the first MLP trial (`mlp_autoencoder_trial.py`, set up with
AI help) and followed common autoencoder conventions:

- funnel-shaped encoders that roughly halve the width at each layer
  ([64], [64, 32], [128, 64]) and mirror them in the decoder;
- latent sizes of 8, 16 and 32, well below the 140 input samples;
- Adam with its default learning rate (0.001), batch size 32;
- two extra variants: batch size 64, and learning rate 0.0005 with weight
  decay 0.0001.

There was no data-specific argument for these values; they are standard
starting points.

### CNN: mirrored from the MLP grid

The CNN grid copied the MLP structure: channels [16], [16, 32], [32, 64],
latent 8-32, kernel 3 (plus one kernel-5 variant), and the same two training
variants. Kernel 3 is the usual default for 1D convolutions.

### Training length: 200 epochs

`MAX_EPOCHS = 200` was meant as a cap, with early stopping doing the real work.

### Weaknesses of the old grid

- **Factors changed together.** For example, [128, 64] with latent 8 against
  [64, 32] with latent 16. A difference in results cannot be attributed to
  depth, width or latent size.
- **Small latent sizes were never tried.** The smallest latent was 8, but the
  best PCA model turned out to use 2 components.
- **One seed only**, set once when the module is imported. Initialization
  noise was invisible.
- **The 200-epoch cap stopped training early.** Several CV fits stopped at
  epochs 197-199 while validation loss was still falling.
- **A bug in the final retraining (now fixed).** After CV, the final retraining
  on all normals had no validation data. Early stopping therefore ended
  training after 15 epochs and returned the untrained weights (training loss
  0.144 instead of ~0.014). Final retraining now runs for the mean best epoch
  found in CV.
- **The final threshold came from training errors (now fixed).** See
  section 7.


## 4. Findings: latent dimension

| Latent | PCA PR-AUC | MLP PR-AUC | CNN PR-AUC |
|---|---|---|---|
| 1 | 0.942 | – | – |
| 2 | **0.978** | 0.976 ± 0.009 | 0.965 ± 0.013 |
| 3 | 0.923 | – | – |
| 4 | 0.951 | 0.976 ± 0.003 | 0.958 ± 0.006 |
| 8 | 0.968 | 0.978 ± 0.003 | **0.979 ± 0.003** |
| 16 | 0.937 | **0.980 ± 0.001** | 0.965 ± 0.012 |
| 32 | 0.923 | 0.973 ± 0.011 | 0.957 ± 0.005 |

(MLP: hidden [64, 32]; CNN: channels [16, 32], kernel 3. PCA was also run at
every k from 1 to 16 and at 24; see `latent_sweep_summary.csv`.)

**Better reconstruction does not mean better detection.** The error on normal
validation beats falls steadily as the latent grows, for all three models (PCA:
0.106 at k = 2 down to 0.005 at k = 32). Detection does not follow it: PR-AUC
peaks at a small latent and then falls. A larger bottleneck lets the model
reconstruct abnormal beats well too, so the gap between normal and abnormal
errors shrinks. This is the main reason the variance-based PCA criteria
(4, 6, 8-12 components) are not the best choice for **anomaly detection**:
they optimize the wrong thing.

**PCA prefers very few components.** With 2 components the model captures only
the dominant shape of a normal beat (55% of variance). Anything that deviates
from that shape gets a large error. The curve over k is erratic, though: k = 3
scores 0.923, k = 8-9 recover to 0.968-0.969. PR-AUC also varies a lot between
folds (std 0.026 at k = 2, up to 0.086 at k = 16). So "k = 2" is a good choice,
not a precise optimum.

**The MLP is insensitive to latent size.** All values from 2 to 32 lie between
0.973 and 0.980, mostly within seed noise. Latent 16 was chosen because it
scores highest and has the smallest seed spread. Latent 8 would be equally
defensible.

**The CNN has a clear optimum at 8.** At 16 and 32 the CNN reconstructs normal
beats better (MSE 0.015 and 0.012 against 0.025) but detection drops by 0.014-0.022. It is the clearest example of the reconstruction-versus-detection
trade-off.


## 5. Findings: architecture

### MLP (latent 16)

| Hidden layers | Parameters | PR-AUC | F2 | Normal MSE |
|---|---|---|---|---|
| [64] | 20,252 | 0.971 ± 0.004 | 0.973 | 0.018 |
| [128] | 40,348 | 0.968 ± 0.003 | 0.972 | 0.017 |
| **[64, 32]** | 23,388 | **0.980 ± 0.001** | 0.978 | 0.026 |
| [128, 64] | 54,812 | 0.978 ± 0.001 | 0.978 | 0.024 |
| [256, 128] | 142,236 | 0.978 ± 0.000 | 0.978 | 0.024 |
| [128, 64, 32] | 57,948 | 0.974 ± 0.002 | 0.974 | 0.043 |

- One hidden layer gives the **best reconstruction and the worst detection**:
  the same pattern as in the latent sweep, at the level of depth instead of
  bottleneck size.
- Two layers work best. Making them wider (up to 6× the parameters) adds
  nothing.
- Three layers train worse (normal MSE nearly doubles) and detect worse. With
  about 230 training beats per fold, a deeper network is harder to fit.
- Chosen: **[64, 32]**, the best and the smallest of the two-layer options.

### CNN (latent 8)

| Channels, kernel | Parameters | PR-AUC | F2 | Normal MSE |
|---|---|---|---|---|
| [16], k = 3 | 19,161 | 0.963 ± 0.003 | 0.971 | 0.028 |
| **[16, 32], k = 3** | 22,281 | **0.979 ± 0.003** | 0.976 | 0.025 |
| [32, 64], k = 3 | 50,697 | 0.979 ± 0.002 | 0.976 | 0.024 |
| [16, 32, 64], k = 3 | 35,209 | 0.979 ± 0.001 | 0.972 | 0.025 |
| [16, 32], k = 5 | 24,393 | 0.978 ± 0.002 | 0.973 | 0.024 |
| [16, 32], k = 7 | 26,505 | 0.980 ± 0.000 | 0.976 | 0.025 |
| [16, 32], k = 9 | 28,617 | 0.980 ± 0.003 | 0.975 | 0.025 |

- A single conv layer is clearly worse. Two or more layers are all equivalent
  (0.978-0.980).
- **Kernel size hardly matters** here. Kernel 7 is highest, but only by
  0.001-0.002, which is well within noise. Any receptive field from 3 to 9
  samples is enough after two pooling layers.
- Chosen: **[16, 32], kernel 3**, the simplest option in the top group.
  [16, 32] with kernel 7 is an equally good alternative if a wider receptive
  field is easier to argue for physiologically.


## 6. Other findings

**Training length.** With early stopping (patience 15), the best epoch was
between about 90 and 360 across all sweep runs (seed-level means of the folds) (maximum 358, MLP latent 32).
No run reached 500. `MAX_EPOCHS` was raised from 200 to 500 because the old cap
cut training short.

**Threshold quantile.** F2 selection picked the 0.90 or 0.95 quantile of the
validation normals' errors in every run. That means roughly 5-10% of normal
validation beats are flagged. F2 did not push the threshold down to the 0.80
quantile, as one might expect from a recall-heavy metric.

**Model complexity.** At the chosen settings all three models reach about
0.98 validation PR-AUC. PCA does it with 420 parameters, the autoencoders with
about 22,000-23,000. **On this data, more complex models do not detect
anomalies better.** Within each family, extra capacity (larger latent, wider or
deeper layers) either does nothing or makes detection worse.

**Initialization.** For the autoencoders, the seed alone changes PR-AUC by up
to 0.013 (CNN latent 2 and 16, MLP latent 32). Any reported difference smaller
than about 0.01 between configurations should not be treated as real.


## 7. Limitations of this selection

- **One factor at a time.** The architecture sweep used the latent size from
  the latent sweep. A different combination (for example a wider MLP with a
  smaller latent) was not tested.
- **Training settings were fixed, not tuned.** Learning rate, batch size and
  weight decay stayed at standard values. The latent and architecture effects
  were much larger than anything these would plausibly change, and with 292
  normal beats a larger search would mostly fit noise.
- **The validation abnormals are the same in every fold.** All 208 abnormal
  training beats appear in each fold, so the fold-to-fold variation only
  reflects which normals are held out. Rare classes are barely represented:
  2 beats of class 5 and 10 of class 3.
- **One patient.** ECG5000 comes from a single patient. These choices are tuned
  to this recording and say nothing about other patients.
- **The final threshold no longer comes from training errors (fixed).**
  Before the fix, `final_evaluation.py` applied the selected quantile to each
  final model's errors on its own training data. Those errors are lower than
  on unseen beats, so the threshold was too low: in a reduced test run the 0.95
  quantile flagged 12% of normal test beats instead of about 5%. (For PCA with
  2 components, the in-sample 0.90 quantile is 0.184 against 0.202 out of
  fold.) Now cross-validation records every normal training beat's
  out-of-fold error, meaning the error from the fold model that did not train
  on it. The threshold is the selected quantile of those errors, fixed before
  the test set is used. One caveat remains: the final model is trained on all
  normals, so its errors on unseen beats may be slightly lower than the fold
  models'. If anything, that makes the threshold a little conservative (fewer
  false alarms, slightly lower recall).
