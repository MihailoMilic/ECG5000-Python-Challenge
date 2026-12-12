# ECG5000 Anomaly Detection

Detecting abnormal heartbeats in the ECG5000 dataset with three
reconstruction-based models:

- **PCA reconstruction**
- **MLP autoencoder**
- **1D convolutional (CNN) autoencoder**

Every model is trained on normal heartbeats only. A heartbeat is flagged as
abnormal when its reconstruction error (mean squared error) is above a
threshold. Hyperparameters and the threshold are chosen by cross-validation
on the training set. The models are then compared once on the independent
test set.

**Main result:** all three models reach a test F2 of about 0.98. PCA with
2 components does as well as the neural networks with far fewer parameters,
so it is the simplest adequate model. See `results/test/final_model_comparison.csv`.

## Data

The `ECG5000/` folder contains the UCR ECG5000 dataset:

| Split | Beats | Normal (class 1) | Abnormal (classes 2–5) |
|-------|------:|-----------------:|-----------------------:|
| Train |   500 |              292 |                    208 |
| Test  |  4500 |             2627 |                   1873 |

Each beat has 140 time steps. Only the `.txt` files are used. The `.arff`
and `.ts` files are other formats of the same data.

## Installation

Tested with Python 3.14.

```bash
pip install -r requirements.txt
```

## How to run

Run everything from the repository root.

| Command | What it does | Output |
|---------|--------------|--------|
| `python final_evaluation.py` | Full pipeline: cross-validation, final retraining, test evaluation, plots | `results/validation/`, `results/test/` |
| `python hyperparameter_sweeps.py latent` | Latent-size sweep (PCA, MLP, CNN; 3 seeds) | `results/validation/latent_sweep*` |
| `python hyperparameter_sweeps.py architecture` | Architecture sweep at the chosen latent sizes | `results/validation/architecture_sweep*` |
| `python pca_visualization.py` | PCA exploration plots | `results/exploration/` |
| `explore_dataset.ipynb` | Initial exploratory data analysis | inline |

On a laptop CPU, `final_evaluation.py` takes from several minutes up to about
an hour. The two sweeps run 8 jobs in parallel and take about 4 and 9 minutes.
The sweeps only produced the evidence for the settings in `config.py`.
You do not need to run them to reproduce the final results.

## Pipeline

1. **Load data** (`data_loader.py`): read the train and test files, then
   split the training beats into normal and abnormal.
2. **Cross-validation** (`cross_validation.py`):
   - Stratified 5-fold CV over the normal training beats.
   - Each validation fold holds the held-out normal beats plus all
     abnormal training beats. Sample weights correct the class proportions
     so that they match the test set.
   - Thresholds are tried at the 80th–99th percentiles of the normal
     reconstruction errors.
   - Configurations are compared by PR-AUC. The threshold is chosen by F2,
     because missing an abnormal beat costs more than a false alarm.
3. **Final retraining** (`final_evaluation.py`): retrain each model on all
   normal training beats. The neural networks train for the mean best epoch
   from CV. The threshold comes from the out-of-fold CV errors on normal beats.
4. **Test evaluation**: overall metrics (F2, F1, balanced accuracy, precision,
   recall, ROC-AUC, PR-AUC) and detection rates per abnormal class.

## Project structure

| File | Purpose |
|------|---------|
| `config.py` | Constants, chosen hyperparameters and training settings |
| `data_loader.py` | Loading and splitting the data |
| `pca.py` | PCA reconstruction model |
| `mlp_autoencoder.py` | MLP autoencoder and the shared training loop (early stopping) |
| `cnn_autoencoder.py` | 1D CNN autoencoder |
| `cross_validation.py` | CV, threshold search, metrics |
| `final_evaluation.py` | Main entry point: runs the whole pipeline |
| `plots.py` | All figures produced by the pipeline |
| `hyperparameter_sweeps.py` | Latent-size and architecture sweeps |
| `hyperparameter_findings.md` | Sweep results and the reasoning behind every chosen setting |
| `pca_visualization.py` | PCA exploration: explained variance, null scree test, loadings, reconstructions |
| `ecg_pca_null_scree.py` | Standalone permutation null test for the number of PCA components (shows plots, saves nothing) |
| `explore_dataset.ipynb` | Exploratory data analysis |

## Results

Figures are numbered in the order they appear in the report.

- `results/exploration/`: PCA analysis (figures 01–06)
- `results/validation/`: CV results per model, learning curves (09) and
  the hyperparameter sweeps
- `results/test/`: final model comparison, per-class comparison and test
  figures (07, 08, 10, 11)

## Reproducibility

All randomness is seeded (`RANDOM_SEED = 42` in `config.py`).

- **Sweeps:** fully reproducible. Each job runs on one CPU thread with its
  own seed.
- **`final_evaluation.py`:** trains with PyTorch's default multi-threading.
  Threads can add floating-point numbers in a different order from run to
  run, which can shift where early stopping ends.

The MLP and CNN test scores can therefore differ slightly between runs (in
our runs by at most 0.004 F2 and 0.011 PR-AUC). The chosen configurations,
the threshold and the conclusions stay the same. PCA is deterministic.

## Authors

Robert Jano, Mihailo Milic, Björn Jóhannesson
