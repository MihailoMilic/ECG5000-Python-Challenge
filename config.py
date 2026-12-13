
# ============================================================
# config.py
# ============================================================

# ============================================================
# 1. GENERAL CONFIGURATION
# ============================================================

RANDOM_SEED = 42

N_SPLITS = 5

SELECTION_METRIC = "f2"

THRESHOLD_QUANTILES = [0.80, 0.85, 0.90, 0.95, 0.99]

# Thresholds drawn in the error distribution plots
PLOTTED_THRESHOLD_QUANTILES = [0.90, 0.95, 0.99]

TEST_RESULTS_PATH = "results/test"
VALIDATION_RESULTS_PATH = "results/validation"
EXPLORATION_RESULTS_PATH = "results/exploration"

N_RECONSTRUCTIONS = 4


# ============================================================
# 2. PCA HYPERPARAMETERS
# ============================================================
#
# Chosen with hyperparameter_sweeps.py (5-fold CV on the training
# data only, results in results/validation/). Only the threshold
# quantile is still selected by the cross-validation in
# final_evaluation.py.
#
# Selection rule: highest validation PR-AUC, but if several
# options are within noise of the best (differences ~0.002, while
# the std over folds is 0.03-0.04 and over seeds up to 0.011),
# take the simplest one.

# Latent sweep, k = 1..16, 24, 32: k = 2 has the best validation
# PR-AUC (0.978) and F2 (0.983). More components reconstruct normal
# beats better but also reconstruct abnormal ones, so detection drops.
PCA_CONFIGS = [
    {"n_components": 2},
]


# ============================================================
# 3. MLP AUTOENCODER HYPERPARAMETERS
# ============================================================
#
# Latent sweep (2-32, hidden [64, 32]): flat, 0.975-0.982 PR-AUC,
# all within noise; latent 16 (0.978) has the smallest seed spread.
# Architecture sweep at latent 16:
#   [64] / [128]          0.972 / 0.962  (best reconstruction, worst detection)
#   [64, 32]              0.978          <- chosen, 23k parameters
#   [128, 64] / [256, 128] 0.976 / 0.977 (2-6x parameters, no gain)
#   [128, 64, 32]         0.976          (reconstructs worse)
# Learning rate, batch size and weight decay are fixed, not tuned.

MLP_CONFIGS = [
    {
        "hidden_layers": [64, 32],
        "latent_dim": 16,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
]


# ============================================================
# 4. 1D CNN AUTOENCODER HYPERPARAMETERS
# ============================================================
#
# Latent sweep (2-32, channels [16, 32], kernel 3): clear peak at
# latent 8 (0.975); 16 and 32 drop to 0.963-0.964.
# Architecture sweep at latent 8:
#   channels [16]                     0.962  (too shallow)
#   [16, 32] / [32, 64] / [16, 32, 64] 0.975 / 0.979 / 0.979
#   kernel 3 / 5 / 7 / 9 ([16, 32])    0.975 / 0.979 / 0.981 / 0.979
# Chosen: [16, 32], kernel 3, the simplest. It is 0.004-0.006 below
# the others, well inside the std over folds (0.04).

CNN_CONFIGS = [
    {
        "channels": [16, 32],
        "latent_dim": 8,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
]


# ============================================================
# 5. TRAINING CONFIGURATION
# ============================================================

# The latest best epoch in any sweep run was 381; 200 cut
# training short.
MAX_EPOCHS = 500

EARLY_STOPPING_PATIENCE = 15

MIN_DELTA = 0.0001

OPTIMIZER = "Adam"

LOSS_FUNCTION = "MSE"


# ============================================================
# 6. MODEL CONFIGURATIONS
# ============================================================

EXPERIMENTS = {
    "PCA": PCA_CONFIGS,
    "MLP": MLP_CONFIGS,
    "CNN": CNN_CONFIGS,
}