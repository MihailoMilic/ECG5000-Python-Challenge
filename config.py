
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

RESULTS_PATH = "results_debug"

N_RECONSTRUCTIONS = 4


# ============================================================
# 2. PCA HYPERPARAMETERS
# ============================================================

PCA_CONFIGS = [
    {"n_components": 4},
    {"n_components": 6},
    {"n_components": 10},
]


# ============================================================
# 3. MLP AUTOENCODER HYPERPARAMETERS
# ============================================================

MLP_CONFIGS = [
    {
        "hidden_layers": [64],
        "latent_dim": 32,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [64],
        "latent_dim": 16,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [64],
        "latent_dim": 8,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [64, 32],
        "latent_dim": 16,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [64, 32],
        "latent_dim": 8,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [128, 64],
        "latent_dim": 16,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [128, 64],
        "latent_dim": 8,
        "learning_rate": 0.001,
        "batch_size": 64,
        "weight_decay": 0.0,
    },
    {
        "hidden_layers": [64, 32],
        "latent_dim": 16,
        "learning_rate": 0.0005,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
]


# ============================================================
# 4. 1D CNN AUTOENCODER HYPERPARAMETERS
# ============================================================

CNN_CONFIGS = [
    {
        "channels": [16],
        "latent_dim": 32,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [16],
        "latent_dim": 16,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [16],
        "latent_dim": 8,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [16, 32],
        "latent_dim": 16,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [16, 32],
        "latent_dim": 8,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [32, 64],
        "latent_dim": 16,
        "kernel_size": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [16, 32],
        "latent_dim": 16,
        "kernel_size": 5,
        "learning_rate": 0.001,
        "batch_size": 32,
        "weight_decay": 0.0,
    },
    {
        "channels": [16, 32],
        "latent_dim": 16,
        "kernel_size": 3,
        "learning_rate": 0.0005,
        "batch_size": 32,
        "weight_decay": 0.0001,
    },
]


# ============================================================
# 5. TRAINING CONFIGURATION
# ============================================================

MAX_EPOCHS = 200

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