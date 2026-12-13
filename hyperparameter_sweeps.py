"""Hyperparameter sweeps for PCA, the MLP autoencoder and the CNN autoencoder.

Every configuration is cross-validated with run_cross_validation from
cross_validation.py, once per seed. The results are saved in
results/validation/ and summarised in the comments of config.py.

    python hyperparameter_sweeps.py latent
    python hyperparameter_sweeps.py architecture
"""

from argparse import ArgumentParser
import contextlib
from contextlib import redirect_stdout
import io
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
from cross_validation import run_cross_validation
from cnn_autoencoder import CNNAutoencoder
from data_loader import load_data
from mlp_autoencoder import MLPAutoencoder


# ===========================
# 1. Fixed Hyperparameters
# ============================
MODEL_NAMES = ["PCA", "MLP", "CNN"]
SEEDS = [0, 1, 2]
N_WORKERS = 8

TRAINING_SETTINGS = {
    "learning_rate": 0.001,
    "batch_size": 32,
    "weight_decay": 0.0,
}

MLP_BASE_CONFIG = {"hidden_layers": [64, 32], **TRAINING_SETTINGS}
CNN_BASE_CONFIG = {"channels": [16, 32], "kernel_size": 3, **TRAINING_SETTINGS}

LATENT_DIMS = [2, 4, 8, 16, 32]
PCA_COMPONENT_COUNTS = list(range(1, 17)) + [24, 32]

# Latent dimensions chosen in the latent sweep (best validation PR-AUC),
# used as the fixed latent size in the architecture sweep.
MLP_CHOSEN_LATENT_DIM = 16
CNN_CHOSEN_LATENT_DIM = 8

MLP_HIDDEN_LAYER_OPTIONS = [[64], [128], [64, 32], [128, 64], [256, 128], [128, 64, 32]]
CNN_CHANNEL_OPTIONS = [[16], [16, 32], [32, 64], [16, 32, 64]]
CNN_KERNEL_SIZE_OPTIONS = [5, 7, 9]  # kernel 3 is already in the channel options


def latent_sweep_variants(model_name):
    """Return (latent dimension, config) pairs for one model."""

    if model_name == "PCA":
        return [(k, {"n_components": k}) for k in PCA_COMPONENT_COUNTS]

    base_config = MLP_BASE_CONFIG if model_name == "MLP" else CNN_BASE_CONFIG

    return [
        (latent_dim, {**base_config, "latent_dim": latent_dim})
        for latent_dim in LATENT_DIMS
    ]


def architecture_sweep_variants(model_name):
    """Return (variant label, config) pairs for one model."""

    if model_name == "MLP":
        return [
            (
            f"hidden {hidden_layers}",
                {**MLP_BASE_CONFIG, "hidden_layers": hidden_layers, "latent_dim": MLP_CHOSEN_LATENT_DIM},
            )
            for hidden_layers in MLP_HIDDEN_LAYER_OPTIONS
        ]

    if model_name == "CNN":
        channel_variants = [
            (
                f"channels {channels}, k=3",
                {**CNN_BASE_CONFIG, "channels": channels, "latent_dim": CNN_CHOSEN_LATENT_DIM},
            )
            for channels in CNN_CHANNEL_OPTIONS
        ]
        kernel_variants = [
            (
                f"channels [16, 32], k={kernel_size}",
                {**CNN_BASE_CONFIG, "kernel_size": kernel_size, "latent_dim": CNN_CHOSEN_LATENT_DIM},
            )
            for kernel_size in CNN_KERNEL_SIZE_OPTIONS
        ]
        return channel_variants + kernel_variants

    return []  # PCA has no architecture to vary


def count_parameters(model_name, model_config, input_dim=140):
    """Number of trainable parameters (PCA: components plus mean)."""

    if model_name == "PCA":
        return model_config["n_components"] * input_dim + input_dim

    if model_name == "MLP":
        model = MLPAutoencoder(
            input_dim,
            model_config["hidden_layers"],
            model_config["latent_dim"],
        )
    else:
        model = CNNAutoencoder(
            input_dim,
            model_config["channels"],
            model_config["latent_dim"],
            model_config["kernel_size"],
        )

    return sum(parameter.numel() for parameter in model.parameters())


# ============================================================
# 2. CROSS-VALIDATE ONE CONFIGURATION WITH ONE SEED
# ============================================================

def run_job(train_data, model_name, variant, model_config, seed):
    """Cross-validate one configuration with one seed and return one result row."""

    # 8 jobs run at the same time, so each one uses a single CPU core.
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)


 # Hide unreadable parallel terminal output
    with redirect_stdout(io.StringIO()):
        results_df, histories, oof_normal_scores = run_cross_validation(
            X_train_normal=train_data["X_train_normal"],
            X_train_abnormal=train_data["X_train_abnormal"],
            y_train=train_data["y_train"],
            model_name=model_name,
            model_configs=[{**model_config, "seed": seed}], # Pass in the seed to model initialization
        )

    # Keep the threshold quantile with the best F2, as the pipeline does.
    # PR-AUC does not depend on the threshold.
    best = results_df.sort_values(config.SELECTION_METRIC, ascending=False).iloc[0]

    fold_best_epochs = [history["best_epoch"] for history in histories.get(0, [])]
    if not fold_best_epochs:  # PCA is not trained in epochs
        fold_best_epochs = [np.nan]

    print(f"{model_name} {variant} seed={seed}: PR-AUC {best['pr_auc']:.4f}, F2 {best['f2']:.4f}", flush=True)

    return {
        "model": model_name,
        "variant": variant,
        "seed": seed,
        "parameters": count_parameters(model_name, model_config),
        "normal_val_mse": np.mean(oof_normal_scores[0]),
        "pr_auc": best["pr_auc"],
        "pr_auc_fold_std": best["pr_auc_std"],
        "best_f2": best["f2"],
        "best_f2_quantile": best["threshold_quantile"],
        "best_epoch_mean": np.mean(fold_best_epochs),
        "best_epoch_max": np.max(fold_best_epochs),
    }


def summarize(per_seed: pd.DataFrame):
    """Mean over seeds for every configuration, and the spread over seeds."""

    by_variant = per_seed.groupby(["model", "variant"], sort=False)

    summary = by_variant.agg(
        #named aggregation syntax for pandas
        # new column name: (old column name, statistic)
        parameters=("parameters", "first"),
        normal_val_mse=("normal_val_mse", "mean"),
        normal_val_mse_seed_std=("normal_val_mse", "std"),
        pr_auc=("pr_auc", "mean"),
        pr_auc_seed_std=("pr_auc", "std"),
        pr_auc_fold_std=("pr_auc_fold_std", "mean"),
        best_f2=("best_f2", "mean"),
        best_f2_seed_std=("best_f2", "std"),
        best_epoch_mean=("best_epoch_mean", "mean"),
        best_epoch_max=("best_epoch_max", "max"),
    )

    return summary.reindex(MODEL_NAMES, level="model")


# ============================================================
# 3. PLOTS
# ============================================================

MODEL_COLORS = {"PCA": "#257de0", "MLP": "#f47230", "CNN": "#00b894"}


def style_axis(ax):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_latent_sweep(summary, path):
    """Three panels against latent dimension: normal MSE, PR-AUC, F2."""

    panels = [
        ("normal_val_mse", "Normal validation MSE (log)", True),
        ("pr_auc", "Validation PR-AUC", False),
        ("best_f2", "Validation F2 (best threshold quantile)", False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    for ax, (metric, title, log_scale) in zip(axes, panels):

        for model_name in summary.index.get_level_values("model").unique():
            model_summary = summary.loc[model_name]
            seed_std = model_summary[f"{metric}_seed_std"].fillna(0)  # PCA: no seed spread

            ax.errorbar(
                model_summary.index,
                model_summary[metric],
                yerr=seed_std,
                label=model_name,
                color=MODEL_COLORS[model_name],
                linewidth=2,
                marker="o",
                markersize=6,
                capsize=3,
            )

        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.minorticks_off()
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("Latent dimension (PCA: components)")
        ax.set_title(title)
        style_axis(ax)

    axes[0].legend(frameon=False)
    fig.suptitle("Latent dimension sweep, 5-fold CV on training data (error bars = std over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_architecture_sweep(summary, path):
    """One row per model, one dot per architecture, three metrics."""

    model_names = ["MLP", "CNN"]
    panels = [
        ("pr_auc", "Validation PR-AUC"),
        ("best_f2", "Validation F2 (best threshold quantile)"),
        ("normal_val_mse", "Normal validation MSE"),
    ]
    chosen_latent_dim = {"MLP": MLP_CHOSEN_LATENT_DIM, "CNN": CNN_CHOSEN_LATENT_DIM}

    fig, axes = plt.subplots(len(model_names), 3, figsize=(15, 2.2 + 3.85 * len(model_names)))

    for row, model_name in enumerate(model_names):
        model_summary = summary.loc[model_name]
        y_labels = [
            f"{variant}  ({int(parameters):,} params)"
            for variant, parameters in zip(model_summary.index, model_summary["parameters"])
        ]
        y_positions = np.arange(len(model_summary))[::-1]  # first variant at the top

        for column, (metric, title) in enumerate(panels):
            ax = axes[row, column]

            ax.errorbar(
                model_summary[metric],
                y_positions,
                xerr=model_summary[f"{metric}_seed_std"],
                fmt="o",
                color=MODEL_COLORS[model_name],
                markersize=7,
                capsize=3,
                linewidth=2,
            )
            ax.set_yticks(
                y_positions,
                y_labels if column == 0 else [""] * len(y_positions),
                fontsize=9,
            )
            ax.set_ylim(-0.6, len(model_summary) - 0.4)
            ax.set_title(
                f"{model_name} (latent {chosen_latent_dim[model_name]}): {title}",
                fontsize=10,
            )
            style_axis(ax)

    fig.suptitle("Architecture sweep, 5-fold CV on training data (error bars = std over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================
# 4. MAIN
# ============================================================

if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("sweep", choices=["latent", "architecture"])
    sweep = parser.parse_args().sweep

    make_variants = latent_sweep_variants if sweep == "latent" else architecture_sweep_variants

    # The sweeps only use the training data.
    data = load_data()
    train_data = {key: data[key] for key in ["X_train_normal", "X_train_abnormal", "y_train"]}

    # One job = one configuration with one seed. The slowest model
    # comes first, so all workers finish at about the same time.
    # this makes validation go from 70min to about 10min
    jobs = []

    for model_name in ["CNN", "MLP", "PCA"]:
        seeds = SEEDS[:1] if model_name == "PCA" else SEEDS  # PCA is deterministic

        for variant, model_config in make_variants(model_name):
            for seed in seeds:
                jobs.append((train_data, model_name, variant, model_config, seed))
    with Pool(N_WORKERS) as pool:
        per_seed = pd.DataFrame(pool.starmap(run_job, jobs))

    summary = summarize(per_seed)

    output_dir = Path(config.VALIDATION_RESULTS_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed.to_csv(output_dir / f"{sweep}_sweep_per_seed.csv", index=False, float_format="%.4f")
    summary.to_csv(output_dir / f"{sweep}_sweep_summary.csv", float_format="%.4f")

    if sweep == "latent":
        plot_latent_sweep(summary, output_dir / "latent_sweep.png")
    else:
        plot_architecture_sweep(summary, output_dir / "architecture_sweep.png")

    pd.set_option("display.width", 250)
    print(summary.round(4).to_string())