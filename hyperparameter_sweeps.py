import argparse
import contextlib
import io
import multiprocessing
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
import cross_validation
import mlp_autoencoder
from cnn_autoencoder import CNNAutoencoder
from data_loader import load_data
from mlp_autoencoder import MLPAutoencoder


# ============================================================
# 1. SWEEP DEFINITIONS
# ============================================================

MODEL_NAMES = ["PCA", "MLP", "CNN"]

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


def latent_sweep_variants(model_name, quick=False):
    """Return (latent dimension, config) pairs for one model."""

    if model_name == "PCA":
        component_counts = [2, 8] if quick else PCA_COMPONENT_COUNTS
        return [
            (n_components, {"n_components": n_components})
            for n_components in component_counts
        ]

    latent_dims = [2, 8] if quick else LATENT_DIMS
    base_config = MLP_BASE_CONFIG if model_name == "MLP" else CNN_BASE_CONFIG

    return [
        (latent_dim, {**base_config, "latent_dim": latent_dim})
        for latent_dim in latent_dims
    ]


def architecture_sweep_variants(model_name, quick=False):
    """Return (variant label, config) pairs for one model."""

    if model_name == "MLP":
        hidden_layer_options = MLP_HIDDEN_LAYER_OPTIONS[:2] if quick else MLP_HIDDEN_LAYER_OPTIONS
        return [
            (
                f"hidden {hidden_layers}",
                {
                    **MLP_BASE_CONFIG,
                    "hidden_layers": hidden_layers,
                    "latent_dim": MLP_CHOSEN_LATENT_DIM,
                },
            )
            for hidden_layers in hidden_layer_options
        ]

    if model_name == "CNN":
        channel_options = CNN_CHANNEL_OPTIONS[:1] if quick else CNN_CHANNEL_OPTIONS
        kernel_size_options = CNN_KERNEL_SIZE_OPTIONS[:1] if quick else CNN_KERNEL_SIZE_OPTIONS

        channel_variants = [
            (
                f"channels {channels}, k=3",
                {**CNN_BASE_CONFIG, "channels": channels, "latent_dim": CNN_CHOSEN_LATENT_DIM},
            )
            for channels in channel_options
        ]
        kernel_variants = [
            (
                f"channels [16, 32], k={kernel_size}",
                {**CNN_BASE_CONFIG, "kernel_size": kernel_size, "latent_dim": CNN_CHOSEN_LATENT_DIM},
            )
            for kernel_size in kernel_size_options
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
# 2. RECORD RECONSTRUCTION ERROR OF NORMAL VALIDATION BEATS
# ============================================================

fold_normal_val_mse = []


def record_normal_val_mse(model_function):

    def model_function_with_recording(*args, **kwargs):
        output = model_function(*args, **kwargs)

        if output.get("normal_val_scores") is not None:
            normal_val_scores, _ = output["normal_val_scores"]
            fold_normal_val_mse.append(float(np.mean(normal_val_scores)))

        return output

    return model_function_with_recording


for model_name, model_function in list(cross_validation.MODEL_FUNCTIONS.items()):
    cross_validation.MODEL_FUNCTIONS[model_name] = record_normal_val_mse(model_function)


# ============================================================
# 3. CROSS-VALIDATE ONE CONFIGURATION
# ============================================================

def cross_validate_configuration(data, model_name, variant, model_config, seed):
    """Cross-validate one configuration with one seed.

    Returns one row per threshold quantile (as run_cross_validation
    does), plus columns describing the run.
    """

    start_time = time.perf_counter()

    torch.manual_seed(seed)
    np.random.seed(seed)
    fold_normal_val_mse.clear()

    # The project code prints every fold and epoch; keep the log short.
    with contextlib.redirect_stdout(io.StringIO()):
        results_df, histories, _ = cross_validation.run_cross_validation(
            X_train_normal=data["X_train_normal"],
            X_train_abnormal=data["X_train_abnormal"],
            y_train=data["y_train"],
            model_name=model_name,
            model_configs=[model_config],
        )

    fold_best_epochs = [history["best_epoch"] for history in histories.get(0, [])]

    if fold_best_epochs:
        best_epoch_mean = np.mean(fold_best_epochs)
        best_epoch_max = np.max(fold_best_epochs)
    else:  # PCA has no epochs
        best_epoch_mean = best_epoch_max = np.nan

    return results_df.assign(
        variant=variant,
        latent_dim=model_config.get("latent_dim", model_config.get("n_components")),
        seed=seed,
        parameters=count_parameters(model_name, model_config),
        normal_val_mse=np.mean(fold_normal_val_mse),
        best_epoch_mean=best_epoch_mean,
        best_epoch_max=best_epoch_max,
        hit_max_epochs=any(
            epoch >= mlp_autoencoder.MAX_EPOCHS for epoch in fold_best_epochs
        ),
        seconds=time.perf_counter() - start_time,
    )


# ============================================================
# 4. SUMMARIZE
# ============================================================

def summarize(runs, variant_column, variant_order):
    """Reduce the raw runs to one row per seed, then one row per variant.

    For each seed, the threshold quantile with the best mean F2 is kept
    (the project's selection rule). PR-AUC does not depend on the
    threshold, so it is the same for every quantile.
    """

    per_seed_rows = []

    for (model_name, variant, seed), seed_runs in runs.groupby(["model", variant_column, "seed"]):

        best_quantile_row = seed_runs.sort_values(
            config.SELECTION_METRIC,
            ascending=False,
        ).iloc[0]

        per_seed_rows.append({
            "model": model_name,
            variant_column: variant,
            "seed": seed,
            "parameters": best_quantile_row["parameters"],
            "normal_val_mse": best_quantile_row["normal_val_mse"],
            "pr_auc": best_quantile_row["pr_auc"],
            "pr_auc_fold_std": best_quantile_row["pr_auc_std"],
            "roc_auc": best_quantile_row["roc_auc"],
            "best_f2": best_quantile_row["f2"],
            "best_f2_quantile": best_quantile_row["threshold_quantile"],
            "recall_at_best": best_quantile_row["recall"],
            "precision_at_best": best_quantile_row["precision"],
            "best_epoch_mean": best_quantile_row["best_epoch_mean"],
            "best_epoch_max": best_quantile_row["best_epoch_max"],
            "hit_max_epochs": best_quantile_row["hit_max_epochs"],
        })

    per_seed = pd.DataFrame(per_seed_rows)

    # Mean over seeds, and the spread over seeds ("_seed_std").
    metrics = [
        "normal_val_mse", "pr_auc", "roc_auc", "best_f2",
        "recall_at_best", "precision_at_best", "best_epoch_mean",
    ]
    by_variant = per_seed.groupby(["model", variant_column])

    summary = by_variant[metrics].agg(["mean", "std"])
    summary.columns = [
        metric if statistic == "mean" else f"{metric}_seed_std"
        for metric, statistic in summary.columns
    ]
    summary.insert(0, "parameters", by_variant["parameters"].first())
    summary["pr_auc_fold_std"] = by_variant["pr_auc_fold_std"].mean()
    summary["best_f2_quantiles"] = by_variant["best_f2_quantile"].agg(
        lambda quantiles: ",".join(f"{quantile:.2f}" for quantile in quantiles)
    )
    summary["best_epoch_max"] = by_variant["best_epoch_max"].max()
    summary["n_seeds"] = by_variant.size()
    summary["hit_max_epochs"] = by_variant["hit_max_epochs"].any()

    # Keep the order in which the variants were defined.
    position = {key: index for index, key in enumerate(variant_order)}
    summary = summary.loc[sorted(summary.index, key=lambda key: position[key])]

    return per_seed, summary


# ============================================================
# 5. PLOTS
# =============================================================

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
    fig.suptitle(
        "Latent dimension sweep, 5-fold CV on training data "
        "(error bars = std over seeds)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_architecture_sweep(summary, path):
    """One row per model, one dot per architecture, three metrics."""

    model_names = [
        model_name for model_name in ["MLP", "CNN"]
        if model_name in summary.index.get_level_values("model")
    ]
    panels = [
        ("pr_auc", "Validation PR-AUC"),
        ("best_f2", "Validation F2 (best threshold quantile)"),
        ("normal_val_mse", "Normal validation MSE"),
    ]
    chosen_latent_dim = {"MLP": MLP_CHOSEN_LATENT_DIM, "CNN": CNN_CHOSEN_LATENT_DIM}

    fig, axes = plt.subplots(
        len(model_names), 3,
        figsize=(15, 2.2 + 3.85 * len(model_names)),
        squeeze=False,
    )

    for row, model_name in enumerate(model_names):
        model_summary = summary.loc[model_name]
        y_labels = [
            f"{variant}  ({int(parameters):,} params)"
            for variant, parameters in zip(model_summary.index, model_summary["parameters"])
        ]
        y_positions = np.arange(len(model_summary))[::-1]  

        for column, (metric, title) in enumerate(panels):
            ax = axes[row, column]

            ax.errorbar(
                model_summary[metric],
                y_positions,
                xerr=model_summary[f"{metric}_seed_std"].fillna(0),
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


# =============================================================
# 6. RUN JOBS
# ============================================================

SHARED_DATA = None


def initialize_worker():
    torch.set_num_threads(1)


def run_job(job):
    model_name, variant, model_config, seed = job
    return cross_validate_configuration(SHARED_DATA, model_name, variant, model_config, seed)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep", nargs="?", default="latent", choices=["latent", "architecture"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--workers", type=int, default=8,
                        help="number of parallel processes")
    parser.add_argument("--out", default=config.VALIDATION_RESULTS_PATH)
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: 2 folds, 30 epochs, 1 seed, few variants")
    return parser.parse_args()


# ============================================================
# 7. MAIN
# =============================================================

if __name__ == "__main__":

    args = parse_arguments()

    if args.quick:
        args.seeds = [0]
        args.max_epochs = 30
        args.out += "_quick"
        cross_validation.N_SPLITS = 2

    # train_model reads this module-level limit when it runs.
    mlp_autoencoder.MAX_EPOCHS = args.max_epochs

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    SHARED_DATA = load_data()
    torch.set_num_threads(1)

    if args.sweep == "latent":
        make_variants = latent_sweep_variants
        variant_column = "latent_dim"
    else:
        make_variants = architecture_sweep_variants
        variant_column = "variant"

    # ---------------------------------------------------------------
    # 7.1 Build the list of jobs
    # --------------------------------------------------------

    jobs = []
    variant_order = []

    for model_name in MODEL_NAMES:
        if model_name not in args.models:
            continue

        # PCA is deterministic, so one seed is enough.
        seeds = args.seeds[:1] if model_name == "PCA" else args.seeds

        for variant, model_config in make_variants(model_name, quick=args.quick):
            variant_order.append((model_name, variant))
            jobs += [(model_name, variant, model_config, seed) for seed in seeds]

    # Start the slowest jobs first (CNN, then MLP) to balance the workers.
    job_cost = {"CNN": 2, "MLP": 1, "PCA": 0}
    jobs.sort(key=lambda job: job_cost[job[0]], reverse=True)

    # --------------------------------------------------------
    # 7.2 Run the jobs
    # --------------------------------------------------------

    finished_runs = []
    sweep_start_time = time.perf_counter()

    with multiprocessing.get_context("fork").Pool(
        args.workers,
        initializer=initialize_worker,
    ) as pool:

        for job_number, run_results in enumerate(pool.imap_unordered(run_job, jobs), start=1):
            finished_runs.append(run_results)
            run = run_results.iloc[0]

            print(
                f"[{job_number}/{len(jobs)}] {run['model']} {run['variant']} "
                f"seed={run['seed']} PR-AUC={run['pr_auc']:.4f} "
                f"F2max={run_results['f2'].max():.4f} "
                f"epochs={run['best_epoch_mean']:.0f} ({run['seconds']:.0f}s)",
                file=sys.stderr,
                flush=True,
            )

            # Save after every job so a long sweep can be inspected early.
            all_runs = pd.concat(finished_runs, ignore_index=True)
            all_runs.drop(columns="config").to_csv(
                output_dir / f"{args.sweep}_sweep_runs.csv",
                index=False,
                float_format="%.4f",
            )

    # --------------------------------------------------------
    # 7.3 Save summaries and plot
    # ----------------------------------------------------------

    per_seed, summary = summarize(all_runs, variant_column, variant_order)

    per_seed.to_csv(output_dir / f"{args.sweep}_sweep_per_seed.csv", index=False, float_format="%.4f")
    summary.to_csv(output_dir / f"{args.sweep}_sweep_summary.csv", float_format="%.4f")

    if args.sweep == "latent":
        plot_latent_sweep(summary, output_dir / "latent_sweep.png")
    else:
        plot_architecture_sweep(summary, output_dir / "architecture_sweep.png")

    printed_columns = [
        "parameters", "normal_val_mse", "pr_auc", "pr_auc_seed_std",
        "pr_auc_fold_std", "best_f2", "best_f2_seed_std", "best_f2_quantiles",
        "best_epoch_mean", "best_epoch_max", "hit_max_epochs",
    ]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    print(summary[printed_columns].round(4).to_string())

    minutes = (time.perf_counter() - sweep_start_time) / 60
    print(f"\nDone in {minutes:.1f} min. Results in {output_dir.resolve()}")
