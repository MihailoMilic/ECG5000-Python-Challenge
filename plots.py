
# ============================================================
# plots.py
# ============================================================

import ast

import numpy as np
import matplotlib.pyplot as plt

from config import RANDOM_SEED, TEST_RESULTS_PATH, VALIDATION_RESULTS_PATH

from pca import train_and_evaluate_pca
from mlp_autoencoder import train_and_evaluate_mlp
from cnn_autoencoder import train_and_evaluate_cnn

MODEL_FUNCTIONS = {
    "PCA": train_and_evaluate_pca,
    "MLP": train_and_evaluate_mlp,
    "CNN": train_and_evaluate_cnn,
}


# ============================================================
# 1. SHARED STYLE
# ============================================================

MODEL_ORDER = ["PCA", "MLP", "CNN"]

# Cool colours only, checked to stay distinguishable with colour blindness.
MODEL_COLORS = {
    "PCA": "#1b4f9c",  # navy
    "MLP": "#00b894",  # aqua
    "CNN": "#9d7cf0",  # lavender
}

# Darker line = stricter threshold.
THRESHOLD_STYLES = {
    0.90: {"color": "#9d7cf0", "linestyle": ":"},
    0.95: {"color": "#00b894", "linestyle": "--"},
    0.99: {"color": "#1b4f9c", "linestyle": "-."},
}

ORIGINAL_COLOR = "#333333"

CLASS_NAMES = {
    1: "Normal",
    2: "R-on-T PVC",
    3: "PVC",
    4: "SP or EB",
    5: "Unclassified",
}

REPORT_STYLE = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def percentile_name(quantile):
    return f"{quantile * 100:.0f}th percentile"


def describe_model(model_name, config):
    """Short label of a model and its chosen configuration."""
    if isinstance(config, str):
        config = ast.literal_eval(config)

    if model_name == "PCA":
        return f"PCA ({config['n_components']} components)"

    if model_name == "MLP":
        return (
            f"MLP (layers {config['hidden_layers']}, "
            f"latent {config['latent_dim']})"
        )

    return (
        f"CNN (channels {config['channels']}, "
        f"kernel {config['kernel_size']}, latent {config['latent_dim']})"
    )


# ============================================================
# 2. TEST SET: SHARE FLAGGED PER ORIGINAL CLASS
# ============================================================

def plot_per_class_comparison(comparison_df):

    with plt.rc_context(REPORT_STYLE):

        fig, ax = plt.subplots(figsize=(9, 4.2))

        classes = sorted(comparison_df["original_class"].unique())
        positions = np.arange(len(classes))
        bar_width = 0.26

        for i, model_name in enumerate(MODEL_ORDER):

            model_df = (
                comparison_df[comparison_df["model"] == model_name]
                .set_index("original_class")
                .loc[classes]
            )
            flagged_percentage = (
                model_df["detected"] / model_df["samples"] * 100
            )

            bars = ax.bar(
                positions + (i - 1) * bar_width,
                flagged_percentage,
                width=bar_width - 0.02,
                color=MODEL_COLORS[model_name],
                label=describe_model(model_name, model_df["config"].iloc[0]),
            )

            ax.bar_label(
                bars,
                labels=[f"{value:.1f}" for value in flagged_percentage],
                padding=2,
                fontsize=7,
                color="#444444",
            )

        samples = (
            comparison_df.groupby("original_class")["samples"].first()
        )
        ax.set_xticks(
            positions,
            [
                f"{int(c)}: {CLASS_NAMES[int(c)]}\n(n = {int(samples[c])})"
                for c in classes
            ],
        )

        quantile = comparison_df["threshold_quantile"].iloc[0]

        ax.set_ylabel("Beats flagged as abnormal (%)")
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="x", visible=False)
        ax.set_title(
            "Test beats flagged as abnormal, per original class "
            f"(threshold: {percentile_name(quantile)})"
        )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=3,
        )

        fig.savefig(
            f"{TEST_RESULTS_PATH}/07_per_class_detected_vs_missed.png"
        )
        plt.close(fig)


# ============================================================
# 3. TEST SET: RECONSTRUCTION ERROR DISTRIBUTIONS
# ============================================================

def plot_error_distributions(
    model_name,
    normal_validation_errors,
    normal_test_errors,
    abnormal_test_errors,
    threshold_quantiles,
    selected_quantile=None,
):

    with plt.rc_context(REPORT_STYLE):

        fig, ax = plt.subplots(figsize=(8, 4))

        # The errors span two orders of magnitude, so use a log axis
        # with bins of equal width on that axis.
        all_errors = np.concatenate([
            normal_validation_errors,
            normal_test_errors,
            abnormal_test_errors,
        ])
        bins = np.geomspace(all_errors.min(), all_errors.max(), 60)

        def share(errors):
            return np.full(len(errors), 100 / len(errors))

        ax.hist(
            normal_validation_errors,
            bins=bins,
            weights=share(normal_validation_errors),
            alpha=0.2,
            label="Normal, training (out-of-fold)",
        )
        ax.hist(
            normal_test_errors,
            bins=bins,
            weights=share(normal_test_errors),
            alpha=0.5,
            label="Normal, test",
        )
        ax.hist(
            abnormal_test_errors,
            bins=bins,
            weights=share(abnormal_test_errors),
            alpha=0.5,
            label="Abnormal, test",
        )

        for quantile in threshold_quantiles:
            threshold = np.quantile(normal_validation_errors, quantile)
            label = f"{percentile_name(quantile)} threshold"
            if quantile == selected_quantile:
                label += " (selected)"

            ax.axvline(
                threshold,
                linewidth=2.2 if quantile == selected_quantile else 1.5,
                label=label,
                **THRESHOLD_STYLES[quantile],
            )

        ax.set_xscale("log")
        ax.set_xlabel("Reconstruction error (MSE, log scale)")
        ax.set_ylabel("Share of beats per bin (%)")
        ax.set_title(f"{model_name}: reconstruction errors on the test set")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

        fig.savefig(
            f"{TEST_RESULTS_PATH}/08_{model_name.lower()}_error_distributions.png"
        )
        plt.close(fig)


# ============================================================
# 4. VALIDATION: LEARNING CURVES
# ============================================================

def plot_learning_curves(mlp_history, cnn_history):

    with plt.rc_context(REPORT_STYLE):

        fig, ax = plt.subplots(figsize=(8, 4))

        for model_name, history in [("MLP", mlp_history), ("CNN", cnn_history)]:
            color = MODEL_COLORS[model_name]
            ax.plot(
                history["train_loss"],
                color=color,
                linestyle="--",
                linewidth=1.5,
                label=f"{model_name}, training",
            )
            ax.plot(
                history["val_loss"],
                color=color,
                linewidth=2,
                label=f"{model_name}, validation",
            )

        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction loss (MSE, log scale)")
        ax.set_title("Autoencoder learning curves (mean over CV folds)")
        ax.legend(ncol=2)

        fig.savefig(
            f"{VALIDATION_RESULTS_PATH}/09_mlp_vs_cnn_learning_curves.png"
        )
        plt.close(fig)


# ============================================================
# 5. TEST SET: MODEL SIZE AGAINST PERFORMANCE
# ============================================================

def plot_parameters_vs_performance(
    model_parameters,
    comparison_df,
    metric="f1",
):

    with plt.rc_context(REPORT_STYLE):

        fig, ax = plt.subplots(figsize=(7, 4))

        for _, row in comparison_df.iterrows():
            model_name = row["model"]
            parameters = model_parameters[model_name]

            ax.scatter(
                parameters,
                row[metric],
                s=90,
                color=MODEL_COLORS[model_name],
                edgecolor="white",
                linewidth=1.5,
                zorder=3,
            )
            label_below = model_name == "CNN"
            ax.annotate(
                f"{model_name}: {parameters:,} parameters, "
                f"{metric.upper()} {row[metric]:.3f}",
                (parameters, row[metric]),
                xytext=(0, -16 if label_below else 12),
                textcoords="offset points",
                ha="center",
                va="top" if label_below else "bottom",
                fontsize=8.5,
            )

        ax.set_xscale("log")
        ax.set_xlim(100, 300_000)
        ax.set_ylim(0.95, 1.0)
        ax.set_xlabel("Learned parameters (log scale)")
        ax.set_ylabel(f"{metric.upper()} on the test set")
        ax.set_title(f"Model size against test {metric.upper()}")

        fig.savefig(f"{TEST_RESULTS_PATH}/10_parameters_vs_{metric}.png")
        plt.close(fig)


# ============================================================
# 6. TEST SET: EXAMPLE RECONSTRUCTIONS OF ABNORMAL BEATS
# ============================================================

def plot_abnormal_reconstructions(
    X_test,
    original_class_test,
    models,
    n_samples=4,
):

    # One random test beat from each abnormal class (2 to 5).
    rng = np.random.default_rng(RANDOM_SEED)

    abnormal_indices = []

    for i in range(n_samples):
        class_label = 2 + (i % 4)
        class_indices = np.where(original_class_test == class_label)[0]
        abnormal_indices.append(rng.choice(class_indices))

    abnormal_indices = np.array(abnormal_indices)
    X_selected = X_test[abnormal_indices]

    model_names = [name for name in MODEL_ORDER if name in models]

    with plt.rc_context(REPORT_STYLE):

        fig, axes = plt.subplots(
            len(model_names),
            n_samples,
            figsize=(12, 2.4 * len(model_names)),
            sharex=True,
            sharey=True,
            squeeze=False,
        )

        for i, model_name in enumerate(model_names):

            output = MODEL_FUNCTIONS[model_name](
                model=models[model_name],
                X_test=X_selected,
                predict_only=True,
            )
            reconstructed = output["reconstructed"]
            color = MODEL_COLORS[model_name]

            for j in range(n_samples):

                ax = axes[i, j]
                ax.plot(
                    X_selected[j],
                    color=ORIGINAL_COLOR,
                    linewidth=1.2,
                    label="Original beat",
                )
                ax.plot(
                    reconstructed[j],
                    color=color,
                    linewidth=1.6,
                    label=f"{model_name} reconstruction",
                )

                mse = np.mean((X_selected[j] - reconstructed[j]) ** 2)
                ax.text(
                    0.5,
                    0.05,
                    f"MSE {mse:.3f}",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=8.5,
                    color="#444444",
                )

                if i == 0:
                    class_label = int(original_class_test[abnormal_indices[j]])
                    ax.set_title(
                        f"Class {class_label}: {CLASS_NAMES[class_label]}"
                        f"\n(test beat {abnormal_indices[j]})"
                    )
                if j == 0:
                    ax.set_ylabel(f"{model_name}\nAmplitude")
                if i == len(model_names) - 1:
                    ax.set_xlabel("Sample")

        legend_lines = [axes[0, 0].lines[0]] + [
            axes[i, 0].lines[1] for i in range(len(model_names))
        ]
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.suptitle("Reconstructions of abnormal test beats", y=1.0)
        fig.legend(
            handles=legend_lines,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.965),
            ncol=len(legend_lines),
        )

        fig.savefig(
            f"{TEST_RESULTS_PATH}/11_abnormal_heartbeat_reconstructions.png"
        )
        plt.close(fig)
