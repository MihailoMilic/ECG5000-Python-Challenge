
# ============================================================
# plots.py
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import RANDOM_SEED, RESULTS_PATH

from pca import train_and_evaluate_pca
from mlp_autoencoder import train_and_evaluate_mlp
from cnn_autoencoder import train_and_evaluate_cnn

MODEL_FUNCTIONS = {
    "PCA": train_and_evaluate_pca,
    "MLP": train_and_evaluate_mlp,
    "CNN": train_and_evaluate_cnn,
}


def plot_per_class_comparison(comparison_df):
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (model, df) in zip(
        axes,
        comparison_df.groupby("model")
    ):

        plot_df = df.melt(
            id_vars=["original_class", "samples"],
            value_vars=["detected", "missed"],
            var_name="result",
            value_name="count",
        )

        plot_df["percentage"] = (
            plot_df["count"] / plot_df["samples"] * 100
        )

        sns.barplot(
            data=plot_df,
            x="original_class",
            y="percentage",
            hue="result",
            ax=ax,
            errorbar=None,
        )

        for patch, count in zip(ax.patches, plot_df["count"]):
            ax.text(
                patch.get_x() + patch.get_width() / 2,
                patch.get_height(),
                str(int(count)),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        quantile = df["threshold_quantile"].iloc[0]
        config = str(df["config"].iloc[0]).replace(", ", "\n")

        ax.set_title(
            f"{model} (Threshold: {quantile:.0%})\n{config}",
            fontsize=9,
        )
        ax.set_xlabel("Original ECG Class")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 115)

    fig.suptitle("Detected vs Missed Samples per Model", fontsize=14)
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_PATH}/07_per_class_detected_vs_missed.png",
        dpi=300,
    )

    plt.close()
    

def plot_error_distributions(
    model_name,
    normal_validation_errors,
    normal_test_errors,
    abnormal_test_errors,
    threshold_quantiles,
):

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.hist(normal_validation_errors, bins=50, alpha=0.2,
            density=True, label="Normal training (out-of-fold CV)")

    ax.hist(normal_test_errors, bins=50, alpha=0.5,
            density=True, label="Normal test")

    ax.hist(abnormal_test_errors, bins=50, alpha=0.5,
            density=True, label="Abnormal test")

    for quantile in threshold_quantiles:
        threshold = np.percentile(normal_validation_errors, quantile * 100)

        ax.axvline(
            threshold,
            linestyle="--",
            label=f"{quantile:.0%} threshold",
        )

    ax.set_xlabel("Reconstruction error (MSE)")
    ax.set_ylabel("Density")
    ax.set_title(f"{model_name} Reconstruction Error Distributions")
    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        f"{RESULTS_PATH}/08_{model_name.lower()}_error_distributions.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    
def plot_learning_curves(mlp_history, cnn_history):
    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(mlp_history["train_loss"], label="MLP Training")
    ax.plot(mlp_history["val_loss"], label="MLP Validation")

    ax.plot(cnn_history["train_loss"], label="CNN Training")
    ax.plot(cnn_history["val_loss"], label="CNN Validation")

    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Log of Reconstruction Loss (MSE)")
    ax.set_title("MLP vs CNN Autoencoder Learning Curves")

    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        f"{RESULTS_PATH}/09_mlp_vs_cnn_learning_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    

def plot_parameters_vs_performance(
    model_parameters,
    comparison_df,
    metric="f1",
):

    plot_df = comparison_df.iloc[1:].copy()

    model_names = plot_df["model"].tolist()
    parameters = [model_parameters[name] for name in model_names]
    performance = plot_df[metric].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))


    bars = axes[0].bar(model_names, parameters)

    axes[0].bar_label(bars, labels=[f"{v:,}" for v in parameters], padding=3)

    axes[0].set_title("Trainable Parameters")
    axes[0].set_ylabel("Number of Parameters")
    axes[0].grid(axis="y", alpha=0.3)


    bars = axes[1].bar(model_names, performance)

    axes[1].bar_label(bars, labels=[f"{v:.3f}" for v in performance], padding=3)

    axes[1].set_title(f"{metric.upper()} Performance")
    axes[1].set_ylabel(metric.upper())
    axes[1].set_ylim(0, 1)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_PATH}/10_parameters_vs_{metric}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
    

def plot_abnormal_reconstructions(
    X_test,
    original_class_test,
    models,
    n_samples=4,
):

    rng = np.random.default_rng(RANDOM_SEED)

    abnormal_indices = []

    for i in range(n_samples):

        class_label = 2 + (i % 4)

        class_indices = np.where(
            original_class_test == class_label
        )[0]

        selected_index = rng.choice(
            class_indices,
            replace=False,
        )

        abnormal_indices.append(selected_index)

    abnormal_indices = np.array(abnormal_indices)

    X_selected = X_test[abnormal_indices]
    

    model_names = list(models.keys())
    n_models = len(model_names)

    fig, axes = plt.subplots(
        n_models,
        n_samples,
        figsize=(15, 3 * n_models),
        sharey=True,
        squeeze=False,
    )

    for i, model_name in enumerate(model_names):

        model = models[model_name]

        output = MODEL_FUNCTIONS[model_name](
            model=model,
            X_test=X_selected,
            predict_only=True,
        )

        reconstructed = output["reconstructed"]

        for j in range(n_samples):

            ax = axes[i, j]

            ax.plot(
                X_selected[j],
                label="Original",
            )

            ax.plot(
                reconstructed[j],
                linestyle="-",
                label="Reconstructed",
            )

            ax.set_title(
                f"Class {original_class_test[abnormal_indices[j]]}\n"
                f"Heartbeat {abnormal_indices[j]}"
            )

            ax.set_xlabel("ECG sample")
            ax.grid(alpha=0.3)

            if j == 0:
                ax.set_ylabel(f"{model_name}\nAmplitude")

            if i == 0 and j == 0:
                ax.legend(fontsize=8)
                

    fig.suptitle(
        "Abnormal Heartbeat Reconstructions",
        y=1.02,
    )

    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_PATH}/11_abnormal_heartbeat_reconstructions.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()