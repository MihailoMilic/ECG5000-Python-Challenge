
# ============================================================
# plots.py
# ============================================================

import matplotlib.pyplot as plt
import seaborn as sns

from config import RESULTS_PATH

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