
# ============================================================
# pca_reconstruction_trial.py
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from data_loader import load_data


# ============================================================
# 1. CONFIGURATION
# ============================================================

PLOT_PATH = "plots"

N_RELEVANT_COMPONENTS = 6
N_SHOWN_COMPONENTS = 4
N_RECONSTRUCTIONS = 4

N_NULL_ITERATIONS = 100
NULL_PERCENTILE = 95
RANDOM_SEED = 42

THRESHOLD_QUANTILE = 95

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

data = load_data()

X_train_normal = data["X_train_normal"]
X_train_abnormal = data["X_train_abnormal"]

X_test_normal = data["X_test_normal"]
X_test_abnormal = data["X_test_abnormal"]


# ============================================================
# 3. FIT PCA ON NORMAL TRAINING DATA
# ============================================================

pca = PCA()
pca.fit(X_train_normal)

explained_variance = pca.explained_variance_
explained_variance_ratio = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(explained_variance_ratio)

print("\nPCA SUMMARY")
print("Number of components:", pca.n_components_)
print(
    f"Variance explained by first {N_RELEVANT_COMPONENTS} components:",
    f"{cumulative_variance[N_RELEVANT_COMPONENTS - 1]:.4f}",
)

# ------------------------------------------------------------
# Cumulative explained variance
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    np.arange(1, pca.n_components_ + 1),
    cumulative_variance,
    marker="o",
    markersize=3,
)

ax.axhline(
    0.90,
    linestyle="--",
    label="90% explained variance",
)

ax.axhline(
    0.95,
    linestyle="--",
    label="95% explained variance",
)

ax.axvline(
    N_RELEVANT_COMPONENTS,
    linestyle=":",
    label=f"{N_RELEVANT_COMPONENTS} selected components",
)

ax.set_xlabel("Number of components")
ax.set_ylabel("Cumulative explained variance")
ax.set_title("PCA Cumulative Explained Variance")
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(
    f"{PLOT_PATH}/02_pca_cumulative_explained_variance.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ============================================================
# 4. SCREE PLOT AND NULL SCREE (PARALLEL ANALYSIS)
# ============================================================

# ------------------------------------------------------------
# Generate null eigenvalues by independently permuting
# each feature across observations.
#
# This preserves the marginal distribution of each ECG
# time point while removing correlations between time points.
# ------------------------------------------------------------

null_eigenvalues = np.zeros(
    (N_NULL_ITERATIONS, pca.n_components_)
)

for iteration in range(N_NULL_ITERATIONS):

    X_null = np.empty_like(X_train_normal)

    for column in range(X_train_normal.shape[1]):
        X_null[:, column] = rng.permutation(X_train_normal[:, column])

    X_null_centered = X_null - X_null.mean(axis=0)

    null_covariance = np.cov(
        X_null_centered,
        rowvar=False,
    )

    null_eigenvalues[iteration] = np.linalg.eigvalsh(
        null_covariance
    )[::-1]

# ------------------------------------------------------------
# Calculate null reference values
# ------------------------------------------------------------

null_mean = np.mean(null_eigenvalues, axis=0)

null_upper = np.percentile(
    null_eigenvalues,
    NULL_PERCENTILE,
    axis=0,
)

n_parallel_components = np.sum(
    explained_variance > null_upper
)

print("\nPARALLEL ANALYSIS")
print("Null iterations:", N_NULL_ITERATIONS)
print("Null reference percentile:", NULL_PERCENTILE)
print("Components above null reference:", n_parallel_components)

# ------------------------------------------------------------
# Plot observed and null eigenvalues
# ------------------------------------------------------------

n_scree_components = min(30, pca.n_components_)

component_numbers = np.arange(1, n_scree_components + 1)

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    component_numbers,
    explained_variance[:n_scree_components],
    marker="o",
    label="Observed eigenvalues",
)

ax.plot(
    component_numbers,
    null_mean[:n_scree_components],
    linestyle="--",
    label="Mean null eigenvalues",
)

ax.plot(
    component_numbers,
    null_upper[:n_scree_components],
    linestyle=":",
    label=f"{NULL_PERCENTILE}th percentile null eigenvalues",
)

ax.axvline(
    n_parallel_components,
    linestyle="--",
    alpha=0.7,
    label=f"Parallel analysis: {n_parallel_components} components",
)

ax.set_xlabel("Principal component")
ax.set_ylabel("Eigenvalue")
ax.set_title("PCA Scree Plot with Null Reference")
ax.set_xticks(component_numbers)
ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(
    f"{PLOT_PATH}/01_pca_null_scree_plot.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ============================================================
# 5. VISUALIZE PRINCIPAL COMPONENTS
# ============================================================

n_components_to_show = min(6, pca.n_components_)

fig, axes = plt.subplots(
    2,
    3,
    figsize=(13, 8),
)

axes = axes.flatten()

for i in range(n_components_to_show):

    axes[i].plot(pca.components_[i])

    axes[i].set_title(
        f"Principal Component {i + 1}"
    )

    axes[i].set_xlabel("ECG sample")
    axes[i].set_ylabel("Loading")
    axes[i].grid(alpha=0.3)

for i in range(n_components_to_show, len(axes)):
    axes[i].set_visible(False)

fig.suptitle("PCA Principal Component Loadings")

plt.tight_layout()
plt.savefig(
    f"{PLOT_PATH}/03_pca_component_loadings.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ============================================================
# 6. RECONSTRUCT SIGNALS USING SELECTED COMPONENTS
# ============================================================

def reconstruct_signals(X, pca, n_components):

    projected = pca.transform(X)[:, :n_components]

    reconstructed = pca.inverse_transform(
        np.pad(
            projected,
            (
                (0, 0),
                (0, pca.n_components_ - n_components),
            ),
        )
    )

    return reconstructed


X_train_reconstructed_normal = reconstruct_signals(
    X_train_normal,
    pca,
    N_RELEVANT_COMPONENTS,
)

X_test_reconstructed_normal = reconstruct_signals(
    X_test_normal,
    pca,
    N_RELEVANT_COMPONENTS,
)

X_test_reconstructed_abnormal = reconstruct_signals(
    X_test_abnormal,
    pca,
    N_RELEVANT_COMPONENTS,
)


# ============================================================
# 7. VISUALIZE ORIGINAL AND RECONSTRUCTED SIGNALS
# ============================================================

n_shown = min(
    N_SHOWN_COMPONENTS,
    len(X_train_normal),
    len(X_test_normal),
    len(X_test_abnormal),
)

fig, axes = plt.subplots(
    n_shown,
    3,
    figsize=(15, 2.8 * n_shown),
    sharex=True,
)

if n_shown == 1:
    axes = axes.reshape(1, -1)

for i in range(n_shown):

    # Training normal
    axes[i, 0].plot(
        X_train_normal[i],
        label="Original",
    )

    axes[i, 0].plot(
        X_train_reconstructed_normal[i],
        linestyle="--",
        label="Reconstructed",
    )

    axes[i, 0].set_title(f"Training normal {i + 1}")

    # Test normal
    axes[i, 1].plot(
        X_test_normal[i],
        label="Original",
    )

    axes[i, 1].plot(
        X_test_reconstructed_normal[i],
        linestyle="--",
        label="Reconstructed",
    )

    axes[i, 1].set_title(f"Test normal {i + 1}")

    # Test abnormal
    axes[i, 2].plot(
        X_test_abnormal[i],
        label="Original",
    )

    axes[i, 2].plot(
        X_test_reconstructed_abnormal[i],
        linestyle="--",
        label="Reconstructed",
    )

    axes[i, 2].set_title(f"Test abnormal {i + 1}")

    for ax in axes[i]:
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

for ax in axes[-1]:
    ax.set_xlabel("ECG sample")

fig.suptitle(
    f"ECG Reconstruction Using {N_RELEVANT_COMPONENTS} PCA Components"
)

plt.tight_layout()
plt.savefig(
    f"{PLOT_PATH}/04_pca_signal_reconstructions.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ============================================================
# 8. CALCULATE RECONSTRUCTION ERRORS
# ============================================================

normal_training_errors = np.mean(
    (X_train_normal - X_train_reconstructed_normal) ** 2,
    axis=1,
)

normal_test_errors = np.mean(
    (X_test_normal - X_test_reconstructed_normal) ** 2,
    axis=1,
)

abnormal_test_errors = np.mean(
    (X_test_abnormal - X_test_reconstructed_abnormal) ** 2,
    axis=1,
)

threshold = np.percentile(
    normal_training_errors,
    THRESHOLD_QUANTILE,
)

print("\nRECONSTRUCTION ERROR SUMMARY")
print(f"Training normal mean: {normal_training_errors.mean():.6f}")
print(f"Test normal mean: {normal_test_errors.mean():.6f}")
print(f"Test abnormal mean: {abnormal_test_errors.mean():.6f}")
print(f"Selected threshold: {threshold:.6f}")


# ============================================================
# 9. VISUALIZE RECONSTRUCTION ERROR DISTRIBUTIONS
# ============================================================

threshold_99 = np.percentile(normal_training_errors, 99)

fig, ax = plt.subplots(figsize=(11, 6))

ax.hist(
    normal_training_errors,
    bins=50,
    alpha=0.5,
    density=True,
    label="Normal training",
)

ax.hist(
    normal_test_errors,
    bins=50,
    alpha=0.5,
    density=True,
    label="Normal test",
)

ax.hist(
    abnormal_test_errors,
    bins=50,
    alpha=0.5,
    density=True,
    label="Abnormal test",
)

ax.axvline(
    threshold,
    linestyle="--",
    label=f"{THRESHOLD_QUANTILE}th percentile threshold",
)

ax.axvline(
    threshold_99,
    linestyle=":",
    label="99th percentile threshold",
)

ax.set_xlabel("Reconstruction error (MSE)")
ax.set_ylabel("Density")
ax.set_title("PCA Reconstruction Error Distributions")
ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(
    f"{PLOT_PATH}/05_pca_reconstruction_error_distributions.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ============================================================
# 10. FINAL CLASSIFICATION AND EVALUATION
# ============================================================

y_true = np.concatenate([
    np.zeros(len(normal_test_errors)),
    np.ones(len(abnormal_test_errors)),
]).astype(int)

all_errors = np.concatenate([
    normal_test_errors,
    abnormal_test_errors,
])

y_pred = (all_errors > threshold).astype(int)

TN, FP, FN, TP = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1],
).ravel()

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0,
)

specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0,
)

roc_auc = roc_auc_score(
    y_true,
    all_errors,
)

print("\nFINAL EVALUATION")
print(f"Threshold:    {threshold:.6f}")
print(f"TN: {TN} | FP: {FP} | FN: {FN} | TP: {TP}")

print("\nEvaluation Metrics:")
print(f"Accuracy:     {accuracy:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Recall:       {recall:.4f}")
print(f"Specificity:  {specificity:.4f}")
print(f"F1-score:     {f1:.4f}")
print(f"ROC-AUC:      {roc_auc:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Abnormal"],
        zero_division=0,
    )
)


# ============================================================
# 11. VISUALIZE MISCLASSIFIED SIGNALS
# ============================================================

false_positives = np.where(
    (y_true == 0) & (y_pred == 1)
)[0]

false_negatives = np.where(
    (y_true == 1) & (y_pred == 0)
)[0]

n_reconstructions = N_RECONSTRUCTIONS

fig, axes = plt.subplots(
    2,
    n_reconstructions,
    figsize=(15, 7),
    sharey=True,
)

for i in range(n_reconstructions):

    # False positives
    if i < len(false_positives):

        idx = false_positives[i]

        axes[0, i].plot(
            X_test_normal[idx],
            label="Original",
        )

        axes[0, i].plot(
            X_test_reconstructed_normal[idx],
            linestyle="--",
            label="Reconstructed",
        )

        axes[0, i].set_title(
            f"False Positive\nMSE={normal_test_errors[idx]:.4f}"
        )

    else:
        axes[0, i].set_visible(False)

    # False negatives
    if i < len(false_negatives):

        idx = false_negatives[i] - len(normal_test_errors)

        axes[1, i].plot(
            X_test_abnormal[idx],
            label="Original",
        )

        axes[1, i].plot(
            X_test_reconstructed_abnormal[idx],
            linestyle="--",
            label="Reconstructed",
        )

        axes[1, i].set_title(
            f"False Negative\nMSE={abnormal_test_errors[idx]:.4f}"
        )

    else:
        axes[1, i].set_visible(False)

    for ax in axes[:, i]:

        if ax.get_visible():
            ax.set_xlabel("ECG sample")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

axes[0, 0].set_ylabel("False positives\nAmplitude")
axes[1, 0].set_ylabel("False negatives\nAmplitude")

fig.suptitle(
    f"PCA Misclassified Signals (Threshold = {threshold:.4f})"
)

plt.tight_layout()
plt.savefig(
    f"{PLOT_PATH}/06_pca_misclassified_signals.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ============================================================
# 12. FINISH
# ============================================================

print("\nAll plots saved successfully.")

print(f"Plot directory: {PLOT_PATH}/")

print("\nGenerated plots:")
for filename in sorted(os.listdir(PLOT_PATH)):
    if filename.endswith(".png"):
        print(filename)
