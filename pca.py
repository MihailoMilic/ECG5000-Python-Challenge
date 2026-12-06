
# ============================================================
# pca.py
# ============================================================

import numpy as np

from sklearn.decomposition import PCA


# ============================================================
# 1. PCA MODEL
# ============================================================

def train_pca(
    X_train,
    n_components,
):

    model = PCA(
        n_components=n_components,
        svd_solver="full",
    )

    model.fit(X_train)

    return model


# ============================================================
# 2. ANOMALY SCORE CALCULATION
# ============================================================

def calculate_anomaly_scores(
    model,
    X,
):

    # --------------------------------------------------------
    # 2.1 Transform and reconstruct observations
    # --------------------------------------------------------

    X_transformed = model.transform(X)

    X_reconstructed = model.inverse_transform(
        X_transformed
    )

    # --------------------------------------------------------
    # 2.2 Calculate reconstruction errors
    # --------------------------------------------------------

    reconstruction_errors = np.mean(
        (X - X_reconstructed) ** 2,
        axis=1,
    )

    return reconstruction_errors, X_reconstructed


# ============================================================
# 3. TRAIN AND EVALUATE PCA
# ============================================================

def train_and_evaluate_pca(
    X_train=None,
    X_val_normal=None,
    X_val=None,
    config=None,
    model=None,
    X_test=None,
    predict_only=False,
):

    # --------------------------------------------------------
    # 3.1 Prediction-only mode
    # --------------------------------------------------------

    if predict_only:

        anomaly_scores, reconstructed = calculate_anomaly_scores(
            model=model,
            X=X_test,
        )

        return {
            "anomaly_scores": anomaly_scores,
            "reconstructed": reconstructed,
        }


    # --------------------------------------------------------
    # 3.2 Train PCA using normal observations only
    # --------------------------------------------------------

    model = train_pca(
        X_train=X_train,
        n_components=config["n_components"],
    )

    # --------------------------------------------------------
    # 3.3 Calculate validation anomaly scores (if provided)
    # --------------------------------------------------------

    if X_val is not None:

        anomaly_scores = calculate_anomaly_scores(
            model=model,
            X=X_val,
        )

    else:
        anomaly_scores = None

    if X_val_normal is not None:

        normal_val_scores = calculate_anomaly_scores(
            model=model,
            X=X_val_normal,
        )

    else:
        normal_val_scores = None

    # --------------------------------------------------------
    # 3.4 Return results
    # --------------------------------------------------------

    return {
        "model": model,
        "anomaly_scores": anomaly_scores,
        "normal_val_scores": normal_val_scores,
    }