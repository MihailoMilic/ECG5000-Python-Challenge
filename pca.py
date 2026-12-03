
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
    # 2.1 Transform observations into PCA space
    # --------------------------------------------------------

    X_transformed = model.transform(X)

    # --------------------------------------------------------
    # 2.2 Reconstruct observations
    # --------------------------------------------------------

    X_reconstructed = model.inverse_transform(
        X_transformed
    )

    # --------------------------------------------------------
    # 2.3 Calculate reconstruction errors
    # --------------------------------------------------------

    reconstruction_errors = np.mean(
        (X - X_reconstructed) ** 2,
        axis=1,
    )

    return reconstruction_errors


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

        anomaly_scores = calculate_anomaly_scores(
            model=model,
            X=X_test,
        )

        return {
            "anomaly_scores": anomaly_scores,
        }

    # --------------------------------------------------------
    # 3.2 Prepare training data
    # --------------------------------------------------------

    X_train = np.asarray(
        X_train,
        dtype=np.float64,
    )

    if X_val_normal is not None:
        X_val_normal = np.asarray(
            X_val_normal,
            dtype=np.float64,
        )

    # --------------------------------------------------------
    # 3.3 Train PCA using normal observations only
    # --------------------------------------------------------

    model = train_pca(
        X_train=X_train,
        n_components=config["n_components"],
    )

    # --------------------------------------------------------
    # 3.4 Calculate validation anomaly scores (if provided)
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
    # 3.5 Return results
    # --------------------------------------------------------

    return {
        "model": model,
        "anomaly_scores": anomaly_scores,
        "normal_val_scores": normal_val_scores,
    }


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":

    print("PCA module loaded.")