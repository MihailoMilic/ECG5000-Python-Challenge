
# ============================================================
# cross_validation.py
# ============================================================

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score,
    fbeta_score, 
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

from config import (
    RANDOM_SEED,
    N_SPLITS,
    VALIDATION_RESULTS_PATH,
    SELECTION_METRIC,
    THRESHOLD_QUANTILES,
    EXPERIMENTS,
)
from plots import plot_learning_curves

from pca import train_and_evaluate_pca
from mlp_autoencoder import train_and_evaluate_mlp
from cnn_autoencoder import train_and_evaluate_cnn


# ============================================================
# 1. MODEL TRAINING FUNCTIONS
# ============================================================

MODEL_FUNCTIONS = {
    "PCA": train_and_evaluate_pca,
    "MLP": train_and_evaluate_mlp,
    "CNN": train_and_evaluate_cnn,
}


# ============================================================
# 2. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred, anomaly_scores, sample_weight=None):

    metrics = {
        "f2": fbeta_score(
            y_true, y_pred,
            beta=2,
            zero_division=0,
            sample_weight=sample_weight,
        ),
        "f1": f1_score(
            y_true, y_pred,
            zero_division=0,
            sample_weight=sample_weight,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred,
            sample_weight=sample_weight,
        ),
        "precision": precision_score(
            y_true, y_pred,
            zero_division=0,
            sample_weight=sample_weight,
        ),
        "recall": recall_score(
            y_true, y_pred,
            zero_division=0,
            sample_weight=sample_weight,
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(
            y_true, anomaly_scores,
            sample_weight=sample_weight,
        )
        metrics["pr_auc"] = average_precision_score(
            y_true, anomaly_scores,
            sample_weight=sample_weight,
        )
    else:
        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan

    return metrics


# ============================================================
# 3. MEAN HISTORY CALCULATION
# ============================================================

def calculate_mean_history(fold_histories):
    n_epochs = min(len(h["train_loss"]) for h in fold_histories)

    mean_train_loss = np.mean(
        [h["train_loss"][:n_epochs] for h in fold_histories],
        axis=0,
    )

    mean_val_loss = np.mean(
        [h["val_loss"][:n_epochs] for h in fold_histories],
        axis=0,
    )

    return {
        "train_loss": mean_train_loss,
        "val_loss": mean_val_loss,
    }

# ============================================================
# 4. CROSS-VALIDATION FUNCTION
# ============================================================

def run_cross_validation(
    X_train_normal,
    X_train_abnormal,
    y_train,
    model_name,
    model_configs,
):

    results = []
    
    all_fold_histories = {}

    # Out-of-fold reconstruction errors of the normal training beats:
    # every normal beat is in exactly one validation fold, so each gets
    # an error from a model that did not train on it.
    all_oof_normal_scores = {}

    kfold = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    model_function = MODEL_FUNCTIONS[model_name]

    # --------------------------------------------------------
    # 4.1 Iterate through hyperparameter configurations
    # --------------------------------------------------------

    for config_index, config in enumerate(model_configs):

        print("\n" + "=" * 65)
        print(f"Model: {model_name}")
        print(f"Configuration: {config_index + 1}/{len(model_configs)}")
        print("Hyperparameters:", config)
        print("=" * 65)

        fold_results = []
        
        fold_histories = []

        oof_normal_scores = np.full(len(X_train_normal), np.nan)

        # ----------------------------------------------------
        # 4.2 Iterate through folds
        # ----------------------------------------------------

        for fold, (train_idx, val_idx) in enumerate(
            kfold.split(X_train_normal, np.zeros(len(X_train_normal)))
        ):

            print(f"\nFold {fold + 1}/{N_SPLITS}")

            X_fold_train = X_train_normal[train_idx]
            X_fold_val_normal = X_train_normal[val_idx]
            X_fold_val = np.concatenate(
                [X_fold_val_normal, X_train_abnormal],
                axis=0,
            )

            y_fold_val = np.concatenate([
                np.zeros(len(X_fold_val_normal)),
                np.ones(len(X_train_abnormal)),
            ])
            
            # ------------------------------------------------
            # 4.3 Calculate validation sample weights
            # ------------------------------------------------

            train_normal_ratio = np.mean(y_train == 0)
            train_abnormal_ratio = np.mean(y_train == 1)

            val_normal_ratio = np.mean(y_fold_val == 0)
            val_abnormal_ratio = np.mean(y_fold_val == 1)

            sample_weights = np.where(
                y_fold_val == 0,
                train_normal_ratio / val_normal_ratio,
                train_abnormal_ratio / val_abnormal_ratio,
            )

            # ------------------------------------------------
            # 4.4 Train and evaluate model
            # ------------------------------------------------

            fold_output = model_function(
                X_train=X_fold_train,
                X_val_normal=X_fold_val_normal,
                X_val=X_fold_val,
                config=config,
            )
            
            if "training_history" in fold_output:
                fold_histories.append(fold_output["training_history"])

            anomaly_scores, reconstructed = fold_output["anomaly_scores"]
            normal_val_scores, normal_val_reconstructed = fold_output["normal_val_scores"]

            oof_normal_scores[val_idx] = normal_val_scores

            for quantile in THRESHOLD_QUANTILES:

                threshold = np.quantile(normal_val_scores, quantile)

                y_pred = (anomaly_scores > threshold).astype(int)

                metrics = calculate_metrics(
                    y_true=y_fold_val,
                    y_pred=y_pred,
                    anomaly_scores=anomaly_scores,
                    sample_weight=sample_weights,
                )

                fold_results.append({
                    "threshold_quantile": quantile,
                    **metrics,
                })

                print(
                    f"Quantile: {quantile:.2f} | "
                    f"F2: {metrics['f2']:.4f} | "
                    f"F1: {metrics['f1']:.4f} | "
                    f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f} | "
                    f"Precision: {metrics['precision']:.4f} | "
                    f"Recall: {metrics['recall']:.4f}"
                )
                
        if fold_histories:
            all_fold_histories[config_index] = fold_histories

        all_oof_normal_scores[config_index] = oof_normal_scores

        # ----------------------------------------------------
        # 4.5 Aggregate results across folds
        # ----------------------------------------------------

        for quantile in THRESHOLD_QUANTILES:

            quantile_results = [
                fold for fold in fold_results
                if fold["threshold_quantile"] == quantile
            ]

            mean_metrics = {}

            for metric in quantile_results[0]:

                if metric == "threshold_quantile":
                    continue

                values = [fold[metric] for fold in quantile_results]

                mean_metrics[metric] = np.nanmean(values)
                mean_metrics[f"{metric}_std"] = np.nanstd(values)

            result = {
                "model": model_name,
                "config_index": config_index,
                "config": config,
                "threshold_quantile": quantile,
                **mean_metrics,
            }

            results.append(result)

    return pd.DataFrame(results), all_fold_histories, all_oof_normal_scores


# ============================================================
# 5. SELECT BEST HYPERPARAMETERS
# ============================================================

def select_best_config(results_df):

    sorted_results = results_df.sort_values(
        by=SELECTION_METRIC,
        ascending=False,
    )

    best_result = sorted_results.iloc[0]

    return (
        best_result["config"],
        best_result["threshold_quantile"],
        sorted_results,
    )


# ============================================================
# 6. RUN ALL MODELS
# ============================================================

def main(data):

    X_train_normal = data["X_train_normal"]
    X_train_abnormal = data["X_train_abnormal"]
    y_train = data["y_train"]

    all_results = {}

    best_configs = {}
    
    best_histories = {}

    best_oof_normal_scores = {}

    # --------------------------------------------------------
    # 6.1 Run cross-validation for each model
    # --------------------------------------------------------

    for model_name, model_configs in EXPERIMENTS.items():

        results_df, config_histories, config_oof_scores = run_cross_validation(
            X_train_normal=X_train_normal,
            X_train_abnormal=X_train_abnormal,
            y_train=y_train,
            model_name=model_name,
            model_configs=model_configs,
        )

        all_results[model_name] = results_df

        # ----------------------------------------------------
        # 6.2 Select best configuration
        # ----------------------------------------------------

        best_config, best_quantile, sorted_results = select_best_config(results_df)
        
        best_config_index = int(sorted_results.iloc[0]["config_index"])

        if best_config_index in config_histories:
            best_histories[model_name] = config_histories[best_config_index]
            
        if "MLP" in best_histories and "CNN" in best_histories:

            mlp_mean_history = calculate_mean_history(best_histories["MLP"])
            cnn_mean_history = calculate_mean_history(best_histories["CNN"])

            plot_learning_curves(
                mlp_history=mlp_mean_history,
                cnn_history=cnn_mean_history,
            )

        # Neural models: the final retraining on all normals has no
        # validation data for early stopping, so it trains for the mean
        # best epoch of this configuration across the CV folds.
        epoch_setting = {}

        if best_config_index in config_histories:
            fold_best_epochs = [
                history["best_epoch"]
                for history in config_histories[best_config_index]
            ]
            epoch_setting["n_epochs"] = int(round(np.mean(fold_best_epochs)))
            print(f"Best epochs per fold: {fold_best_epochs}")

        # Anomaly threshold: the selected quantile of the out-of-fold
        # errors of normal training beats. Errors of the final model on
        # its own training data are lower than on unseen beats, so a
        # quantile of those would put the threshold too low.
        oof_scores = config_oof_scores[best_config_index]
        best_oof_normal_scores[model_name] = oof_scores

        best_configs[model_name] = {
            **best_config,
            **epoch_setting,
            "threshold": float(np.quantile(oof_scores, best_quantile)),
            "threshold_quantile": best_quantile,
        }

        print("\n" + "=" * 65)
        print(f"BEST CONFIGURATION: {model_name}")
        print("=" * 65)

        print(best_config)

        print(
            f"Mean {SELECTION_METRIC.upper()}: "
            f"{sorted_results.iloc[0][SELECTION_METRIC]:.4f}"
        )

        # ----------------------------------------------------
        # 6.3 Save results
        # ----------------------------------------------------

        sorted_results.to_csv(
            f"{VALIDATION_RESULTS_PATH}/{model_name.lower()}_cv_results.csv",
            index=False,
            float_format="%.4f",
        )

    return best_configs, all_results, best_oof_normal_scores