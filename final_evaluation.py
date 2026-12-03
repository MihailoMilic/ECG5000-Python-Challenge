
# ============================================================
# final_evaluation.py
# ============================================================

import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

from data_loader import load_data
from config import (
    RANDOM_SEED,
    THRESHOLD_QUANTILES,
    EXPERIMENTS,
)

from cross_validation import (
    MODEL_FUNCTIONS,
    calculate_metrics,
    main as run_cross_validation,
)


# ============================================================
# 1. FINAL MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_final_model(
    model_name,
    X_train_normal,
    X_test,
    y_test,
    best_config,
):

    model_function = MODEL_FUNCTIONS[model_name]

    # --------------------------------------------------------
    # 1.1 Train model using all normal training observations
    # --------------------------------------------------------

    print(f"\nTraining final {model_name} model...")

    fold_output = model_function(
        X_train=X_train_normal,
        X_val_normal=None,
        X_val=None,
        config=best_config,
    )

    # --------------------------------------------------------
    # 1.2 Obtain reconstruction errors / anomaly scores
    # --------------------------------------------------------

    # The model function should return a fitted model and
    # a function or method for calculating anomaly scores.

    model = fold_output["model"]

    # --------------------------------------------------------
    # 1.3 Determine thresholds using normal validation data
    # --------------------------------------------------------

    # Threshold calibration must use data separate from
    # the observations used to fit the final model.

    raise NotImplementedError(
        "Provide a separate normal calibration dataset and "
        "implement anomaly score calculation for each model."
    )


# ============================================================
# 2. CALCULATE FINAL METRICS
# ============================================================

def calculate_final_metrics(
    y_test,
    anomaly_scores,
    threshold,
):

    y_pred = (anomaly_scores > threshold).astype(int)

    metrics = calculate_metrics(
        y_true=y_test,
        y_pred=y_pred,
        anomaly_scores=anomaly_scores,
    )

    return metrics, y_pred


# ============================================================
# 3. PER-CLASS EVALUATION
# ============================================================

def calculate_per_class_metrics(
    original_class_test,
    y_pred,
    anomaly_scores,
):

    results = []

    for class_label in np.unique(original_class_test):

        mask = original_class_test == class_label

        n_samples = mask.sum()
        n_detected = y_pred[mask].sum()
        n_missed = n_samples - n_detected

        row = {
            "original_class": class_label,
            "samples": n_samples,
            "detected": n_detected,
            "missed": n_missed,
            "mean_anomaly_score": anomaly_scores[mask].mean(),
            "median_anomaly_score": np.median(anomaly_scores[mask]),
        }

        if class_label == 1:
            row["false_positive_rate"] = n_detected / n_samples
            row["recall"] = np.nan

        else:
            row["recall"] = n_detected / n_samples
            row["false_positive_rate"] = np.nan

        results.append(row)

    return pd.DataFrame(results)


# ============================================================
# SAVE PER-CLASS RESULTS
# ============================================================

def create_per_class_comparison(final_results):

    rows = []

    for model_name, thresholds in final_results.items():

        for quantile, results in thresholds.items():

            class_metrics = results["class_metrics"]

            for _, row in class_metrics.iterrows():

                rows.append({
                    "model": model_name,
                    "threshold_quantile": quantile,
                    **row.to_dict(),
                })

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        "final_per_class_comparison.csv",
        index=False,
    )

    return comparison_df


# ============================================================
# 3. EVALUATE ALL MODELS
# ============================================================

def evaluate_all_models(
    X_train_normal,
    X_test,
    y_test,
    original_class_test,
    best_configs,
):

    final_results = {}

    for model_name, best_config in best_configs.items():

        print("\n" + "=" * 65)
        print(f"FINAL EVALUATION: {model_name}")
        print("=" * 65)

        model_function = MODEL_FUNCTIONS[model_name]

        # ----------------------------------------------------
        # 3.1 Train on all normal training observations
        # ----------------------------------------------------

                
        output = model_function(
            X_train=X_train_normal,
            config=best_config,
        )

        model = output["model"]

        # ----------------------------------------------------
        # 3.2 Calculate training-normal anomaly scores
        # ----------------------------------------------------

        train_output = model_function(
            model=model,
            X_test=X_train_normal,
            predict_only=True,
        )

        train_scores = train_output["anomaly_scores"]

        # ----------------------------------------------------
        # 3.3 Calculate test anomaly scores
        # ----------------------------------------------------

        test_output = model_function(
            model=model,
            X_test=X_test,
            predict_only=True,
        )

        test_scores = test_output["anomaly_scores"]

        # ----------------------------------------------------
        # 3.4 Evaluate selected threshold
        # ----------------------------------------------------

        quantile = best_config["threshold_quantile"]

        threshold = np.quantile(
            train_scores,
            quantile,
        )

        y_pred = (test_scores > threshold).astype(int)

        metrics = calculate_metrics(
            y_true=y_test,
            y_pred=y_pred,
            anomaly_scores=test_scores,
        )
        
        class_metrics = calculate_per_class_metrics(
            original_class_test=original_class_test,
            y_pred=y_pred,
            anomaly_scores=test_scores,
        )

        final_results[model_name] = {
            quantile: {
                "threshold": threshold,
                **metrics,
                "class_metrics": class_metrics,
            }
        }

        print(f"\nSelected threshold quantile: {quantile}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    return final_results


# ============================================================
# 4. CREATE FINAL COMPARISON TABLE
# ============================================================

def create_comparison_table(final_results):

    rows = []

    for model_name, thresholds in final_results.items():

        for quantile, results in thresholds.items():

            rows.append({
                "model": model_name,
                "threshold_quantile": quantile,
                "threshold": results["threshold"],
                "f1": results["f1"],
                "balanced_accuracy": results["balanced_accuracy"],
                "precision": results["precision"],
                "recall": results["recall"],
                "roc_auc": results["roc_auc"],
                "pr_auc": results["pr_auc"],
            })

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        "final_model_comparison.csv",
        index=False,
    )

    return comparison_df


# ============================================================
# 5. EXECUTION
# ============================================================

if __name__ == "__main__":

    data = load_data()

    X_train_normal = data["X_train_normal"]
    X_train_abnormal = data["X_train_abnormal"]

    X_test_normal = data["X_test_normal"]
    X_test_abnormal = data["X_test_abnormal"]

    X_train = np.concatenate(
        [X_train_normal, X_train_abnormal],
        axis=0,
    )

    y_train = np.concatenate([
        np.zeros(len(X_train_normal)),
        np.ones(len(X_train_abnormal)),
    ])

    best_configs, cv_results = run_cross_validation(
        X_train=X_train,
        y_train=y_train,
    )

    X_test = np.concatenate(
        [X_test_normal, X_test_abnormal],
        axis=0,
    )

    y_test = np.concatenate([
        np.zeros(len(X_test_normal)),
        np.ones(len(X_test_abnormal)),
    ])

    final_results = evaluate_all_models(
        X_train_normal=X_train_normal,
        X_test=X_test,
        y_test=y_test,
        original_class_test=data["original_class_test"],
        best_configs=best_configs,
    )

    comparison_df = create_comparison_table(final_results)
    
    print("\nFINAL MODEL COMPARISON")
    print(comparison_df.to_string(index=False))
    
    per_class_df = create_per_class_comparison(final_results)

    print("\nFINAL PER-CLASS COMPARISON")
    print(per_class_df.to_string(index=False))