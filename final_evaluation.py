
# ============================================================
# final_evaluation.py
# ============================================================

import numpy as np
import pandas as pd

from config import (
    N_RECONSTRUCTIONS,
    TEST_RESULTS_PATH, 
    PLOTTED_THRESHOLD_QUANTILES,
    SELECTION_METRIC,
)
from data_loader import load_data

from cross_validation import (
    MODEL_FUNCTIONS,
    calculate_metrics,
    main as run_cross_validation,
)
from plots import (
    plot_per_class_comparison, 
    plot_error_distributions,
    plot_parameters_vs_performance,
    plot_abnormal_reconstructions,
)


# ============================================================
# 1. PER-CLASS EVALUATION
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
# 2. COUNT TRAINABLE PARAMETERS
# ============================================================

def count_trainable_parameters(model):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ============================================================
# 3. EVALUATE ALL MODELS
# ============================================================

def evaluate_all_models(
    X_train_normal,
    X_test,
    y_test,
    original_class_test,
    best_configs,
    oof_normal_scores,
):

    final_results = {}
    model_parameters = {}
    trained_models = {}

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
        trained_models[model_name] = model
        
        
        if model_name == "PCA":
            # Principal components plus the mean of the training beats
            model_parameters[model_name] = model.components_.size + model.mean_.size
        else:
            model_parameters[model_name] = count_trainable_parameters(model)

        # ----------------------------------------------------
        # 3.3 Calculate test anomaly scores
        # ----------------------------------------------------

        test_output = model_function(
            model=model,
            X_test=X_test,
            predict_only=True,
        )

        test_scores = test_output["anomaly_scores"]
        
        plot_error_distributions(
            model_name=model_name,
            normal_validation_errors=oof_normal_scores[model_name],
            normal_test_errors=test_scores[y_test == 0],
            abnormal_test_errors=test_scores[y_test == 1],
            threshold_quantiles=PLOTTED_THRESHOLD_QUANTILES,
            selected_quantile=best_config["threshold_quantile"],
        )

        # ----------------------------------------------------
        # 3.4 Evaluate selected threshold
        # ----------------------------------------------------

        # Threshold fixed in cross-validation (quantile of out-of-fold
        # normal errors), not recomputed on the final model's own
        # training errors.
        quantile = best_config["threshold_quantile"]

        threshold = best_config["threshold"]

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
                "config": {
                    key: value
                    for key, value in best_config.items()
                    if key not in ("threshold", "threshold_quantile")
                },
                **metrics,
                "class_metrics": class_metrics,
            }
        }

        print(f"\nSelected threshold quantile: {quantile}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    return final_results, model_parameters, trained_models


# ============================================================
# 4. CREATE FINAL COMPARISON TABLE
# ============================================================

def create_comparison_table(final_results):

    rows = []

    for model_name, thresholds in final_results.items():

        for quantile, results in thresholds.items():

            rows.append({
                "model": model_name,
                "config": results["config"],
                "threshold_quantile": quantile,
                "threshold": results["threshold"],
                "f2": results["f2"],
                "f1": results["f1"],
                "balanced_accuracy": results["balanced_accuracy"],
                "precision": results["precision"],
                "recall": results["recall"],
                "roc_auc": results["roc_auc"],
                "pr_auc": results["pr_auc"],
            })

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        f"{TEST_RESULTS_PATH}/final_model_comparison.csv",
        index=False,
        float_format="%.4f",
    )

    return comparison_df


def create_per_class_comparison(final_results):

    rows = []

    for model_name, thresholds in final_results.items():

        for quantile, results in thresholds.items():

            class_metrics = results["class_metrics"]

            for _, row in class_metrics.iterrows():

                rows.append({
                    "model": model_name,
                    "threshold_quantile": quantile,
                    "config": results["config"],
                    **row.to_dict(),
                })

    comparison_df = pd.DataFrame(rows)

    comparison_df.to_csv(
        f"{TEST_RESULTS_PATH}/final_per_class_comparison.csv",
        index=False,
        float_format="%.4f",
    )
    
    plot_per_class_comparison(comparison_df)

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

    y_train = data["y_train"]

    best_configs, cv_results, oof_normal_scores = run_cross_validation(data)

    X_test = data["X_test"]
    y_test = data["y_test"]

    final_results, model_parameters, trained_models = evaluate_all_models(
        X_train_normal=X_train_normal,
        X_test=X_test,
        y_test=y_test,
        original_class_test=data["original_class_test"],
        best_configs=best_configs,
        oof_normal_scores=oof_normal_scores,
    )

    comparison_df = create_comparison_table(final_results)
    
    plot_parameters_vs_performance(
        model_parameters=model_parameters,
        comparison_df=comparison_df,
        metric=SELECTION_METRIC,
    )
    
    plot_abnormal_reconstructions(
        X_test=X_test,
        original_class_test=data["original_class_test"],
        models=trained_models,
        n_samples=N_RECONSTRUCTIONS,
    )
    
    print("\nFINAL MODEL COMPARISON")
    print(comparison_df.to_string(index=False))
    
    per_class_df = create_per_class_comparison(final_results)

    print("\nFINAL PER-CLASS COMPARISON")
    print(per_class_df.to_string(index=False))