# ECG5000 Anomaly Detection

## Project Overview

This project focuses on detecting abnormal heartbeats in the ECG5000 dataset using 3 different reconstruction-based approaches: **PCA reconstruction**, **MLP Autoencoder**, and **1D Convolutional Autoencoder**.

The goal is to compare these models and identify the best-performing configurations through cross-validation, followed by a final evaluation on an independent test set.

The project is organized into separate modules to keep data preparation, model training, hyperparameter selection, and final evaluation independent and easy to manage.

## Project Structure

### `config.py`
Contains the project's constants and the different hyperparameter configurations for each model.

### `load_data.py`
The main function handles data loading, preprocessing, and splitting. Calling this makes it easy to access the relevant parts of the dataset, without duplicating loading and preparation code.

### `explore_dataset.ipynb`
A Jupiter notebook containing the initial exploratory analysis of the data.

### `cross_validation.py`
Responsible for hyperparameter and threshold selection for each model.

- Performs stratified K-fold cross-validation.
- Calls the corresponding model-specific functions to train and validate each hyperparameter configuration on every fold.
- Evaluates each configuration using multiple anomaly detection thresholds.
- Compares the results across folds to identify the best hyperparameters and threshold for each model.
- Accounts for the difference in class proportion between the validation folds and the testing data by using sample weights when calculating validation metrics.

Each model-specific cross-validation function call returns its best configuration, including both the selected hyperparameters and threshold.

### `final_evaluation.py`
The main entry point of the project. Running this file executes the complete pipeline.

1. Loads and prepares the data using function from `load_data.py`.
2. Passes the relevant data to function from `cross_validation.py`, which runs cross-validation for each model and retrieves its best configuration.
4. Retrains each model using its selected hyperparameters on all available normal training observations.
5. Evaluates the trained models on the independent test set.
6. Examines also the results across the 5 original classes (1 normal and 4 abnormal).

Model selection and threshold tuning are completed before the final test evaluation. 

#### Model-specific files: `pca.py`, `mlp.py`, `cnn.py`
For each model, their respective file contains an implementation of the respective reconstruction-based anomaly detection, including model initialization, training, and prediction. Receives the selected hyperparameters from calling. The same main function is called both for training and predicting, with a `predict_only` parameter controlling this question.

### `plots.py`
Contains all plotting functions called in the pipeline.

### `pca_reconstruction.py`
An additional PCA reconstruction analysis and visualization script. Includes explained variance plot and scree plot to help choose sensible set of numbers of components used in reconstruction. Generated plots are saved as PNG files in a dedicated folder instead of displaying them directly on screen.

## Results

The `results/` folder contains detailed model comparison summaries in CSV format.

These files provide a structured overview of all experiments and their evaluation results, making it easier to compare the different models and configurations. In general, all 3 approaches follow the same general evaluation pipeline, allowing for a consistent comparison of their anomaly detection performance.

## How to Run
```bash
pip install -r requirements.txt
```
To see the findings of the initial exploratory analysis of the data, run all cells of `explore_dataset.ipynb`.

To execute the complete pipeline, run:

```bash
python final_evaluation.py
```

This will automatically load the data, perform cross-validation and model selection, retrain the models using the selected configurations, and evaluate their performance on the test set.

For the additional PCA reconstruction visualizations, run:

```bash
python pca_reconstruction_trial.py
```
