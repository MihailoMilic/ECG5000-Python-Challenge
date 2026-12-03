
# ============================================================
# config.py
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 2. Configuration
# ============================================================

DATA_DIR = Path(__file__).resolve().parent / "ECG5000"

TRAIN_FILE = DATA_DIR / "ECG5000_TRAIN.txt"
TEST_FILE = DATA_DIR / "ECG5000_TEST.txt"

N_FEATURES = 140
NORMAL_CLASS = 1


# ============================================================
# 3. Load Dataset
# ============================================================

def load_ecg_file(file_path):
    """Load an ECG5000 file into a DataFrame."""

    data = np.loadtxt(file_path)

    column_names = (
        ["class"]
        + [f"value_{i}" for i in range(1, N_FEATURES + 1)]
    )

    dataframe = pd.DataFrame(data, columns=column_names)

    dataframe["class"] = dataframe["class"].astype(int)

    dataframe["binary_label"] = (
        dataframe["class"] != NORMAL_CLASS
    ).astype(int)

    return dataframe


# ============================================================
# 4. Prepare Features and Labels
# ============================================================

def prepare_data(dataframe):
    """Separate signal values, binary labels, and original classes."""

    X = dataframe.drop(
        columns=["class", "binary_label"]
    ).to_numpy(dtype=np.float32)

    y = dataframe["binary_label"].to_numpy(dtype=int)

    original_class = dataframe["class"].to_numpy(dtype=int)

    return X, y, original_class


# ============================================================
# 5. Load and Split ECG5000
# ============================================================

def load_data():
    """Load ECG5000 and separate normal and abnormal observations."""

    train_dataframe = load_ecg_file(TRAIN_FILE)
    test_dataframe = load_ecg_file(TEST_FILE)

    X_train, y_train, original_class_train = prepare_data(train_dataframe)
    X_test, y_test, original_class_test = prepare_data(test_dataframe)

    # Preserve original row indices
    train_indices = train_dataframe.index.to_numpy()
    test_indices = test_dataframe.index.to_numpy()

    # Separate normal and abnormal training observations
    X_train_normal = X_train[y_train == 0]
    X_train_abnormal = X_train[y_train == 1]

    # Separate normal and abnormal test observations
    X_test_normal = X_test[y_test == 0]
    X_test_abnormal = X_test[y_test == 1]

    return {
        "X_train": X_train,
        "X_train_normal": X_train_normal,
        "X_train_abnormal": X_train_abnormal,
        "X_test_normal": X_test_normal,
        "X_test_abnormal": X_test_abnormal,
        "y_train": y_train,
        "y_test": y_test,
        "original_class_train": original_class_train,
        "original_class_test": original_class_test,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }
