
# ============================================================
# data_loader.py
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

DATA_DIR = Path(__file__).resolve().parent / "ECG5000"

TRAIN_FILE = DATA_DIR / "ECG5000_TRAIN.txt"
TEST_FILE = DATA_DIR / "ECG5000_TEST.txt"

N_FEATURES = 140
NORMAL_CLASS = 1


# ============================================================
# 2. Load Dataset
# ============================================================

def load_ecg_file(file_path):

    data = np.loadtxt(file_path)

    column_names = (
        ["class"]
        + [f"value_{i}" for i in range(1, N_FEATURES + 1)]
    )

    df = pd.DataFrame(data, columns=column_names)

    df["class"] = df["class"].astype(int)

    df["binary_label"] = (
        df["class"] != NORMAL_CLASS
    ).astype(int)

    return df


# ============================================================
# 3. Prepare Features and Labels
# ============================================================

def prepare_data(df):

    X = df.drop(
        columns=["class", "binary_label"]
    ).to_numpy(dtype=np.float32)

    y = df["binary_label"].to_numpy(dtype=int)

    original_class = df["class"].to_numpy(dtype=int)

    return X, y, original_class


# ============================================================
# 4. Load and Split ECG5000
# ============================================================

def load_data():

    train_df = load_ecg_file(TRAIN_FILE)
    test_df = load_ecg_file(TEST_FILE)

    X_train, y_train, original_class_train = prepare_data(train_df)
    X_test, y_test, original_class_test = prepare_data(test_df)

    train_indices = train_df.index.to_numpy()
    test_indices = test_df.index.to_numpy()

    X_train_normal = X_train[y_train == 0]
    X_train_abnormal = X_train[y_train == 1]

    X_test_normal = X_test[y_test == 0]
    X_test_abnormal = X_test[y_test == 1]

    return {
        "X_train": X_train,
        "X_train_normal": X_train_normal,
        "X_train_abnormal": X_train_abnormal,
        "X_test": X_test,
        "X_test_normal": X_test_normal,
        "X_test_abnormal": X_test_abnormal,
        "y_train": y_train,
        "y_test": y_test,
        "original_class_train": original_class_train,
        "original_class_test": original_class_test,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }