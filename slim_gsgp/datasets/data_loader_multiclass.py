# MIT License
#
# Copyright (c) 2024 DALabNOVA
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os

import pandas as pd
import torch

DATA_DIR = os.path.join(os.path.dirname(__file__), "data_multiclass")

# name -> expected number of classes (K)
DATASETS = {
    "contraceptive_method": 3,
    "students_dropout": 3,
    "connect_4": 3,
    "vehicle": 4,
    "sleep": 5,
    "page_blocks": 5,
    "wine_quality_white": 7,
    "yeast": 9,
    "movement_libras": 15,
    "krkopt": 18,
}


def _load(name, X_y=True):
    path = os.path.join(DATA_DIR, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run scripts/prepare_datasets.py first."
        )
    df = pd.read_csv(path)
    if X_y:
        return (
            torch.from_numpy(df.values[:, :-1].astype("float32")),
            torch.from_numpy(df.values[:, -1].astype("int64")),
        )
    return df


def load_dataset(name, X_y=True):
    """Generic loader for any data set in DATASETS."""
    if name not in DATASETS:
        raise ValueError(f"Unknown data set '{name}'. Available: {list(DATASETS)}")
    return _load(name, X_y)


def load_contraceptive(X_y=True):
    """
    Loads and returns the Contraceptive Method Choice data set (classification, K=3).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/contraceptive.csv
    """
    return _load("contraceptive", X_y)


def load_students_dropout(X_y=True):
    """
    Loads and returns the Predict Students' Dropout and Academic Success data set
    (classification, K=3: Dropout / Enrolled / Graduate).
    Source: UCI ML Repository (id=697).
    The file is located in slim_gsgp/datasets/data_multiclass/students_dropout.csv
    """
    return _load("students_dropout", X_y)


def load_connect_4(X_y=True):
    """
    Loads and returns the Connect-4 data set (classification, K=3).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/connect_4.csv
    """
    return _load("connect_4", X_y)


def load_vehicle(X_y=True):
    """
    Loads and returns the Vehicle Silhouettes data set (classification, K=4).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/vehicle.csv
    """
    return _load("vehicle", X_y)


def load_sleep(X_y=True):
    """
    Loads and returns the Sleep data set (classification, K=5).
    Source: PMLB.
    The file is located in slim_gsgp/datasets/data_multiclass/sleep.csv
    """
    return _load("sleep", X_y)


def load_page_blocks(X_y=True):
    """
    Loads and returns the Page Blocks data set (classification, K=5).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/page_blocks.csv
    """
    return _load("page_blocks", X_y)


def load_wine_quality_white(X_y=True):
    """
    Loads and returns the Wine Quality (white) data set (classification).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/wine_quality_white.csv
    """
    return _load("wine_quality_white", X_y)


def load_yeast(X_y=True):
    """
    Loads and returns the Yeast data set (classification).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/yeast.csv
    """
    return _load("yeast", X_y)


def load_movement_libras(X_y=True):
    """
    Loads and returns the Libras Movement data set (classification, K=15).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/movement_libras.csv
    """
    return _load("movement_libras", X_y)


def load_krkopt(X_y=True):
    """
    Loads and returns the Chess (King-Rook vs. King) data set (classification, K=18).
    Source: PMLB (originally UCI ML Repository).
    The file is located in slim_gsgp/datasets/data_multiclass/krkopt.csv
    """
    return _load("krkopt", X_y)


if __name__ == "__main__":
    # Sanity check: number of classes per data set
    for name, k in DATASETS.items():
        X, y = load_dataset(name)
        n_classes = len(torch.unique(y))
        flag = "" if n_classes == k else f"  <- expected {k}"
        print(f"{name:20s} n={X.shape[0]:6d}  p={X.shape[1]:3d}  K={n_classes}{flag}")