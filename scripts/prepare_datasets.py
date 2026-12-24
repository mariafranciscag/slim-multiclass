"""
Generate the multiclass benchmark data sets read by slim_gsgp/datasets/data_loader_multiclass.py.

Run once, from anywhere inside the environment of the project:
    pip install ucimlrepo
    python scripts/prepare_datasets.py                  # all data sets
    python scripts/prepare_datasets.py vehicle yeast    # only some of them

Each data set is written to slim_gsgp/datasets/data_multiclass/<name>.csv, with the target as
the last column, encoded as integers 0..K-1. Features are NOT scaled: scaling must be fitted on the
training split of each run.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slim_gsgp.datasets.data_loader_multiclass import DATA_DIR, DATASETS  # noqa: E402

# PMLB files are read directly from its repository, pinned to one commit for reproducibility
PMLB_COMMIT = "7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68"
PMLB_URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/{commit}/datasets/{name}/{name}.tsv.gz"

# ---- preprocessing decisions (report them in the experimental settings) ----
DROP_DUPLICATES = True  # drop exact duplicate rows (same features and same target)
MERGE_CLASSES = {}      # original labels, e.g. {"wine_quality_white": {9: 8}} gives K=6


def fetch(name):
    """Download a data set and return it with the target as the last column, named 'target'."""
    if name == "students_dropout":
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=697).data
        X, y = data.features, data.targets.iloc[:, 0]
    else:
        df = pd.read_csv(PMLB_URL.format(commit=PMLB_COMMIT, name=name), sep="\t", compression="gzip")
        X, y = df.drop(columns="target"), df["target"]
    return X.assign(target=y)


def prepare(name):
    """Clean one data set, validate it, and write it to DATA_DIR."""
    df = fetch(name)
    n_raw = len(df)
    if name in MERGE_CLASSES:
        df["target"] = df["target"].replace(MERGE_CLASSES[name])
    if DROP_DUPLICATES:
        df = df.drop_duplicates().reset_index(drop=True)

    codes, labels = pd.factorize(df["target"], sort=True)
    df["target"] = codes

    if df.isna().any().any() or (codes < 0).any():
        raise ValueError(f"{name}: missing values found")
    if not all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes):
        raise ValueError(f"{name}: non-numeric features found")
    if len(labels) != DATASETS[name]:
        raise ValueError(f"{name}: found K={len(labels)}, but DATASETS expects K={DATASETS[name]}")

    df.to_csv(os.path.join(DATA_DIR, f"{name}.csv"), index=False)
    print(f"{name:20s} n={len(df):6d} (raw {n_raw:6d})  p={df.shape[1] - 1:3d}  K={len(labels):2d}  "
          f"smallest class={df['target'].value_counts().min():5d}  labels={labels.tolist()}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        sys.exit(f"Unknown data sets: {unknown}. Available: {list(DATASETS)}")
    os.makedirs(DATA_DIR, exist_ok=True)
    failed = []
    for name in names:
        try:
            prepare(name)
        except Exception as e:  # keep going, so that one failed download does not stop the others
            failed.append(name)
            print(f"{name:20s} FAILED: {type(e).__name__}: {e}")
    if failed:
        sys.exit(f"\nNot generated: {failed}")
