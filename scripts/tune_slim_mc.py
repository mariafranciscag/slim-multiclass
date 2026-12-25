"""
Tune multiclass SLIM-GSGP: find one compact configuration to be used on all data sets.

    python scripts/tune_slim_mc.py              # full grid; can be stopped (Ctrl+C) and resumed
    python scripts/tune_slim_mc.py --quick      # a few short runs, to check that everything works
    python scripts/tune_slim_mc.py --summary    # only summarise the results obtained so far

Every run uses a stratified 70/30 train/validation split, and features are standardised with
statistics of the training part only. Seeds start at 1000, so they never coincide with the seeds of
the final experiments (0-29). Results are appended to results/tuning_slim_mc.csv after every run.

Selection rule (fixed before looking at the results): among the configurations whose mean macro-F1
gap is within TOLERANCE of the best one, choose the one with the fewest nodes. The gap is measured,
per data set, to the best configuration on that data set.
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TUNING_DATASETS = ["contraceptive_method", "students_dropout", "vehicle", "yeast"]
SEEDS = list(range(1000, 1005))
GRID = {
    "ms_upper": [1, 3, 10],
    "p_inflate": [0.2, 0.35, 0.5],
    "tournament_size": [2, 5],
    "mask_mode": ["one_hot", "bernoulli"],
    "slim_version": ["SLIM+SIG1", "SLIM+ABS"],
    "init_depth": [3],
    "n_iter": [500],
}
TREE_LEAVES = [4, 8, 16, 32, 64, 128]  # small decision trees: a tree with L leaves has 2L-1 nodes
TOLERANCE = 0.02


def run_one(dataset, seed, method, params):
    """Train one model and return one row of results (macro-F1 on the validation split)."""
    import warnings
    warnings.filterwarnings("ignore")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import torch
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from slim_gsgp.datasets.data_loader_multiclass import DATASETS, load_dataset
    from slim_gsgp.main_slim_mc import slim_mc
    torch.set_num_threads(1)

    X, y = load_dataset(dataset)
    X_tr, X_val, y_tr, y_val = train_test_split(X.numpy(), y.numpy(), test_size=0.3, stratify=y.numpy(),
                                                random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_val = scaler.transform(X_tr), scaler.transform(X_val)

    start, f1, nodes, error = time.time(), np.nan, np.nan, ""
    try:
        if method == "SLIM":
            model = slim_mc(X_tr, y_tr, n_classes=DATASETS[dataset], seed=seed, test_elite=False,
                            dataset_name=dataset, **params)
            pred = model.predict(torch.as_tensor(X_val, dtype=torch.float32))
            nodes = int(model.nodes_count)
        else:
            if method == "DT":
                model = DecisionTreeClassifier(random_state=seed, **params)
            elif method == "RF":
                model = RandomForestClassifier(random_state=seed)
            else:
                model = DummyClassifier(strategy="stratified", random_state=seed)
            pred = model.fit(X_tr, y_tr).predict(X_val)
            if method == "DT":
                nodes = model.tree_.node_count
        f1 = f1_score(y_val, pred, average="macro")
    except Exception as e:  # keep the other runs going
        error = f"{type(e).__name__}: {e}"
    return {"dataset": dataset, "seed": seed, "method": method, "config": config_name(params),
            "macro_f1": f1, "nodes": nodes, "seconds": round(time.time() - start, 1), "error": error}


def config_name(params):
    return " ".join(f"{k}={v}" for k, v in params.items()) or "default"


def summarise(path):
    df = pd.read_csv(path)
    failed = df["macro_f1"].isna()
    if failed.any():
        print(f"\n{failed.sum()} failed runs, for example: {df.loc[failed, 'error'].iloc[0]}")
    df = df[~failed]
    mean = df.groupby(["method", "config", "dataset"])[["macro_f1", "nodes"]].mean().reset_index()
    slim = mean[mean["method"] == "SLIM"]
    if slim.empty:
        print("No SLIM results yet.")
        return
    f1 = slim.pivot(index="config", columns="dataset", values="macro_f1").dropna()
    nodes = slim.pivot(index="config", columns="dataset", values="nodes").loc[f1.index]
    if f1.empty:
        print("No configuration has results on all data sets yet.")
        return
    table = pd.DataFrame({"mean_f1": f1.mean(axis=1), "mean_gap": (f1.max() - f1).mean(axis=1),
                          "nodes": np.exp(np.log(nodes).mean(axis=1))})  # geometric mean
    eligible = table[table["mean_gap"] <= table["mean_gap"].min() + TOLERANCE]
    chosen = eligible["nodes"].idxmin()

    print(f"\nTop 10 of {len(table)} configurations by macro-F1 (nodes: geometric mean over data sets)")
    print(table.sort_values("mean_gap").head(10).round(3).to_string())
    print(f"\nCHOSEN: {chosen}\n")

    rows = []
    trees = mean[mean["method"] == "DT"]
    for d in f1.columns:
        row = {"dataset": d, "SLIM_f1": f1.loc[chosen, d], "SLIM_nodes": nodes.loc[chosen, d]}
        t = trees[(trees["dataset"] == d) & (trees["nodes"] <= row["SLIM_nodes"])]
        if len(t):  # largest tree that is not larger than the SLIM model
            t = t.loc[t["nodes"].idxmax()]
            row.update(DT_f1=t["macro_f1"], DT_nodes=t["nodes"])
        for m in ("RF", "dummy"):
            v = mean[(mean["method"] == m) & (mean["dataset"] == d)]["macro_f1"]
            row[f"{m}_f1"] = v.iloc[0] if len(v) else np.nan
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel processes")
    parser.add_argument("--quick", action="store_true", help="a few short runs, to check that everything works")
    parser.add_argument("--summary", action="store_true", help="only summarise the existing results")
    args = parser.parse_args()

    path = os.path.join(ROOT, "results", "tuning_slim_mc_quick.csv" if args.quick else "tuning_slim_mc.csv")
    if args.summary:
        if not os.path.exists(path):
            sys.exit(f"No results yet: {path}")
        summarise(path)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)

    grid, seeds = GRID, SEEDS
    if args.quick:
        grid, seeds = {**{k: v[:1] for k, v in GRID.items()}, "ms_upper": [1, 10], "n_iter": [10]}, SEEDS[:1]
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    methods = [("dummy", {}), ("RF", {})] + [("DT", {"max_leaf_nodes": n}) for n in TREE_LEAVES]
    methods += [("SLIM", c) for c in configs]
    # seeds in the outer loop: if stopped early, the finished seeds cover every configuration
    tasks = [(d, s, m, p) for s in seeds for m, p in methods for d in TUNING_DATASETS]

    done = set()
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[old["macro_f1"].notna()]  # failed runs are repeated
        old.to_csv(path, index=False)
        done = set(zip(old["dataset"], old["seed"], old["method"], old["config"]))
    tasks = [t for t in tasks if (t[0], t[1], t[2], config_name(t[3])) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} already done), {args.jobs} in parallel. Results: {path}", flush=True)

    start = time.time()
    results = Parallel(n_jobs=args.jobs, return_as="generator_unordered")(delayed(run_one)(*t) for t in tasks)
    try:
        for i, row in enumerate(results, 1):
            pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not os.path.exists(path))
            if i % 20 == 0 or i == len(tasks):
                elapsed = (time.time() - start) / 60
                print(f"{i}/{len(tasks)} done, {elapsed:.0f} min elapsed, "
                      f"~{elapsed / i * (len(tasks) - i):.0f} min left", flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to resume.")
        os._exit(1)
    summarise(path)


if __name__ == "__main__":
    main()
