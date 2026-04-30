import os
import json
import numpy as np
import pandas as pd


def split_dataset(
    processed_dir="data/processed",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42
):
    """
    Reads metadata.csv, assigns train/val/test split to each UID,
    writes split column back into metadata.csv.
    No data files are loaded — splits are UID-based.
    """
    np.random.seed(seed)

    meta_path = os.path.join(processed_dir, "metadata.csv")
    meta = pd.read_csv(meta_path)
    N    = len(meta)

    shuffled = meta.sample(frac=1, random_state=seed).reset_index(drop=True)

    n_train = int(train_ratio * N)
    n_val   = int(val_ratio   * N)

    shuffled.loc[:n_train,              "split"] = "train"
    shuffled.loc[n_train:n_train+n_val, "split"] = "val"
    shuffled.loc[n_train+n_val:,        "split"] = "test"

    shuffled.to_csv(meta_path, index=False)

    # Also save splits.json for convenience
    splits = {
        "train": shuffled[shuffled["split"] == "train"]["uid"].tolist(),
        "val":   shuffled[shuffled["split"] == "val"  ]["uid"].tolist(),
        "test":  shuffled[shuffled["split"] == "test" ]["uid"].tolist(),
    }
    with open(os.path.join(processed_dir, "splits.json"), "w") as f:
        json.dump(splits, f, indent=4)

    print(f"Split complete: {n_train} train / {n_val} val / {N-n_train-n_val} test")