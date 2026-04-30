import os
import json
import h5py
import numpy as np
import pandas as pd


def create_demo_dataset(
    processed_dir="data/processed",
    demo_size=500,
    demo_dir="data/demo",
    seed=42
):
    """
    Carves out a stratified subset from dataset.h5 into demo.h5.
    Preserves class balance across hole counts.
    """
    os.makedirs(demo_dir, exist_ok=True)
    np.random.seed(seed)

    meta = pd.read_csv(os.path.join(processed_dir, "metadata.csv"))

    # --- Stratified sample: preserve hole count distribution ---
    demo_rows = (
        meta.groupby("num_holes", group_keys=False)
            .apply(lambda g: g.sample(
                min(len(g), max(1, int(demo_size * len(g) / len(meta)))),
                random_state=seed
            ))
    )
    demo_rows = demo_rows.sample(frac=1, random_state=seed).reset_index(drop=True)
    chosen_uids = demo_rows["uid"].tolist()

    # --- Copy samples into demo.h5 ---
    src_h5  = os.path.join(processed_dir, "dataset.h5")
    dest_h5 = os.path.join(demo_dir, "demo.h5")

    with h5py.File(src_h5, "r") as src, h5py.File(dest_h5, "w") as dst:
        dst.create_group("X")
        dst.create_group("Y")
        for uid in chosen_uids:
            dst["X"].create_dataset(uid, data=src["X"][uid][:], compression="gzip")
            dst["Y"].create_dataset(uid, data=src["Y"][uid][:], compression="gzip")

    # --- Assign splits ---
    n = len(chosen_uids)
    n_train = int(0.8 * n)
    n_val   = int(0.1 * n)

    splits = {
        "train": chosen_uids[:n_train],
        "val":   chosen_uids[n_train:n_train + n_val],
        "test":  chosen_uids[n_train + n_val:]
    }
    with open(os.path.join(demo_dir, "splits.json"), "w") as f:
        json.dump(splits, f, indent=4)

    # --- Save selected_uids.json ---
    with open(os.path.join(demo_dir, "selected_uids.json"), "w") as f:
        json.dump(chosen_uids, f, indent=4)

    # --- Save demo metadata ---
    demo_rows.to_csv(os.path.join(demo_dir, "metadata.csv"), index=False)

    print(f"Demo dataset created at {demo_dir} ({len(chosen_uids)} samples)")