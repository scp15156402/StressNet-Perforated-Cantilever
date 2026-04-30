import os
import json
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class StressDataset(Dataset):
    """
    Reads samples from dataset.h5 or demo.h5 by UID.
    HDF5 file is opened per __getitem__ call to support num_workers > 0 safely.
    Returns (x, y, W, H) where W and H are physical plate dimensions
    needed to compute dx/dy for physics loss at training time.
    """

    def __init__(self, data_dir, split="train"):
        self.data_dir = data_dir

        # --- Detect which h5 file exists in this directory ---
        for name in ["dataset.h5", "demo.h5"]:
            candidate = os.path.join(data_dir, name)
            if os.path.exists(candidate):
                self.h5_path = candidate
                break
        else:
            raise FileNotFoundError(
                f"No dataset.h5 or demo.h5 found in {data_dir}"
            )

        with open(os.path.join(data_dir, "splits.json"), "r") as f:
            splits = json.load(f)

        self.uids = splits[split]

        # Load metadata for W and H lookup — indexed by uid for O(1) access
        meta = pd.read_csv(os.path.join(data_dir, "metadata.csv"))
        self.meta = meta.set_index("uid")

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        uid = self.uids[idx]

        # --- Load grid data ---
        with h5py.File(self.h5_path, "r") as h5f:
            x = h5f["X"][uid][:]    # (128, 128)
            y = h5f["Y"][uid][:]    # (3, 128, 128)

        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # (1, 128, 128)
        y = torch.tensor(y, dtype=torch.float32)                # (3, 128, 128)

        # --- Load physical dimensions ---
        row = self.meta.loc[uid]
        W = torch.tensor(float(row["W"]), dtype=torch.float32)
        H = torch.tensor(float(row["H"]), dtype=torch.float32)

        return x, y, W, H


def get_dataloader(data_dir, split="train", batch_size=8, shuffle=True, num_workers=2):
    dataset = StressDataset(data_dir, split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )