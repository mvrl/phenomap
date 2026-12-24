from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PHASES = ["vegetative", "budding", "flowering", "fruiting"]  # order of the Pheno3M `label` / `multi_label`
PHENO3M_SPLITS = ["test_random", "test_spatial"]


def read_observations(datasets, split, columns=None):
    """One split of Pheno3M (https://huggingface.co/datasets/MVRL/Pheno3M), one row per observation."""
    return pd.read_parquet(Path(datasets) / "Pheno3M" / "observations" / f"{split}.parquet", columns=columns)


def read_visits(datasets, columns=None):
    """Pheno3M-USA-NPN (https://huggingface.co/datasets/MVRL/Pheno3M-USA-NPN), one row per plant visit."""
    return pd.read_parquet(Path(datasets) / "Pheno3M-USA-NPN" / "visits" / "visits.parquet", columns=columns)


def read_embeddings(embeddings, name):
    """<embeddings>/<name>.npz, row-aligned to the table it embeds, as float32."""
    with np.load(Path(embeddings) / f"{name}.npz") as f:
        return {k: f[k].astype(np.float32) for k in f.files}


def codes(values):
    """Integer codes that follow the sorted order of `values`."""
    return np.unique(values, return_inverse=True)[1]


def groups(keys):
    """Row indices of each distinct key: keys in sorted order, rows ascending within a key."""
    order = np.argsort(keys, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(keys[order])) + 1)


def cosine(queries, gallery):
    q = F.normalize(torch.as_tensor(queries, device=DEVICE), dim=1)
    g = F.normalize(torch.as_tensor(gallery, device=DEVICE), dim=1)
    return q @ g.T
