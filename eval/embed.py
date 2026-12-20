import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from phenomap import load_phenomap
from eval.common import DEVICE, read_observations

BATCH = 1024


@torch.no_grad()
def embed(model, species, features, image=True):
    """PhenoMap embeddings of every row of a features/<...>/ directory (see data/)."""
    names, code = np.unique(species, return_inverse=True)
    text = torch.cat([model.encode_species(list(names[i:i + BATCH])) for i in range(0, len(names), BATCH)])
    climate = np.load(features / "climate.npy", mmap_mode="r")
    alphaearth = np.load(features / "alphaearth.npy", mmap_mode="r")
    bioclip = np.load(features / "bioclip.npy", mmap_mode="r") if image else None
    out = {}
    for i in range(0, len(species), BATCH):
        batch = slice(i, i + BATCH)
        days = np.nan_to_num(climate[batch])  # PRISM days still missing after gap filling count as 0, as in the paper
        parts = {"field": model.encode_field(text[code[batch]], days, np.array(alphaearth[batch]))}
        if image:
            parts["image"] = model.encode_bioclip(np.array(bioclip[batch]))
        for side, emb in parts.items():
            for factor in ("species", "phenology"):
                out.setdefault(f"{side}_{factor}", []).append(getattr(emb, factor).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description="PhenoMap embeddings for the evaluation splits.")
    parser.add_argument("--model", default="dcher95/PhenoMap-L", help="Hugging Face repo id or local directory")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--features", default="features", help="output of the data/ scripts")
    parser.add_argument("--targets", nargs="+", default=["test_random", "test_spatial", "test_species", "usa_npn"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = load_phenomap(args.model, DEVICE)
    out, features = Path(args.out), Path(args.features)
    out.mkdir(parents=True, exist_ok=True)
    for target in args.targets:
        if target == "usa_npn":
            visits = Path(args.datasets) / "Pheno3M-USA-NPN" / "visits" / "visits.parquet"
            species = pd.read_parquet(visits, columns=["species"])["species"].to_numpy()
            emb = embed(model, species, features / "usa_npn", image=False)
        else:
            species = read_observations(args.datasets, target, ["species"])["species"].to_numpy()
            emb = embed(model, species, features / "pheno3m" / target)
        np.savez(out / f"{target}.npz", **emb)
        print(target, {k: v.shape for k, v in emb.items()}, flush=True)


if __name__ == "__main__":
    main()
