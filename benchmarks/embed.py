import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from phenomap import load_phenomap
from benchmarks.common import DEVICE, PHENO3M_SPLITS, read_observations, read_visits

ALPHA = 0.9  # PhenoMap compares two embeddings by ALPHA * cos(species) + (1 - ALPHA) * cos(phenology)
BATCH = 1024


def joint(emb):
    """One vector per row whose cosine similarity is ALPHA * cos(species) + (1 - ALPHA) * cos(phenology)."""
    return torch.cat([ALPHA ** 0.5 * F.normalize(emb.species, dim=-1),
                      (1 - ALPHA) ** 0.5 * F.normalize(emb.phenology, dim=-1)], dim=-1)


@torch.no_grad()
def embed(model, species, features, image=True):
    """`field` (and `image`) joint embeddings and their phenology parts for every row of a features/ directory."""
    names, code = np.unique(species, return_inverse=True)
    text = torch.cat([model.encode_species(list(names[i:i + BATCH])) for i in range(0, len(names), BATCH)])
    climate = np.load(features / "climate.npy", mmap_mode="r")
    alphaearth = np.load(features / "alphaearth.npy", mmap_mode="r")
    bioclip = np.load(features / "bioclip.npy", mmap_mode="r") if image else None
    out = {}
    for i in range(0, len(species), BATCH):
        batch = slice(i, i + BATCH)
        days = np.nan_to_num(climate[batch])  # PRISM days still missing after gap filling count as 0
        parts = {"field": model.encode_field(text[code[batch]], days, np.array(alphaearth[batch]))}
        if image:
            parts["image"] = model.encode_bioclip(np.array(bioclip[batch]))
        for side, emb in parts.items():
            out.setdefault(side, []).append(joint(emb).cpu().numpy())
            out.setdefault(f"{side}_phenology", []).append(emb.phenology.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description="PhenoMap embeddings of the benchmark tables.")
    parser.add_argument("--model", default="MVRL/PhenoMap-L", help="Hugging Face repo id or local directory")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--features", default="features", help="output of the data/ scripts")
    parser.add_argument("--targets", nargs="+", default=PHENO3M_SPLITS + ["usa_npn"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = load_phenomap(args.model, DEVICE)
    out, features = Path(args.out), Path(args.features)
    out.mkdir(parents=True, exist_ok=True)
    for target in args.targets:
        if target == "usa_npn":
            emb = embed(model, read_visits(args.datasets, ["species"])["species"].to_numpy(), features / "usa_npn",
                        image=False)
            emb = {"field": emb["field"].astype(np.float16)}
        else:
            emb = embed(model, read_observations(args.datasets, target, ["species"])["species"].to_numpy(),
                        features / "pheno3m" / target)
        np.savez(out / f"{target}.npz", **emb)
        print(target, {k: v.shape for k, v in emb.items()}, flush=True)


if __name__ == "__main__":
    main()
