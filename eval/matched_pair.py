import argparse
import json
from pathlib import Path
import numpy as np
import torch
from eval.common import DEVICE, PHASES, codes, cosine, groups, read_embeddings, read_observations

ALPHA = 0.9                         # PhenoMap ranks by ALPHA * cos(species) + (1 - ALPHA) * cos(phenology)
N_GALLERY = 10                      # gallery photos per (species, phase) cell
N_QUERY = 5                         # query photos per cell, disjoint from the gallery
SEEDS = {"field": 59, "image": 42}  # field->image and image->image each draw their own sample


def sample_cells(cell, rows, n, rng):
    """Up to n of `rows` from every (species, phase) cell."""
    return np.sort(np.concatenate([rng.choice(rows[g], min(n, len(g)), replace=False) for g in groups(cell[rows])]))


def similarity(emb, side, query, gallery):
    if "image_phenology" in emb:
        species = cosine(emb[f"{side}_species"][query], emb["image_species"][gallery])
        phenology = cosine(emb[f"{side}_phenology"][query], emb["image_phenology"][gallery])
        return ALPHA * species + (1 - ALPHA) * phenology
    return cosine(emb[side][query], emb["image"][gallery])


def recall_and_map(scores, relevant):
    hits = torch.gather(relevant, 1, torch.argsort(scores, dim=1, descending=True))
    n_relevant = hits.sum(1)
    precision = hits.cumsum(1) / torch.arange(1, hits.shape[1] + 1, device=hits.device)
    return {"R@5": (hits[:, :5].sum(1) / n_relevant).mean().item(),
            "R@10": (hits[:, :10].sum(1) / n_relevant).mean().item(),
            "mAP": ((precision * hits).sum(1) / n_relevant).mean().item()}


def main():
    parser = argparse.ArgumentParser(description="Table 2: species + phenophase (matched-pair) retrieval.")
    parser.add_argument("--embeddings", required=True, help="directory of <split>.npz from embed.py or baselines.py")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--splits", nargs="+", default=["test_random", "test_spatial"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results = {}
    for split in args.splits:
        obs = read_observations(args.datasets, split, ["species", "multi_label", "in_treeoflife"])
        pool = np.flatnonzero(~obs["in_treeoflife"].to_numpy())  # photos BioCLIP 2 did not train on
        emb = {k: v[pool] for k, v in read_embeddings(args.embeddings, split).items()}
        phase = np.stack(obs["multi_label"].to_numpy()[pool]).argmax(1)
        cell = codes(obs["species"].to_numpy()[pool]) * len(PHASES) + phase
        results[split] = {}
        for side, seed in SEEDS.items():
            rng = np.random.default_rng(seed)
            rows = np.arange(len(pool))
            gallery = sample_cells(cell, rows, N_GALLERY, rng)
            query = sample_cells(cell, np.setdiff1d(rows, gallery), N_QUERY, rng)
            relevant = torch.as_tensor(cell[query, None] == cell[None, gallery], device=DEVICE).float()
            results[split][f"{side}->image"] = recall_and_map(similarity(emb, side, query, gallery), relevant)
            print(split, f"{side}->image", f"{len(query)} queries, {len(gallery)} gallery",
                  {k: round(100 * v, 1) for k, v in results[split][f"{side}->image"].items()}, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
