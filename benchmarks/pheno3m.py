import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmarks.common import (DEVICE, PHASES, PHENO3M_SPLITS, codes, cosine, groups, read_embeddings,
                               read_observations)

SEED = 42
# Species + phenophase retrieval
N_GALLERY = 10                    # gallery photos per (species, phase) cell
N_QUERY = 5                       # queries per cell, disjoint from the gallery
# Concept retrieval
K = 5
N_PER_CONCEPT = 500               # same- and cross-species queries per dominant concept
N_PER_SPECIES, MAX_ALL = 2, 5000  # all-species queries: N_PER_SPECIES per species, at most MAX_ALL
NOT_CONCEPTS = ["split", "idx", "observation_id", "photo_id", "caption"]


def sample_groups(keys, rows, n, rng):
    """Up to n of `rows` for every distinct key."""
    return np.sort(np.concatenate([rng.choice(rows[g], min(n, len(g)), replace=False) for g in groups(keys[rows])]))


def species_phase(emb, species, phase):
    """Retrieve photos of the query's species in the query's phenophase: Recall@5, Recall@10 and mAP."""
    cell = codes(species) * len(PHASES) + phase
    rows = np.arange(len(cell))
    rng = np.random.default_rng(SEED)
    gallery = sample_groups(cell, rows, N_GALLERY, rng)
    query = sample_groups(cell, np.setdiff1d(rows, gallery), N_QUERY, rng)
    relevant = torch.as_tensor(cell[query, None] == cell[None, gallery], device=DEVICE).float()
    results = {}
    for side in ("field", "image"):
        ranking = torch.argsort(cosine(emb[side][query], emb["image"][gallery]), dim=1, descending=True)
        hits = torch.gather(relevant, 1, ranking)
        n_relevant = hits.sum(1)
        precision = hits.cumsum(1) / torch.arange(1, hits.shape[1] + 1, device=DEVICE)
        results[f"{side}->image"] = {"R@5": (hits[:, :5].sum(1) / n_relevant).mean().item(),
                                     "R@10": (hits[:, :10].sum(1) / n_relevant).mean().item(),
                                     "mAP": ((precision * hits).sum(1) / n_relevant).mean().item()}
    return results


def ndcg(scores, relevance, allowed):
    """NDCG@K over the allowed gallery items. Ranking the top 10 and keeping the first K fixes the order of ties."""
    scores = scores.masked_fill(~allowed, float("-inf"))
    relevance = relevance.masked_fill(~allowed, 0)
    gains = torch.gather(relevance, 1, torch.topk(scores, 10).indices[:, :K])
    ideal = torch.topk(relevance, K).values
    discount = 1 / torch.log2(torch.arange(2, K + 2, device=DEVICE, dtype=torch.float32))
    dcg, idcg = (gains * discount).sum(1), (ideal * discount).sum(1)
    return (dcg[idcg > 0] / idcg[idcg > 0]).mean().item()


def concepts(emb, species, ratings):
    """NDCG@5, with concept-rating similarity as relevance, within species (same), all and across species (cross)."""
    rng = np.random.default_rng(SEED)
    rows = np.arange(len(species))
    by_concept = sample_groups(ratings.argmax(1), rows, N_PER_CONCEPT, rng)
    by_species = sample_groups(species, rows, N_PER_SPECIES, rng)
    if len(by_species) > MAX_ALL:
        by_species = np.sort(by_species[rng.choice(len(by_species), MAX_ALL, replace=False)])
    unit = ratings / (np.linalg.norm(ratings, axis=1, keepdims=True) + 1e-12)
    gallery = emb.get("image_phenology", emb["image"])
    results = {}
    for side in ("field", "image"):
        queries = emb.get(f"{side}_phenology", emb[side])
        results[f"{side}->image"] = {}
        for setting, query in (("same", by_concept), ("all", by_species), ("cross", by_concept)):
            same = torch.as_tensor(species[query, None] == species[None], device=DEVICE)
            allowed = {"same": same, "all": torch.ones_like(same), "cross": ~same}[setting]
            allowed[torch.arange(len(query)), torch.as_tensor(query)] = False  # never the query's own photo
            relevance = torch.as_tensor(unit[query] @ unit.T, device=DEVICE)
            results[f"{side}->image"][setting] = ndcg(cosine(queries[query], gallery), relevance, allowed)
    return results


def main():
    parser = argparse.ArgumentParser(description="Pheno3M retrieval benchmark: species + phenophase, and concepts.")
    parser.add_argument("--embeddings", required=True, help="directory with test_random.npz and test_spatial.npz")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--splits", nargs="+", default=PHENO3M_SPLITS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results = {}
    for split in args.splits:
        obs = read_observations(args.datasets, split, ["species", "multi_label", "in_treeoflife"])
        emb = read_embeddings(args.embeddings, split)
        species = codes(obs["species"].to_numpy())
        clean = ~obs["in_treeoflife"].to_numpy()  # photos outside TreeOfLife-200M, BioCLIP 2's training set

        pool = np.flatnonzero(clean)
        phase = np.stack(obs["multi_label"].to_numpy()[pool]).argmax(1)  # the first recorded phase in PHASES order
        results[split] = {"species_phase": species_phase({k: v[pool] for k, v in emb.items()}, species[pool], phase)}

        rated = pd.read_parquet(Path(args.datasets) / "Pheno3M" / "concepts" / f"{split}.parquet").sort_values("idx")
        ratings = rated.drop(columns=NOT_CONCEPTS).to_numpy(np.float32)
        keep = (ratings.sum(1) > 0) & clean[rated["idx"].to_numpy()]
        pool = rated["idx"].to_numpy()[keep]
        results[split]["concepts"] = concepts({k: v[pool] for k, v in emb.items()}, species[pool], ratings[keep])

        for task, sides in results[split].items():
            for side, metrics in sides.items():
                print(split, task, side, {k: round(v, 3) for k, v in metrics.items()}, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
