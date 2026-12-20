import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from eval.common import DEVICE, codes, cosine, groups, read_embeddings, read_observations

K = 5
N_PER_GROUP = 500     # Same / Cross queries per group (dominant phase, or dominant concept)
N_PER_SPECIES = 2     # All queries per species ...
MAX_ALL = 5000        # ... at most this many
SEED = 42


def sample_groups(keys, n, rng):
    """Up to n rows of every distinct key."""
    return np.sort(np.concatenate([rng.choice(g, min(n, len(g)), replace=False) for g in groups(keys)]))


def similarity(emb, side, query):
    """Query side vs every image of the pool. PhenoMap ranks with its phenology embedding."""
    if "image_phenology" in emb:
        return cosine(emb[f"{side}_phenology"][query], emb["image_phenology"])
    return cosine(emb[side][query], emb["image"])


def shared_phases(queries, gallery):
    return queries @ gallery.T


def concept_cosine(queries, gallery):
    queries, gallery = (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12) for x in (queries, gallery))
    return queries @ gallery.T


def ndcg(scores, relevance, allowed):
    """NDCG@K. Ranking the top 10 and keeping the first K breaks score ties as the paper's runs did."""
    scores = scores.masked_fill(~allowed, float("-inf"))
    relevance = relevance.masked_fill(~allowed, 0)
    gains = torch.gather(relevance, 1, torch.topk(scores, 10).indices[:, :K])
    ideal = torch.topk(relevance, K).values
    discount = 1 / torch.log2(torch.arange(2, K + 2, device=scores.device, dtype=torch.float32))
    dcg, idcg = (gains * discount).sum(1), (ideal * discount).sum(1)
    return (dcg[idcg > 0] / idcg[idcg > 0]).mean().item()


def evaluate(emb, species, labels, relevance, rng):
    """NDCG@K of every query side and gallery setting. The query's own photo is never in its gallery."""
    by_group = sample_groups(labels.argmax(1), N_PER_GROUP, rng)
    by_species = sample_groups(species, N_PER_SPECIES, rng)
    if len(by_species) > MAX_ALL:
        by_species = np.sort(by_species[rng.choice(len(by_species), MAX_ALL, replace=False)])
    results = {}
    for side in ("field", "image"):
        results[f"{side}->image"] = {}
        for setting, query in (("same", by_group), ("all", by_species), ("cross", by_group)):
            same = torch.as_tensor(species[query, None] == species[None], device=DEVICE)
            allowed = {"same": same, "all": torch.ones_like(same), "cross": ~same}[setting]
            allowed[torch.arange(len(query)), torch.as_tensor(query)] = False
            gains = torch.as_tensor(relevance(labels[query], labels), device=DEVICE)
            results[f"{side}->image"][setting] = ndcg(similarity(emb, side, query), gains, allowed)
    return results


def main():
    parser = argparse.ArgumentParser(description="Table 3: fine-grained phenology retrieval (NDCG@5).")
    parser.add_argument("--embeddings", required=True, help="directory of <split>.npz from embed.py or baselines.py")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--splits", nargs="+", default=["test_random", "test_spatial"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results = {}
    for split in args.splits:
        obs = read_observations(args.datasets, split, ["species", "multi_label", "in_treeoflife"])
        concepts = pd.read_parquet(Path(args.datasets) / "Pheno3M" / "concepts" / f"{split}.parquet").sort_values("idx")
        ratings = concepts.drop(columns=["split", "idx", "observation_id", "photo_id", "caption"]).to_numpy(np.float32)
        emb = read_embeddings(args.embeddings, split)
        species = codes(obs["species"].to_numpy())
        rng = np.random.default_rng(SEED)

        # Appendix table: relevance = number of shared phases, pool = photos not in TreeOfLife-200M.
        pool = np.flatnonzero(~obs["in_treeoflife"].to_numpy())
        phases = np.stack(obs["multi_label"].to_numpy()[pool]).astype(np.float32)
        results[split] = {"phases": evaluate({k: v[pool] for k, v in emb.items()}, species[pool], phases,
                                             shared_phases, rng)}

        # Table 3: relevance = cosine of the 25 VLM concept ratings, pool = rated photos.
        rated = ratings.sum(1) > 0
        pool = concepts["idx"].to_numpy()[rated]
        results[split]["concepts"] = evaluate({k: v[pool] for k, v in emb.items()}, species[pool], ratings[rated],
                                              concept_cosine, rng)
        for relevance, sides in results[split].items():
            for side, settings in sides.items():
                print(split, relevance, side, {k: round(v, 3) for k, v in settings.items()}, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
