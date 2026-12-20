import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eval.common import PHASES, read_embeddings, read_observations

K = 8              # balanced gallery: photos per (species, phase); species need K in every phase
TOP_N = 8          # photos retrieved per species query
MIN_TRAIN = 50     # species need this many training photos
SEED = 0
TEST_SPLITS = ["test_random", "test_spatial", "test_species"]
UNIFORM = np.full(len(PHASES), 1 / len(PHASES))


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def jsd(p, q, eps=1e-12):
    """Jensen-Shannon divergence, natural log."""
    p, q = np.clip(p, eps, 1), np.clip(q, eps, 1)
    m = (p + q) / 2
    return float((p * (np.log(p) - np.log(m))).sum() + (q * (np.log(q) - np.log(m))).sum()) / 2


def main():
    parser = argparse.ArgumentParser(description="Table 1: phenophase bias of species-name -> photo retrieval.")
    parser.add_argument("--embeddings", required=True, help="directory of <split>.npz from embed.py")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    obs = pd.concat([read_observations(args.datasets, s, ["species", "label"]) for s in TEST_SPLITS], ignore_index=True)
    emb = [read_embeddings(args.embeddings, s) for s in TEST_SPLITS]
    queries = np.concatenate([e["field_species"] for e in emb])
    images = np.concatenate([e["image_species"] for e in emb])
    species, label = obs["species"].to_numpy(), obs["label"].to_numpy()

    by_species = {}
    for i, (s, y) in enumerate(zip(species, label)):
        by_species.setdefault(s, [[] for _ in PHASES])[y].append(i)
    kept = [s for s, rows in by_species.items() if min(map(len, rows)) >= K]
    rng = np.random.default_rng(SEED)
    gallery = np.sort(np.concatenate([rng.choice(rows, K, replace=False) for s in kept for rows in by_species[s]]))
    n_train = read_observations(args.datasets, "train", ["species"])["species"].value_counts()
    kept = [s for s in sorted(kept) if n_train.get(s, 0) >= MIN_TRAIN]

    rates = np.zeros((len(kept), len(PHASES)), dtype=np.float32)
    for i, s in enumerate(kept):
        query = queries[species == s].mean(0)   # one query per species: its name embedding
        rows = gallery[species[gallery] == s]
        top = np.argsort(-(l2(images[rows]) @ l2(query)))[:TOP_N]
        rates[i] = np.bincount(label[rows][top], minlength=len(PHASES)) / TOP_N

    mean, sem = rates.mean(0), rates.std(0, ddof=1) / np.sqrt(len(rates))
    results = {"n_species": len(kept), "jsd_to_uniform": jsd(mean, UNIFORM)}
    for k, phase in enumerate(PHASES):  # significant: |mean - 0.25| > 3 SE, i.e. p < 0.003
        results[phase] = {"mean": float(mean[k]), "ci95": float(1.96 * sem[k]),
                          "significant": bool(abs(mean[k] - UNIFORM[k]) > 3 * sem[k])}
    print(json.dumps(results, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
