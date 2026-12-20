import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from eval.baselines import encode_species, load
from eval.common import codes, read_embeddings

CLASSES = [f"label_{i}" for i in range(1, 14)]   # the 13 USA-NPN plant phenophase classes
SPLITS = ["random", "temporal", "spatial"]
TRAIN_SIZES = [100_000, 150_000, 250_000, 500_000, 1_000_000, None]   # None: every training visit
HIDDEN, LAYERS, DROPOUT = 128, 2, 0.1
EPOCHS, PATIENCE, BATCH, LR, WD = 30, 5, 16384, 3e-4, 1e-4
OVERSAMPLE = 5.0   # training draws visits with an observed active phenophase 5x as often as the rest
GDD_BASE = 5.0     # degC
SEED = 42


def mlp(in_dim):
    layers = []
    for _ in range(LAYERS):
        layers += [nn.Linear(in_dim, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT)]
        in_dim = HIDDEN
    return nn.Sequential(*layers, nn.Linear(in_dim, len(CLASSES)))


class SpeciesGDD(nn.Module):
    """Baseline: frozen BioCLIP 2 species-name embedding, projected to 64-d, next to year-to-date GDD."""

    def __init__(self, species_text):
        super().__init__()
        self.species = nn.Embedding.from_pretrained(species_text)
        self.project = nn.Linear(species_text.shape[1], 64)
        self.mlp = mlp(64 + 1)

    def forward(self, species, gdd):
        return self.mlp(torch.cat([self.project(self.species(species)), gdd], dim=-1))


def ytd_gdd(climate, doy, chunk=200_000):
    """The paper's growing-degree-day input: sum of max(tmean - 5 degC, 0) over the `doy` oldest days of the
    365-day window. The window is stored newest first, so this is not the sum since 1 January."""
    out = []
    for i in range(0, len(doy), chunk):
        daily = np.maximum(np.array(climate[i:i + chunk, :, 3]) - GDD_BASE, 0)
        out.append(daily[:, ::-1].cumsum(1)[np.arange(len(daily)), np.clip(doy[i:i + chunk], 1, 365) - 1])
    return np.concatenate(out)


def macro_ap(probs, labels, mask):
    aps = []
    for c in range(len(CLASSES)):
        y, p = labels[mask[:, c], c], probs[mask[:, c], c]
        if 0 < y.sum() < len(y):
            aps.append(average_precision_score(y, p))
    return float(np.mean(aps))


def run(model, data, optimizer=None):
    """A training epoch (visits drawn with replacement, active ones up-weighted) or, without an
    optimizer, predicted probabilities for every visit of `data`."""
    training = optimizer is not None
    model.train(training)
    n = len(data["labels"])
    order = torch.multinomial(data["weights"], n, replacement=True) if training else torch.arange(n)
    probs = []
    for i in range(0, n, BATCH):
        idx = order[i:i + BATCH]
        with torch.set_grad_enabled(training):
            logits = model(*(x[idx] for x in data["inputs"]))
        if training:
            loss = F.binary_cross_entropy_with_logits(logits, data["labels"][idx], reduction="none")
            mask = data["mask"][idx].float()
            loss = (loss * mask).sum() / mask.sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        else:
            probs.append(torch.sigmoid(logits))
    return None if training else torch.cat(probs).numpy()


def take(data, rows):
    return {k: [t[rows] for t in v] if k == "inputs" else v[rows] for k, v in data.items()}


def fit(model, train, val):
    """AdamW with early stopping on validation macro AP over all labelled cells."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    best, best_state, waited = -np.inf, None, 0
    for _ in range(EPOCHS):
        run(model, train, optimizer)
        score = macro_ap(run(model, val), val["labels"].numpy(), val["mask"].numpy())
        if score > best:
            best, best_state, waited = score, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)


def main():
    parser = argparse.ArgumentParser(description="Fig. 6 / Table 11: USA-NPN phenophase probe vs training size.")
    parser.add_argument("--embeddings", help="directory with usa_npn.npz from embed.py (PhenoMap)")
    parser.add_argument("--baseline", action="store_true", help="BioCLIP 2 species text + GDD instead of PhenoMap")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--features", default="features", help="output of the data/ scripts (for GDD)")
    parser.add_argument("--splits", nargs="+", default=SPLITS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    visits = pd.read_parquet(Path(args.datasets) / "Pheno3M-USA-NPN" / "visits" / "visits.parquet",
                             columns=["species", "observation_date", "applicable", *CLASSES,
                                      *(f"split_{s}" for s in SPLITS)])
    labels = visits[CLASSES].to_numpy(np.float32)
    observed = ~np.isnan(labels)
    labels = np.nan_to_num(labels)
    mask = observed & np.stack(visits["applicable"].to_numpy())
    active = ((labels == 1) & observed).any(1)
    known = visits["split_random"].notna().to_numpy()  # visits with climate and AlphaEarth; same for every split

    if args.baseline:
        bioclip, tokenizer, _ = load("bioclip-2")
        species = visits["species"].to_numpy()
        text = torch.from_numpy(encode_species(bioclip, tokenizer, list(np.unique(species))))
        species = torch.from_numpy(codes(species))
        doy = pd.to_datetime(visits["observation_date"]).dt.dayofyear.to_numpy()
        gdd = ytd_gdd(np.load(Path(args.features) / "usa_npn" / "climate.npy", mmap_mode="r"), doy)
    else:
        emb = read_embeddings(args.embeddings, "usa_npn")
        x = np.concatenate([emb.pop("field_species"), emb.pop("field_phenology")], axis=1)
        reference = x[known]
        mean, std = reference.mean(0), reference.std(0) + 1e-6
        del reference
        x = torch.from_numpy((x - mean) / std)

    data = {"labels": torch.from_numpy(labels), "mask": torch.from_numpy(mask),
            "weights": torch.from_numpy(np.where(active, OVERSAMPLE, 1.0).astype(np.float32))}
    results = {}
    for split in args.splits:
        torch.manual_seed(SEED)  # each split's train sizes run in this order from this seed
        part = visits[f"split_{split}"].to_numpy()
        train, val, test = (np.flatnonzero(part == s) for s in ("train", "val", "test"))
        if args.baseline:  # GDD standardized with the statistics of the split's training visits
            mean, std = float(gdd[train].mean()), float(gdd[train].std() + 1e-6)
            data["inputs"] = [species, torch.from_numpy(((gdd - mean) / std).reshape(-1, 1).astype(np.float32))]
        else:
            data["inputs"] = [x]
        scored = ((labels[test] == 1) & mask[test]).any(1)  # test visits with an active phenophase
        results[split] = {}
        for size in TRAIN_SIZES:
            rows = train if size is None else np.sort(np.random.default_rng(SEED).choice(train, size, replace=False))
            model = SpeciesGDD(text) if args.baseline else mlp(x.shape[1])
            fit(model, take(data, rows), take(data, val))
            ap = macro_ap(run(model, take(data, test))[scored], labels[test][scored], mask[test][scored])
            results[split][str(size or "full")] = ap
            print(split, size or "full", f"macro AP on active visits {ap:.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
