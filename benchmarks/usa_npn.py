import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from benchmarks.common import read_visits

CLASSES = [f"label_{i}" for i in range(1, 14)]  # 13 USA-NPN phenophase classes (see dataset card)
SPLITS = ["random", "temporal", "spatial"]
BUDGETS = [100_000, 250_000, 500_000, 1_000_000]  # training visits. every split also trains on all of its visits
HIDDEN, LAYERS, DROPOUT = 128, 2, 0.1
EPOCHS, PATIENCE, BATCH, LR, WD = 30, 5, 16384, 3e-4, 1e-4
OVERSAMPLE = 5.0  # training draws visits with an active phenophase 5x as often as the others


class Classifier(nn.Module):
    """Embedding standardized with its training statistics -> MLP -> one logit per phenophase class."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        layers, dim = [], len(mean)
        for _ in range(LAYERS):
            layers += [nn.Linear(dim, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT)]
            dim = HIDDEN
        self.mlp = nn.Sequential(*layers, nn.Linear(dim, len(CLASSES)))

    def forward(self, x):
        return self.mlp((x.float() - self.mean) / self.std)


def moments(x, rows, chunk=200_000):
    total, squares = 0, 0
    for i in range(0, len(rows), chunk):
        part = x[rows[i:i + chunk]].double()
        total, squares = total + part.sum(0), squares + (part ** 2).sum(0)
    mean = total / len(rows)
    return mean.float(), ((squares / len(rows) - mean ** 2).clamp_min(0).sqrt() + 1e-6).float()


@torch.no_grad()
def predict(model, x, rows):
    model.eval()
    return torch.cat([torch.sigmoid(model(x[rows[i:i + BATCH]])) for i in range(0, len(rows), BATCH)]).numpy()


def macro_ap(probs, labels, mask):
    """Mean over classes of the average precision on the visits where the class was observed and applies."""
    aps = [average_precision_score(labels[mask[:, c], c], probs[mask[:, c], c]) for c in range(len(CLASSES))
           if 0 < labels[mask[:, c], c].sum() < mask[:, c].sum()]
    return float(np.mean(aps))


def train(x, labels, mask, weights, rows, val, seed):
    """AdamW on the masked BCE, with early stopping on validation macro AP."""
    torch.manual_seed(seed)
    model = Classifier(*moments(x, rows))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    best, best_state, waited = -np.inf, None, 0
    for _ in range(EPOCHS):
        model.train()
        order = rows[torch.multinomial(weights[rows], len(rows), replacement=True)]
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            m = mask[idx].float()
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), labels[idx], reduction="none")
            loss = (loss * m).sum() / m.sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = macro_ap(predict(model, x, val), labels[val].numpy(), mask[val].numpy())
        if score > best:
            best, best_state, waited = score, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def main():
    parser = argparse.ArgumentParser(description="USA-NPN benchmark: which phenophases are active at a plant visit.")
    parser.add_argument("--embeddings", required=True, help="directory with usa_npn.npz")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--splits", nargs="+", default=SPLITS)
    parser.add_argument("--partner_group", help='only visits by one observer group, e.g. '
                        '"National Ecological Observatory Network (NEON)"; default: every visit')
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    visits = read_visits(args.datasets, ["partner_group", "applicable", *CLASSES, *(f"split_{s}" for s in SPLITS)])
    labels = visits[CLASSES].to_numpy(np.float32)
    observed = ~np.isnan(labels)
    labels = np.nan_to_num(labels)
    mask = observed & np.stack(visits["applicable"].to_numpy())
    active = ((labels == 1) & mask).any(1)
    group = visits["partner_group"].eq(args.partner_group).to_numpy() if args.partner_group else np.ones(len(visits), bool)
    with np.load(Path(args.embeddings) / "usa_npn.npz") as f:
        x = torch.from_numpy(f["field"])
    labels_t, mask_t = torch.from_numpy(labels), torch.from_numpy(mask)
    weights = torch.from_numpy(np.where(active, OVERSAMPLE, 1.0).astype(np.float32))

    results = {}
    for split in args.splits:
        part = visits[f"split_{split}"].to_numpy()  # null for visits without climate or AlphaEarth inputs
        train_rows, val, test = (np.flatnonzero((part == s) & group) for s in ("train", "val", "test"))
        scored = torch.from_numpy(test[active[test]])  # test visits with an active phenophase
        results[split] = {"n_train": len(train_rows), "n_test_active": len(scored), "macro_ap": {}}
        for budget in [b for b in BUDGETS if b < len(train_rows)] + [len(train_rows)]:
            aps = []
            for seed in args.seeds:
                rows = train_rows if budget == len(train_rows) else np.sort(
                    np.random.default_rng(seed).choice(train_rows, budget, replace=False))
                model = train(x, labels_t, mask_t, weights, torch.from_numpy(rows), torch.from_numpy(val), seed)
                aps.append(macro_ap(predict(model, x, scored), labels[scored], mask[scored]))
            name = "all" if budget == len(train_rows) else str(budget)
            results[split]["macro_ap"][name] = {"mean": float(np.mean(aps)), "per_seed": aps}
            print(split, name, f"macro AP {np.mean(aps):.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
