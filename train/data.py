from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, Sampler
from phenomap import PhenoMap


def species_embeddings(names, cache):
    """[len(names), 768] BioCLIP 2 text embeddings of the binomials, computed once and saved to `cache`."""
    cache = Path(cache)
    if not cache.exists():
        model = PhenoMap().to('cuda' if torch.cuda.is_available() else 'cpu')
        embeddings = torch.cat([model.encode_species(names[i:i + 256]).cpu() for i in range(0, len(names), 256)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'species': names, 'embeddings': embeddings}, cache)
    table = torch.load(cache)
    row = {name: i for i, name in enumerate(table['species'])}
    return table['embeddings'][[row[name] for name in names]]


class Pheno3M(Dataset):
    """Pheno3M training rows. An item is a whole batch: indexing with a list of rows returns
    bioclip [B, 768] raw BioCLIP 2 image features, species [B, 768] species text embeddings,
    climate [B, 365, 7] raw daily PRISM, alphaearth [B, 64] and phase [B] (0-3)."""

    def __init__(self, features, observations, species_cache):
        table = pq.read_table(observations, columns=['species', 'label'])
        names = table.column('species').to_pylist()
        self.species_names = sorted(set(names))
        index = {name: i for i, name in enumerate(self.species_names)}
        self.species = np.array([index[name] for name in names])
        self.phase = table.column('label').to_numpy().astype(np.int64)
        self.species_embeddings = species_embeddings(self.species_names, species_cache)
        features = Path(features)
        self.bioclip = np.load(features / 'bioclip.npy')
        self.climate = np.load(features / 'climate.npy')
        self.alphaearth = np.load(features / 'alphaearth.npy')

    def __len__(self):
        return len(self.phase)

    def __getitem__(self, rows):
        return {
            'bioclip': torch.from_numpy(self.bioclip[rows]),
            'species': self.species_embeddings[torch.from_numpy(self.species[rows])],
            'climate': torch.from_numpy(self.climate[rows]),
            'alphaearth': torch.from_numpy(self.alphaearth[rows]),
            'phase': torch.from_numpy(self.phase[rows]),
        }


class SpeciesPhaseSampler(Sampler):
    """Yields the batches (lists of rows) of one round, which Lightning runs as one epoch.

    A round visits every species in random order. Each species gives up to `cap` random rows from every
    phase it has, cap = min(its median per-phase count, per_species // its number of phases); its rows are
    shuffled together and appended. The stream is cut into full batches.
    """

    def __init__(self, species, phase, batch_size, seed, per_species=128):
        groups = defaultdict(lambda: defaultdict(list))
        for row, (s, p) in enumerate(zip(species.tolist(), phase.tolist())):
            groups[s][p].append(row)
        self.groups = [list(phases.values()) for phases in groups.values()]
        self.caps = [min(max(1, int(np.median([len(rows) for rows in phases]))), max(1, per_species // len(phases)))
                     for phases in self.groups]
        n_rows = sum(min(cap, len(rows)) for phases, cap in zip(self.groups, self.caps) for rows in phases)
        self.n_batches = n_rows // batch_size
        self.batch_size = batch_size
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        stream = []
        for g in self.rng.permutation(len(self.groups)):
            rows = []
            for phase_rows in self.groups[g]:
                rows.extend(self.rng.permutation(phase_rows)[:self.caps[g]].tolist())
            self.rng.shuffle(rows)
            stream.extend(rows)
        for i in range(self.n_batches):
            yield stream[i * self.batch_size:(i + 1) * self.batch_size]
