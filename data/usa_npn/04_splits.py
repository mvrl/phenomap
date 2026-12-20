import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SEED = 42
N_CLUSTERS, N_STRATA = 50, 3
SPATIAL_TEST_FRAC, SPATIAL_VAL_FRAC = 0.15, 0.10
NAMES = np.array(['train', 'val', 'test'])


def random_split(individual_ids):
    """Test: the visits of 20% of the plants. Val: 10% of the other visits, at random."""
    individuals = list(set(individual_ids))
    np.random.default_rng(SEED).shuffle(individuals)
    train_plants = set(individuals[:int(0.8 * len(individuals))])
    code = np.array([0 if i in train_plants else 2 for i in individual_ids])
    train = np.flatnonzero(code == 0)
    np.random.default_rng(SEED).shuffle(train)
    code[train[:int(0.1 * len(train))]] = 1
    return code


def spatial_split(lat, lon):
    """k-means regions over site locations. Region centres are binned into a 3 x 3 grid of latitude and longitude
    terciles; within each cell, regions in random order go to test until 15% of the cell's visits, then to val
    until 10%, so every part of the country is in each split."""
    sites, inverse = np.unique(np.column_stack([lat, lon]), axis=0, return_inverse=True)
    km = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=10).fit(sites)
    cluster = km.labels_[inverse.ravel()]
    size = np.bincount(cluster, minlength=N_CLUSTERS)
    edges = np.linspace(0, 1, N_STRATA + 1)[1:-1]
    lat_bin, lon_bin = (np.digitize(c, np.quantile(c, edges)) for c in km.cluster_centers_.T)
    cell = lat_bin * N_STRATA + lon_bin
    rng = np.random.default_rng(SEED)
    assign = np.zeros(N_CLUSTERS, dtype=int)
    for c in range(N_STRATA * N_STRATA):
        order = rng.permutation(np.flatnonzero(cell == c))
        total, i = size[order].sum(), 0
        for code, frac in [(2, SPATIAL_TEST_FRAC), (1, SPATIAL_VAL_FRAC)]:
            taken = 0
            while i < len(order) and taken < frac * total:
                assign[order[i]] = code
                taken += size[order[i]]
                i += 1
    return assign[cluster]


def temporal_split(years):
    """Train up to 2021, val 2022, test 2023 onwards."""
    return np.where(years <= 2021, 0, np.where(years == 2022, 1, 2))


def main():
    ap = argparse.ArgumentParser(description='Add the random, spatial and temporal split columns to the visits table.')
    ap.add_argument('--visits', required=True, help='visits.parquet from 02_visits.py; split columns are added in place')
    ap.add_argument('--features_dir', required=True, help='features from 03_context.py')
    args = ap.parse_args()
    visits = pd.read_parquet(args.visits)
    climate = np.load(Path(args.features_dir) / 'usa_npn' / 'climate.npy', mmap_mode='r')
    has_climate = np.concatenate([~np.isnan(climate[i:i + 100_000]).all(axis=(1, 2))
                                  for i in range(0, len(climate), 100_000)])
    has_alphaearth = np.load(Path(args.features_dir) / 'usa_npn' / 'alphaearth_valid.npy')
    # Visits without climate or AlphaEarth features are in no split (null).
    usable = np.flatnonzero(has_climate & has_alphaearth)
    v = visits.iloc[usable]
    splits = {'split_random': random_split(v['individual_id'].to_numpy()),
              'split_spatial': spatial_split(v['latitude'].to_numpy(), v['longitude'].to_numpy()),
              'split_temporal': temporal_split(pd.to_datetime(v['observation_date']).dt.year.to_numpy())}
    for name, code in splits.items():
        column = pd.Series(None, index=visits.index, dtype=object)
        column.iloc[usable] = NAMES[code]
        visits[name] = column
        print(name, column.value_counts(dropna=False).to_dict())
    visits.to_parquet(args.visits, index=False)


if __name__ == '__main__':
    main()
