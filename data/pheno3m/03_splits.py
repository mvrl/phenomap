import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split

SEED = 42
SPECIES_FRAC, SPATIAL_FRAC, RANDOM_FRAC, VAL_FRAC = 0.05, 0.05, 0.05, 0.10
N_CLUSTERS = 100
COLUMNS = ['split', 'idx', 'species', 'taxon_id', 'latitude', 'longitude', 'observed_on', 'label', 'multi_label',
           'observation_ids', 'photo_ids', 'photo_urls', 'licenses']


def assign_splits(df):
    """Held-out species, then held-out k-means regions, then a random test set and a validation set
    (both stratified by label); the rest is train. Fractions are of all records."""
    n = len(df)
    split = np.full(n, 'train', dtype=object)
    remaining = np.ones(n, dtype=bool)

    counts = df['species'].value_counts()
    held_out, total = [], 0
    for species in np.random.RandomState(SEED).permutation(counts.index.to_numpy()):
        if total >= int(SPECIES_FRAC * n):
            break
        held_out.append(species)
        total += counts[species]
    split[df['species'].isin(held_out).to_numpy()] = 'test_species'
    remaining &= split == 'train'

    idx = np.flatnonzero(remaining)
    clusters = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=SEED, batch_size=10000).fit_predict(
        df[['latitude', 'longitude']].to_numpy()[idx])
    spatial = np.zeros(len(idx), dtype=bool)
    for c in np.random.RandomState(SEED + 1).permutation(np.unique(clusters)):
        spatial |= clusters == c
        if spatial.sum() >= int(SPATIAL_FRAC * n):
            break
    split[idx[spatial]] = 'test_spatial'
    remaining &= split == 'train'

    labels = df['label'].to_numpy()
    for name, frac in [('test_random', RANDOM_FRAC), ('val', VAL_FRAC)]:
        idx = np.flatnonzero(remaining)
        _, held = train_test_split(idx, test_size=int(frac * n) / len(idx), random_state=SEED, stratify=labels[idx])
        split[held] = name
        remaining &= split == 'train'
    return split


def dedup(df):
    """One row per (species, latitude and longitude truncated to 4 decimals, date): the union of the phases,
    the metadata of the lowest observation id, and every observation that was merged."""
    df = df.sort_values(['observation_id', 'label'])
    df['lat_key'] = (df['latitude'].to_numpy(np.float32) * np.float32(1e4)).astype(np.int64)
    df['lon_key'] = (df['longitude'].to_numpy(np.float32) * np.float32(1e4)).astype(np.int64)
    group = df.groupby(['species', 'lat_key', 'lon_key', 'observed_on'], sort=False).ngroup().to_numpy()
    multi_label = np.zeros((group.max() + 1, 4), dtype=np.int8)
    multi_label[group, df['label'].to_numpy()] = 1
    df['group'] = group
    first = df.drop_duplicates('group').set_index('group').sort_index()
    lists = df.drop_duplicates(['group', 'observation_id']).groupby('group').agg(
        observation_ids=('observation_id', list), photo_ids=('photo_id', list),
        photo_urls=('photo_url', list), licenses=('license', list))
    rows = first[['species', 'taxon_id', 'latitude', 'longitude', 'observed_on', 'label']].join(lists)
    rows['multi_label'] = list(multi_label)
    return rows.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description='Split the records, merge duplicates within each split, and write the '
                                             'Pheno3M observation tables.')
    ap.add_argument('--records', required=True, help='output of 02_filter.py')
    ap.add_argument('--out_dir', required=True, help='writes <out_dir>/observations/<split>.parquet')
    args = ap.parse_args()
    df = pd.read_parquet(args.records)
    # As in the release, records are split first and merged within each split, so a (species, location, date)
    # whose records landed in different splits appears in each of them.
    df['split'] = assign_splits(df)
    out = Path(args.out_dir) / 'observations'
    out.mkdir(parents=True, exist_ok=True)
    for name, part in df.groupby('split', sort=False):
        rows = dedup(part.copy())
        rows = rows.assign(split=name, idx=np.arange(len(rows), dtype=np.int32))[COLUMNS]
        rows.to_parquet(out / f'{name}.parquet', index=False)
        print(f'{name:<13s} {len(part):>10,} records -> {len(rows):>10,} rows  {rows.species.nunique():>6,} species')


if __name__ == '__main__':
    main()
