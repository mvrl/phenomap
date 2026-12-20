import argparse
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from data.context import alphaearth, prism


def main():
    ap = argparse.ArgumentParser(description='PRISM and AlphaEarth features, row-aligned to the observation tables.')
    ap.add_argument('--observations', required=True, help='folder of <split>.parquet from 03_splits.py')
    ap.add_argument('--prism_dir', required=True, help='daily rasters from `python -m data.context.prism`')
    ap.add_argument('--features_dir', required=True, help='writes <features_dir>/pheno3m/<split>/{climate,alphaearth}.npy')
    ap.add_argument('--ee_project', help='Google Cloud project registered for Earth Engine')
    args = ap.parse_args()
    ee.Initialize(project=args.ee_project)
    for table in sorted(Path(args.observations).glob('*.parquet')):
        obs = pd.read_parquet(table, columns=['latitude', 'longitude', 'observed_on'])
        lat, lon, dates = obs['latitude'].to_numpy(), obs['longitude'].to_numpy(), pd.to_datetime(obs['observed_on'])
        out = Path(args.features_dir) / 'pheno3m' / table.stem
        out.mkdir(parents=True, exist_ok=True)
        # climate.npy [N, 365, 7]: index k = k days before the observation date (index 0 = the observation day).
        n_invalid = prism.save_windows(lat, lon, dates, args.prism_dir, out / 'climate.npy')
        emb, valid = alphaearth.embeddings(lat, lon, dates.dt.year.to_numpy())
        np.save(out / 'alphaearth.npy', emb)
        print(f'{table.stem}: {len(obs):,} rows, {n_invalid:,} without climate, {int((~valid).sum()):,} without AlphaEarth')


if __name__ == '__main__':
    main()
