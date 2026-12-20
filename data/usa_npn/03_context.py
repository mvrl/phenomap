import argparse
from pathlib import Path

import ee
import numpy as np
import pandas as pd

from data.context import alphaearth, prism


def main():
    ap = argparse.ArgumentParser(description='PRISM and AlphaEarth features, row-aligned to the visits table.')
    ap.add_argument('--visits', required=True, help='visits.parquet from 02_visits.py')
    ap.add_argument('--prism_dir', required=True, help='daily rasters from `python -m data.context.prism`')
    ap.add_argument('--features_dir', required=True,
                    help='writes <features_dir>/usa_npn/{climate,alphaearth,alphaearth_valid}.npy')
    ap.add_argument('--ee_project', help='Google Cloud project registered for Earth Engine')
    args = ap.parse_args()
    ee.Initialize(project=args.ee_project)
    visits = pd.read_parquet(args.visits, columns=['latitude', 'longitude', 'observation_date'])
    lat, lon = visits['latitude'].to_numpy(), visits['longitude'].to_numpy()
    dates = pd.to_datetime(visits['observation_date'])
    out = Path(args.features_dir) / 'usa_npn'
    out.mkdir(parents=True, exist_ok=True)
    # climate.npy [N, 365, 7]: index k = k days before the observation date (index 0 = the observation day).
    n_invalid = prism.save_windows(lat, lon, dates, args.prism_dir, out / 'climate.npy')
    emb, valid = alphaearth.embeddings(lat, lon, dates.dt.year.to_numpy())
    np.save(out / 'alphaearth.npy', emb)
    np.save(out / 'alphaearth_valid.npy', valid)
    print(f'{len(visits):,} visits, {n_invalid:,} without climate, {int((~valid).sum()):,} without AlphaEarth')


if __name__ == '__main__':
    main()
