import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data.context.prism import on_grid

# iNaturalist "Plant Phenology" values -> Pheno3M phases (vegetative, budding, flowering, fruiting).
PHASE = {21: 0, 15: 1, 13: 2, 14: 3}
FIRST_YEAR, LAST_YEAR = 2013, 2025
MIN_RECORDS = 30


def log(stage, df):
    print(f'{stage:<40s} rows={len(df):>10,}  observations={df.observation_id.nunique():>10,}  '
          f'species={df.species.nunique():>6,}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Filter raw iNaturalist phenology records.')
    ap.add_argument('--records', required=True, help='output of 01_fetch_inat.py')
    ap.add_argument('--prism_grid', required=True, help='any daily PRISM 800 m raster, used as the CONUS land mask')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.records)
    df['observed_on'] = pd.to_datetime(df['observed_on']).dt.date
    df['label'] = df['pheno_label'].map(PHASE).astype(np.int8)
    log('records (observation x phenology value)', df)
    df = df[pd.to_datetime(df['observed_on']).dt.year.between(FIRST_YEAR, LAST_YEAR)]
    log(f'observed {FIRST_YEAR}-{LAST_YEAR}', df)
    df = df[on_grid(df['latitude'].to_numpy(), df['longitude'].to_numpy(), args.prism_grid)]
    log('on the PRISM CONUS grid', df)
    df = df[df.groupby('species')['observation_id'].transform('size') >= MIN_RECORDS]
    log(f'species with >= {MIN_RECORDS} records', df)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns='pheno_label').to_parquet(args.out, index=False)


if __name__ == '__main__':
    main()
