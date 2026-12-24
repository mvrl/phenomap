import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Cleaning follows USA-NPN's guidance (Rosemartin et al. 2018; rnpn "Data Cleaning" vignette,
# https://rdrr.io/cran/rnpn/f/vignettes/VII_data_cleaning.Rmd).
CONFLICTS = ['OneObserver-StatusConflict', 'MultiObserver-StatusConflict']
SENTINELS = [-9999, -7777]
PRIOR_NO_DAYS = 14
N_CLASSES = 13
LABELS = [f'label_{c}' for c in range(1, N_CLASSES + 1)]
CONUS_LAT, CONUS_LON = (24.5, 49.5), (-125.0, -66.0)  # PRISM coverage
COLUMNS = ['observation_id', 'site_id', 'latitude', 'longitude', 'species_id', 'kingdom', 'individual_id',
           'phenophase_id', 'observation_date', 'phenophase_status', 'observed_status_conflict_flag', 'partner_group']


def log(stage, df):
    print(f'{stage:<36s} rows={len(df):>11,}  species={df.species_id.nunique():>5,}  '
          f'individuals={df.individual_id.nunique():>7,}', flush=True)


def load(raw_dir):
    parts = []
    for path in sorted(raw_dir.glob('status_*.json.gz')):
        parts.append(pd.DataFrame(json.loads(gzip.decompress(path.read_bytes()))).reindex(columns=COLUMNS))
    df = pd.concat(parts, ignore_index=True)
    for c in ['observation_id', 'site_id', 'latitude', 'longitude', 'species_id', 'individual_id', 'phenophase_id',
              'phenophase_status']:
        df[c] = pd.to_numeric(df[c])
    df['observation_date'] = pd.to_datetime(df['observation_date'])
    return df


def prior_no(df):
    """Keep every "no"; keep a "yes" only if the same individual and phenophase had a "no" on an earlier date at
    most 14 days before (so the onset was observed)."""
    keys = ['individual_id', 'phenophase_id']
    yes = df.loc[df['phenophase_status'] == 1, keys + ['observation_date']].reset_index().sort_values('observation_date')
    no = (df.loc[df['phenophase_status'] == 0, keys + ['observation_date']].drop_duplicates()
          .rename(columns={'observation_date': 'no_date'}).sort_values('no_date'))
    m = pd.merge_asof(yes, no, left_on='observation_date', right_on='no_date', by=keys, direction='backward',
                      allow_exact_matches=False)
    keep = df['phenophase_status'] != 1
    keep[m.loc[(m['observation_date'] - m['no_date']).dt.days <= PRIOR_NO_DAYS, 'index']] = True
    return df[keep]


def main():
    ap = argparse.ArgumentParser(description='Clean USA-NPN records and pivot them to one row per visit.')
    ap.add_argument('--raw_dir', required=True, help='output of 01_pull.py')
    ap.add_argument('--out_dir', required=True, help='writes <out_dir>/visits/visits.parquet')
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)

    df = load(raw_dir)
    log('raw records (all kingdoms)', df)
    df = df.drop_duplicates('observation_id')
    log('unique observation_id', df)
    df = df[df['kingdom'] == 'Plantae']
    log('plants', df)
    df = df[df['phenophase_status'] != -1]
    log('drop status -1 (uncertain)', df)
    df = df[~df['observed_status_conflict_flag'].isin(CONFLICTS)]
    log('drop status conflicts', df)
    df = df[df['latitude'].notna() & df['longitude'].notna() & ~df['latitude'].isin(SENTINELS)
            & ~df['longitude'].isin(SENTINELS)]
    log('drop missing coordinates', df)
    df = prior_no(df)
    log(f'"yes" with a prior "no" within {PRIOR_NO_DAYS} d', df)
    phase_class = {p['phenophase_id']: p['pheno_class_id'] for p in json.loads((raw_dir / 'phenophases.json').read_text())
                   if p['pheno_class_id'] in range(1, N_CLASSES + 1)}
    df = df[df['phenophase_id'].isin(phase_class)]
    df = df.assign(pheno_class_id=df['phenophase_id'].map(phase_class))
    log('phenophases with a plant class (1-13)', df)
    df = df[df['latitude'].between(*CONUS_LAT) & df['longitude'].between(*CONUS_LON)]
    log('CONUS bounding box', df)

    # One row per (individual, date); label_c = 1 if any phenophase of class c was "yes", 0 if all were "no",
    # missing if none was observed.
    labels = (df.groupby(['individual_id', 'observation_date', 'pheno_class_id'])['phenophase_status'].max()
              .unstack().reindex(columns=range(1, N_CLASSES + 1)).set_axis(LABELS, axis=1).astype('Int8'))
    # partner_group is the observer group (e.g. NEON field technicians); -9999 (no group) becomes missing.
    df = df.assign(partner_group=df['partner_group'].where(df['partner_group'].astype(str) != '-9999'))
    meta = (df.sort_values('observation_id').groupby(['individual_id', 'observation_date'])
            [['site_id', 'species_id', 'latitude', 'longitude', 'partner_group']].first())
    visits = meta.join(labels).reset_index()

    species = pd.DataFrame(json.loads((raw_dir / 'species.json').read_text()))
    name = dict(zip(species['species_id'], species['genus'] + ' ' + species['species']))
    applicable = np.zeros((species['species_id'].max() + 1, N_CLASSES), dtype=bool)
    for s in json.loads((raw_dir / 'phenophases_for_species.json').read_text()):
        for p in s['phenophases']:
            if p['phenophase_id'] in phase_class:
                applicable[s['species_id'], phase_class[p['phenophase_id']] - 1] = True
    ids = visits['species_id'].to_numpy()
    visits = visits.assign(idx=np.arange(len(visits), dtype=np.int32), species=visits['species_id'].map(name),
                           observation_date=visits['observation_date'].dt.date, applicable=list(applicable[ids]))
    visits = visits[['idx', 'individual_id', 'site_id', 'species_id', 'species', 'latitude', 'longitude',
                     'observation_date', 'partner_group'] + LABELS + ['applicable']]
    out = Path(args.out_dir) / 'visits'
    out.mkdir(parents=True, exist_ok=True)
    visits.to_parquet(out / 'visits.parquet', index=False)
    print(f'visits (individual x date)           rows={len(visits):>11,}  species={visits.species_id.nunique():>5,}')


if __name__ == '__main__':
    main()
