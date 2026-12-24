import argparse
import gzip
import json
from pathlib import Path

import pandas as pd
import requests

# USA National Phenology Network data services (https://www.usanpn.org/data/data_services): Status & Intensity
# records, as rnpn::npn_download_status_data() fetches them, one month per request.
API = 'https://services.usanpn.org/npn_portal'
REQUEST_SRC = 'phenomap'


def get(session, path, params=None):
    r = session.get(f'{API}/{path}', params=params, timeout=600)
    r.raise_for_status()
    return r.json()


def pull(start, end, raw_dir, session):
    """Write <raw_dir>/status_YYYY-MM.json.gz (all kingdoms) for every month in [start, end]; existing months
    are skipped, so an interrupted pull can be resumed."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    for month in pd.period_range(start, end, freq='M'):
        path = raw_dir / f'status_{month}.json.gz'
        if path.exists():
            continue
        first, last = max(month.start_time, start), min(month.end_time.normalize(), end)
        params = {'request_src': REQUEST_SRC, 'start_date': f'{first:%Y-%m-%d}', 'end_date': f'{last:%Y-%m-%d}',
                  'climate_data': 0, 'additional_field[1]': 'Observed_Status_Conflict_Flag',
                  'additional_field[2]': 'Partner_Group'}
        r = session.post(f'{API}/observations/getObservations.json', data=params, timeout=3600)
        r.raise_for_status()
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(r.content))
        tmp.replace(path)
        print(f'{month}: {len(r.content) / 1e6:.0f} MB', flush=True)


def pull_metadata(date, raw_dir, session):
    """Species names, the phenophase -> class map, and the phenophases each species is monitored for."""
    species = get(session, 'species/getSpecies.json')
    ids = [s['species_id'] for s in species]
    monitored = []
    for i in range(0, len(ids), 50):
        params = {f'species_id[{j + 1}]': s for j, s in enumerate(ids[i:i + 50])}
        monitored += get(session, 'phenophases/getPhenophasesForSpecies.json', {**params, 'date': date})
    (raw_dir / 'species.json').write_text(json.dumps(species))
    (raw_dir / 'phenophases.json').write_text(json.dumps(get(session, 'phenophases/getPhenophases.json')))
    (raw_dir / 'phenophases_for_species.json').write_text(json.dumps(monitored))


def main():
    ap = argparse.ArgumentParser(description='Pull USA-NPN Status & Intensity records and their metadata.')
    ap.add_argument('--raw_dir', required=True)
    ap.add_argument('--start', default='2013-01-01')
    ap.add_argument('--end', default='2025-12-31')
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers['User-Agent'] = 'phenomap-data/1.0'
    pull_metadata(args.end, raw_dir, session)
    pull(args.start, args.end, raw_dir, session)


if __name__ == '__main__':
    main()
