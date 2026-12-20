import argparse
import time
from pathlib import Path

import pandas as pd
import requests

# iNaturalist API v1 (https://api.inaturalist.org/v1/docs/). Keep to the recommended practices
# (https://www.inaturalist.org/pages/api+recommended+practices): about one request per second, and under
# 5 GB of photos per hour from iNaturalist's own servers.
API = 'https://api.inaturalist.org/v1/observations'
HEADERS = {'User-Agent': 'phenomap-data/1.0'}
PLANTAE, UNITED_STATES = 47126, 1
PLANT_PHENOLOGY = 12  # annotation term "Plant Phenology"
PHENOLOGY_VALUES = {13: 'flowering', 14: 'fruiting', 15: 'flower budding', 21: 'no evidence of flowering'}
BELOW_SPECIES = {'species', 'subspecies', 'variety', 'form'}


def to_row(obs, value):
    taxon, photo = obs['taxon'], obs['photos'][0]
    lon, lat = obs['geojson']['coordinates']
    return {
        'observation_id': obs['id'],
        'observed_on': obs['observed_on'],
        'latitude': lat,
        'longitude': lon,
        'taxon_id': taxon['id'],
        # Species-level name; taxa without one (hybrids, genus-level records) are grouped as 'unknown'.
        'species': ' '.join(taxon['name'].split()[:2]) if taxon['rank'] in BELOW_SPECIES else 'unknown',
        'license': obs['license_code'].upper() if obs['license_code'] else 'all-rights-reserved',
        'photo_id': photo['id'],
        'photo_url': photo['url'].replace('/square.', '/medium.'),
        'pheno_label': value,
    }


def fetch_records(start, end, max_rows, delay):
    """One row per (observation, phenology value) for research-grade plant observations in the US that carry a
    "Plant Phenology" annotation, as in an iNaturalist export filtered on each annotation value."""
    session = requests.Session()
    session.headers.update(HEADERS)
    rows = []
    for value, name in PHENOLOGY_VALUES.items():
        id_above, n = 0, 0
        while max_rows is None or n < max_rows:
            params = {'quality_grade': 'research', 'taxon_id': PLANTAE, 'place_id': UNITED_STATES,
                      'term_id': PLANT_PHENOLOGY, 'term_value_id': value, 'd1': start, 'd2': end, 'photos': 'true',
                      'order_by': 'id', 'order': 'asc', 'id_above': id_above, 'per_page': 200}
            r = session.get(API, params=params, timeout=120)
            r.raise_for_status()
            results = r.json()['results']
            if not results:
                break
            kept = [to_row(obs, value) for obs in results if obs['geojson'] and obs['photos'] and obs['observed_on']]
            kept = kept[:max_rows - n] if max_rows else kept
            rows += kept
            n += len(kept)
            id_above = results[-1]['id']
            print(f'{name}: {n:,} rows', flush=True)
            time.sleep(delay)
    return pd.DataFrame(rows)


def fetch_photos(observations, photo_dir, max_photos, delay):
    """Download the photos listed in a Pheno3M observations folder to <photo_dir>/<photo_id>.jpg (some are PNG or
    GIF; image readers go by content, not extension)."""
    tables = [pd.read_parquet(p, columns=['photo_ids', 'photo_urls']) for p in sorted(Path(observations).glob('*.parquet'))]
    photos = pd.concat(tables).explode(['photo_ids', 'photo_urls']).drop_duplicates('photo_ids')
    photo_dir = Path(photo_dir)
    photo_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    missing = 0
    for photo_id, url in list(zip(photos['photo_ids'], photos['photo_urls']))[:max_photos]:
        path = photo_dir / f'{photo_id}.jpg'
        if path.exists():
            continue
        r = session.get(url, timeout=60)
        if r.status_code in (403, 404):  # deleted or made private since the export
            missing += 1
            continue
        r.raise_for_status()
        path.write_bytes(r.content)
        time.sleep(delay)
    print(f'{missing} photos no longer available')


def main():
    ap = argparse.ArgumentParser(description='Fetch iNaturalist phenology records, or the photos of a released table.')
    ap.add_argument('--out', help='parquet of raw records')
    ap.add_argument('--start', default='2013-01-01')
    ap.add_argument('--end', default='2025-12-31')
    ap.add_argument('--from_release', help='a Pheno3M observations folder: download its photos instead')
    ap.add_argument('--photo_dir', help='where photos go (with --from_release)')
    ap.add_argument('--max_rows', type=int, help='stop early: rows per phenology value, or photos')
    ap.add_argument('--delay', type=float, default=1.0, help='seconds between requests')
    args = ap.parse_args()
    if args.from_release:
        fetch_photos(args.from_release, args.photo_dir, args.max_rows, args.delay)
        return
    df = fetch_records(args.start, args.end, args.max_rows, args.delay)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f'{len(df):,} rows, {df.observation_id.nunique():,} observations -> {args.out}')


if __name__ == '__main__':
    main()
