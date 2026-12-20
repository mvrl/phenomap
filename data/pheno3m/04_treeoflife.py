import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# BioCLIP 2 was trained on TreeOfLife-200M (https://huggingface.co/datasets/imageomics/TreeOfLife-200M). Test rows
# with a photo in it are flagged, so results can also be reported on photos the image encoder has not seen.
TEST_SPLITS = ['test_random', 'test_spatial', 'test_species']


def treeoflife_photo_ids():
    """iNaturalist photo ids in the TreeOfLife-200M catalog (metadata only, ~14 GB)."""
    path = hf_hub_download('imageomics/TreeOfLife-200M', 'dataset/catalog.parquet', repo_type='dataset')
    catalog = pq.ParquetFile(path)
    ids = []
    for i in range(catalog.num_row_groups):
        url = catalog.read_row_group(i, columns=['source_url']).column(0)
        url = url.filter(pc.match_substring(url, 'inaturalist'))
        photo_id = pc.struct_field(pc.extract_regex(url, r'/photos/(?P<id>\d+)/'), [0])
        ids.append(pc.cast(photo_id.drop_null(), pa.int64()).to_numpy())
    return np.unique(np.concatenate(ids))


def main():
    ap = argparse.ArgumentParser(description='Add the in_treeoflife column to the observation tables.')
    ap.add_argument('--observations', required=True, help='folder of <split>.parquet from 03_splits.py')
    args = ap.parse_args()
    seen = treeoflife_photo_ids()
    for table in sorted(Path(args.observations).glob('*.parquet')):
        obs = pd.read_parquet(table)
        if table.stem in TEST_SPLITS:
            photos = obs['photo_ids'].explode()
            hit = pd.Series(np.isin(photos.to_numpy(np.int64), seen), index=photos.index)
            obs['in_treeoflife'] = hit.groupby(level=0).any()
            print(f'{table.stem}: {obs.in_treeoflife.sum():,} of {len(obs):,} rows in TreeOfLife-200M')
        else:
            obs['in_treeoflife'] = pd.Series(pd.NA, index=obs.index, dtype='boolean')
        obs.to_parquet(table, index=False)


if __name__ == '__main__':
    main()
