import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from phenomap.image import BIOCLIP_DIM, PREPROCESS, load_bioclip


class Photos(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.paths[i] is None:
            return torch.zeros(3, 224, 224), False
        return PREPROCESS(Image.open(self.paths[i]).convert('RGB')), True


@torch.no_grad()
def encode(paths, model, device, batch_size, workers):
    """[N, 768] raw (unnormalized) BioCLIP 2 image features in float16; NaN where the photo is missing."""
    out = np.full((len(paths), BIOCLIP_DIM), np.nan, dtype=np.float16)
    start = 0
    for images, present in DataLoader(Photos(paths), batch_size=batch_size, num_workers=workers):
        features = model.encode_image(images.to(device)).float().cpu().numpy()
        rows = np.arange(start, start + len(images))[present.numpy()]
        out[rows] = features[present.numpy()]
        start += len(images)
    return out


def main():
    ap = argparse.ArgumentParser(description='BioCLIP 2 image features, row-aligned to the observation tables.')
    ap.add_argument('--observations', required=True, help='folder of <split>.parquet')
    ap.add_argument('--photo_dir', required=True, help='photos from `01_fetch_inat.py --from_release`')
    ap.add_argument('--features_dir', required=True, help='writes <features_dir>/pheno3m/<split>/bioclip.npy')
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, _ = load_bioclip(device)
    files = {int(p.stem): p for p in Path(args.photo_dir).iterdir()}
    for table in sorted(Path(args.observations).glob('*.parquet')):
        obs = pd.read_parquet(table, columns=['photo_ids'])
        paths = [files.get(ids[0]) for ids in obs['photo_ids']]  # a row is represented by its first photo
        features = encode(paths, model, device, args.batch_size, args.workers)
        out = Path(args.features_dir) / 'pheno3m' / table.stem
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'bioclip.npy', features)
        print(f'{table.stem}: {len(obs):,} rows, {sum(p is None for p in paths):,} without a photo')


if __name__ == '__main__':
    main()
