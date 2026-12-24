import argparse
from pathlib import Path
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from benchmarks.common import DEVICE, PHENO3M_SPLITS, codes, read_observations, read_visits

PROMPT = "a photo of {}."
BATCH = 256
GDD_BASE = 5.0  # degC


def load(model_id):
    """An open_clip model, e.g. hf-hub:imageomics/bioclip-2, with its tokenizer and its own photo transform."""
    model, _, preprocess = open_clip.create_model_and_transforms(model_id)
    return model.to(DEVICE).eval(), open_clip.get_tokenizer(model_id), preprocess


@torch.no_grad()
def encode_photos(model, preprocess, paths):
    out = []
    for i in range(0, len(paths), BATCH):
        images = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + BATCH]]).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            out.append(model.encode_image(images).half().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def encode_species(model, tokenizer, names):
    """Unit-norm text embeddings of PROMPT for each species name."""
    prompts = [PROMPT.format(name) for name in names]
    text = [model.encode_text(tokenizer(prompts[i:i + BATCH]).to(DEVICE)).float() for i in range(0, len(prompts), BATCH)]
    return F.normalize(torch.cat(text), dim=-1).cpu().numpy()


def ytd_gdd(climate, doy, chunk=200_000):
    """Year-to-date growing degree days: sum of max(tmean - 5 degC, 0) from 1 January to the observation day.
    The PRISM window is newest first, so these are its first `doy` days; missing days count as 0."""
    out = []
    for i in range(0, len(doy), chunk):
        daily = np.nan_to_num(np.maximum(np.array(climate[i:i + chunk, :, 3], dtype=np.float32) - GDD_BASE, 0))
        out.append(daily.cumsum(1)[np.arange(len(daily)), np.clip(doy[i:i + chunk], 1, 365) - 1])
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description="Embeddings of an open_clip model for the benchmarks: photo and "
                                     "species-name embeddings for Pheno3M; species name + growing degree days for USA-NPN.")
    parser.add_argument("--model", required=True, help="open_clip model, e.g. hf-hub:imageomics/bioclip-2")
    parser.add_argument("--targets", nargs="+", default=PHENO3M_SPLITS + ["usa_npn"])
    parser.add_argument("--photos", help="directory of <photo_id>.jpg (data/pheno3m/01_fetch_inat.py); for Pheno3M")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--features", default="features", help="output of the data/ scripts; for USA-NPN")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model, tokenizer, preprocess = load(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for target in args.targets:
        if target == "usa_npn":
            visits = read_visits(args.datasets, ["species", "observation_date"])
            names = visits["species"].to_numpy()
            text = encode_species(model, tokenizer, list(np.unique(names)))[codes(names)]
            doy = pd.to_datetime(visits["observation_date"]).dt.dayofyear.to_numpy()
            gdd = ytd_gdd(np.load(Path(args.features) / "usa_npn" / "climate.npy", mmap_mode="r"), doy)
            emb = {"field": np.concatenate([text, gdd[:, None]], axis=1).astype(np.float16)}
        else:
            obs = read_observations(args.datasets, target, ["species", "photo_ids"])
            names = obs["species"].to_numpy()
            emb = {"image": encode_photos(model, preprocess, [Path(args.photos) / f"{ids[0]}.jpg" for ids in obs["photo_ids"]]),
                   "field": encode_species(model, tokenizer, list(np.unique(names)))[codes(names)].astype(np.float16)}
        np.savez(out / f"{target}.npz", **emb)
        print(target, {k: v.shape for k, v in emb.items()}, flush=True)


if __name__ == "__main__":
    main()
