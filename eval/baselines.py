import argparse
from pathlib import Path
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from phenomap import PREPROCESS
from eval.common import DEVICE, codes, read_observations

MODELS = {
    "bioclip": "hf-hub:imageomics/bioclip",                   # https://huggingface.co/imageomics/bioclip
    "bioclip-2": "hf-hub:imageomics/bioclip-2",               # https://huggingface.co/imageomics/bioclip-2
    "biotrove-clip": "hf-hub:Arboretum/BT-CLIP-O",            # https://huggingface.co/Arboretum/BT-CLIP-O
    "taxabind": "hf-hub:MVRL/taxabind-vit-b-16",              # https://huggingface.co/MVRL/taxabind-vit-b-16
    "rcme": "hf-hub:MVRL/rcme-tol-vit-base-patch16",          # https://huggingface.co/MVRL/rcme-tol-vit-base-patch16
}
BATCH = 256


def load(name):
    """Model, tokenizer and photo transform. As in the paper, BioCLIP uses its own open_clip preprocessing and the
    other models PhenoMap's (resize 256, centre crop 224, ImageNet statistics)."""
    model, _, preprocess = open_clip.create_model_and_transforms(MODELS[name])
    transform = preprocess if name == "bioclip" else PREPROCESS
    return model.to(DEVICE).eval(), open_clip.get_tokenizer(MODELS[name]), transform


@torch.no_grad()
def encode_photos(model, transform, paths):
    """Image features in fp16."""
    out = []
    for i in range(0, len(paths), BATCH):
        images = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths[i:i + BATCH]]).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            out.append(model.encode_image(images).half().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def encode_species(model, tokenizer, names):
    """Unit-norm text features of the bare species names, the query the paper uses."""
    text = [model.encode_text(tokenizer(names[i:i + BATCH]).to(DEVICE)).float()
            for i in range(0, len(names), BATCH)]
    return F.normalize(torch.cat(text), dim=-1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Baseline embeddings in the layout embed.py writes.")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--photos", required=True, help="directory of <photo_id>.jpg (see data/pheno3m)")
    parser.add_argument("--datasets", default="datasets")
    parser.add_argument("--splits", nargs="+", default=["test_random", "test_spatial", "test_species"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model, tokenizer, transform = load(args.model)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        obs = read_observations(args.datasets, split, ["species", "photo_ids"])
        image = encode_photos(model, transform, [Path(args.photos) / f"{ids[0]}.jpg" for ids in obs["photo_ids"]])
        names = obs["species"].to_numpy()
        field = encode_species(model, tokenizer, list(np.unique(names)))[codes(names)]
        np.savez(Path(args.out) / f"{split}.npz", image=image, field=field.astype(np.float16))
        print(split, image.shape, field.shape, flush=True)


if __name__ == "__main__":
    main()
