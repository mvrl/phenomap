# PhenoMap: Phenological Neural Fields for Ecological Mapping

Dan Cher, Brian Wei, Srikumar Sastry, Eric Xing, Phoenix Jarosz, Rowan Sandvig, Nathan Jacobs. ICLR 2027.

PhenoMap splits a plant photograph into two embeddings: one for the **species** and one for its **phenology** (vegetative, budding, flowering, fruiting). A field encoder predicts the same two embeddings without a photo, from the species name, the past year of daily weather ([PRISM](https://prism.oregonstate.edu)) and a location embedding ([AlphaEarth](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL)). PhenoMap is built on a frozen [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2).

## Install

```bash
git clone https://github.com/dcher95/phenomap.git
cd phenomap
pip install -r requirements.txt
```

## Usage

```python
from PIL import Image
from phenomap import load_phenomap

model = load_phenomap("dcher95/PhenoMap-L", device="cuda")

photo = model.encode_image([Image.open("plant.jpg")])
photo.species, photo.phenology            # [1, 576], [1, 192]

# climate: [B, 365, 7] daily PRISM (ppt, tmin, tmax, tmean, tdmean, vpdmax, vpdmin), newest day first
# alphaearth: [B, 64] AlphaEarth embedding of the location
field = model.encode_field(["Acer saccharum"], climate, alphaearth)
```

`data/context/` fetches the climate and AlphaEarth inputs for any location and date. To compare a field query with photos, the paper uses `0.9 * cos(species) + 0.1 * cos(phenology)`.

## Models

| Model | Trainable parameters | Weights |
|---|---|---|
| PhenoMap-S | 3.4M | [dcher95/PhenoMap-S](https://huggingface.co/dcher95/PhenoMap-S) |
| PhenoMap-L | 37.2M | [dcher95/PhenoMap-L](https://huggingface.co/dcher95/PhenoMap-L) |

PhenoMap-L is the model reported in the paper.

## Data

| Dataset | Contents | Build |
|---|---|---|
| [Pheno3M](https://huggingface.co/datasets/dcher95/Pheno3M) | 3.2M [iNaturalist](https://www.inaturalist.org) observations of 6,825 plant species with phenophase labels and photo links, splits, and 25 phenology concept ratings | `data/pheno3m/` |
| [Pheno3M-USA-NPN](https://huggingface.co/datasets/dcher95/Pheno3M-USA-NPN) | 3.8M [USA National Phenology Network](https://www.usanpn.org) visits with 13 phenophase labels | `data/usa_npn/` |

The datasets hold links to the photos, not the photos themselves. `data/` downloads them and computes every model input.

## Training and evaluation

- `train/`: train PhenoMap-S or PhenoMap-L (see `train/README.md`).
- `eval/`: reproduce the paper's tables (see `eval/README.md`).

## Citation

```bibtex
@inproceedings{cher2027phenomap,
  title     = {PhenoMap: Phenological Neural Fields for Ecological Mapping},
  author    = {Cher, Dan and Wei, Brian and Sastry, Srikumar and Xing, Eric and Jarosz, Phoenix and Sandvig, Rowan and Jacobs, Nathan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
