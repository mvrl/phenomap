# PhenoMap: Phenological Neural Fields for Ecological Mapping

<div align="center">

<a href="#"><img src="https://img.shields.io/badge/Paper-ICLR_2027-b31b1b" alt="Paper"></a>
<a href="https://huggingface.co/MVRL/PhenoMap-L"><img src="https://img.shields.io/badge/Model-Hugging_Face-ffd21e" alt="Model"></a>
<a href="https://huggingface.co/datasets/MVRL/Pheno3M"><img src="https://img.shields.io/badge/Pheno3M-Hugging_Face-ffd21e" alt="Pheno3M"></a>
<a href="https://huggingface.co/datasets/MVRL/Pheno3M-USA-NPN"><img src="https://img.shields.io/badge/Pheno3M--USA--NPN-Hugging_Face-ffd21e" alt="Pheno3M-USA-NPN"></a>

<img src="images/teaser.png" width="85%">

**Daniel Cher<sup>\*</sup>, Brian Wei<sup>\*</sup>, Srikumar Sastry, Eric Xing, Phoenix Jarosz, Rowan Sandvig, Nathan Jacobs**

Washington University in St. Louis

<sup>\*</sup>Equal contribution

</div>

---

## 📢 News

- **2026.12**: PhenoMap is accepted to ICLR 2027. Code, models and datasets are released.

## 📖 Abstract

Foundation models in scientific domains have predominantly organized representations around a single dominant axis of supervision. In biology, this axis has been species identity, typically captured via image–text contrastive pretraining or multimodal systems that use species as the binding modality. Yet for plants, visual appearance changes dynamically across developmental stages, a process known as *phenology*, making species an incomplete signature. Dedicated phenology models reduce this variability to narrow classification targets, while standard taxonomic foundation models encode species identity with bias to phenophases overrepresented in training distributions. To close this gap, we introduce **PhenoMap**, a multimodal model that leverages time, location, climate, and species to produce factorized species and phenology embeddings aligned with plant imagery. To train and benchmark our model, we curate **Pheno3M**, pairing citizen-science plant imagery and phenophase annotations with per-observation climate histories and satellite-derived environmental features, and an external benchmark of standardized USA-NPN survey records. We extensively evaluate PhenoMap on new phenological benchmarks built from Pheno3M, where it excels on compositional species × phenophase and fine-grained phenophase retrieval. We further demonstrate its utility by qualitatively showing phenological processes emerging when the spatiotemporal field is queried as a map, and evaluating those learned embeddings on USA-NPN survey records.

![PhenoMap architecture](images/architecture.png)

## 🛠 Installation

```bash
git clone https://github.com/mvrl/phenomap.git
cd phenomap
pip install -r requirements.txt
```

Data, training and benchmark sections list extra packages necessary.

## 🚀 Inference

```python
import numpy as np
from PIL import Image
from phenomap import load_phenomap

model = load_phenomap("MVRL/PhenoMap-L", device="cuda")

photo = model.encode_image([Image.open("examples/acer_saccharum.jpg")])   # a fruiting Acer saccharum
photo.species, photo.phenology            # [1, 576], [1, 192]

# climate: [B, 365, 7] daily PRISM (ppt, tmin, tmax, tmean, tdmean, vpdmax, vpdmin), newest day first
# alphaearth: [B, 64] AlphaEarth embedding of the location
example = np.load("examples/acer_saccharum.npz")   # four Acer saccharum observations, one per phenophase
field = model.encode_field(example["species"], example["climate"], example["alphaearth"])
field.species, field.phenology            # [4, 576], [4, 192]
```

`data/context/` fetches the climate and AlphaEarth inputs for any location and date. To compare a field query with photos, use `0.9 * cos(species) + 0.1 * cos(phenology)`.

| Model | Trainable parameters | Weights |
|---|---|---|
| PhenoMap-S | 3.4M | [MVRL/PhenoMap-S](https://huggingface.co/MVRL/PhenoMap-S) |
| PhenoMap-L | 37.2M | [MVRL/PhenoMap-L](https://huggingface.co/MVRL/PhenoMap-L) |

## 📦 Data

| Dataset | Contents |
|---|---|
| [Pheno3M](https://huggingface.co/datasets/MVRL/Pheno3M) | 3.2M [iNaturalist](https://www.inaturalist.org) observations of 6,825 plant species with phenophase labels, photo links, splits and 25 phenological concept ratings |
| [Pheno3M-USA-NPN](https://huggingface.co/datasets/MVRL/Pheno3M-USA-NPN) | 3.8M [USA National Phenology Network](https://www.usanpn.org) plant visits with 13 phenophase labels |

Run every step below from the repository root.

```bash
pip install pandas pyarrow requests rasterio scikit-learn earthengine-api
```

**Model inputs.** Download the datasets, then compute the photo, weather and location inputs:

```bash
huggingface-cli download MVRL/Pheno3M --repo-type dataset --local-dir datasets/Pheno3M
huggingface-cli download MVRL/Pheno3M-USA-NPN --repo-type dataset --local-dir datasets/Pheno3M-USA-NPN
python -m data.context.prism --start 2012-01-02 --end 2025-12-31 --prism_dir prism
python -m data.pheno3m.01_fetch_inat --from_release datasets/Pheno3M/observations --photo_dir photos
python -m data.pheno3m.05_context --observations datasets/Pheno3M/observations --prism_dir prism --features_dir features --ee_project <project>
python -m data.pheno3m.06_bioclip --observations datasets/Pheno3M/observations --photo_dir photos --features_dir features
python -m data.usa_npn.03_context --visits datasets/Pheno3M-USA-NPN/visits/visits.parquet --prism_dir prism --features_dir features --ee_project <project>
```

These write arrays row-aligned to the dataset tables in `features/`: `bioclip.npy` ([BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) photo features), `climate.npy` (the 365 days of [PRISM](https://prism.oregonstate.edu) weather up to the observation date, newest first) and `alphaearth.npy` ([AlphaEarth](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) embedding of the location). AlphaEarth needs an [Earth Engine account](https://developers.google.com/earth-engine/guides/access). The same AlphaEarth embeddings can also be downloaded from [Source Cooperative](https://source.coop/tge-labs/aef).

**Rebuilding the datasets.** Both datasets are built from their public sources:

```bash
python -m data.pheno3m.01_fetch_inat --out work/records.parquet
python -m data.pheno3m.02_filter --records work/records.parquet --prism_grid prism/20200101/prism_tmean_us_30s_20200101.tif --out work/filtered.parquet
python -m data.pheno3m.03_splits --records work/filtered.parquet --out_dir datasets/Pheno3M
python -m data.pheno3m.04_treeoflife --observations datasets/Pheno3M/observations
python -m data.pheno3m.07_concepts --observations datasets/Pheno3M/observations --photo_dir photos --out_dir datasets/Pheno3M   # after the photos

python -m data.usa_npn.01_pull --raw_dir work/npn
python -m data.usa_npn.02_visits --raw_dir work/npn --out_dir datasets/Pheno3M-USA-NPN
python -m data.usa_npn.03_context --visits datasets/Pheno3M-USA-NPN/visits/visits.parquet --prism_dir prism --features_dir features --ee_project <project>
python -m data.usa_npn.04_splits --visits datasets/Pheno3M-USA-NPN/visits/visits.parquet --features_dir features
```

Pheno3M takes research-grade [iNaturalist](https://api.inaturalist.org/v1/docs/) plant observations with a phenology annotation. The steps filter and split them, flag photos in [TreeOfLife-200M](https://huggingface.co/datasets/imageomics/TreeOfLife-200M), and rate 25 phenological concepts with [InternVL3-38B](https://huggingface.co/OpenGVLab/InternVL3-38B) (`pip install transformers bitsandbytes`). Pheno3M-USA-NPN cleans [USA-NPN](https://www.usanpn.org/data/data_services) Status & Intensity records into one row per plant visit and adds random, spatial and temporal splits. 

## 🏋️ Training

```bash
pip install lightning pyyaml pyarrow
python train/train.py --config train/config_l.yaml \
    --features features/pheno3m/train \
    --observations datasets/Pheno3M/observations/train.parquet \
    --out outputs/PhenoMap-L
python train/export.py outputs/PhenoMap-L/checkpoints/last.ckpt outputs/PhenoMap-L/export
```

`load_phenomap("outputs/PhenoMap-L/export")` loads the result. Use `config_s.yaml` for PhenoMap-S. 

## 📊 Benchmarks

The benchmarks score embeddings read from files, so any model can be evaluated. `embed.py` writes PhenoMap's embeddings, and `baselines.py` writes those of an [open_clip](https://github.com/mlfoundations/open_clip) model.

- `pheno3m.py`: retrieval on the Pheno3M random and spatial test splits, from a photo or from the field. It scores species + phenophase retrieval (Recall@5, Recall@10, mAP) and phenological concept retrieval (NDCG@5).
- `usa_npn.py`: predicts which phenophases are active at a USA-NPN plant visit from its embedding, and reports macro AP against the number of training visits. `--partner_group` keeps one observer group, e.g. NEON.

Embeddings are `.npz` files row-aligned to the dataset tables: `test_random.npz` and `test_spatial.npz` hold `image` and `field` (and optionally `image_phenology` and `field_phenology`), and `usa_npn.npz` holds `field`.

```bash
pip install pandas pyarrow scikit-learn
python -m benchmarks.embed --out outputs/embeddings/PhenoMap-L   # reads datasets/ and features/
python -m benchmarks.pheno3m --embeddings outputs/embeddings/PhenoMap-L --out outputs/results/PhenoMap-L/pheno3m.json
python -m benchmarks.usa_npn --embeddings outputs/embeddings/PhenoMap-L --out outputs/results/PhenoMap-L/usa_npn.json
```

## 🙏 Acknowledgements

This research used the TGI RAILs advanced compute and data resource, which is supported by the National Science Foundation (award OAC-2232860) and the Taylor Geospatial Institute. This work is also supported by the Ann W. and Spencer T. Olin-Chancellor's Fellowship at Washington University in St. Louis and by the AI-ACCESS National Research Traineeship, funded by the National Science Foundation (award DGE-2244165).

Pheno3M comes from observations shared by the [iNaturalist](https://www.inaturalist.org) community, and its photos keep their owners' licences. The example photo is by Sandy Wolkenberg ([CC BY](https://creativecommons.org/licenses/by/4.0/), [iNaturalist observation 174776297](https://www.inaturalist.org/observations/174776297)). Pheno3M-USA-NPN comes from [USA National Phenology Network](https://www.usanpn.org) data ([doi:10.5066/F78S4N1V](https://doi.org/10.5066/F78S4N1V)).

## 🌟 Citation

If you find PhenoMap useful, please cite:

```bibtex
@inproceedings{cher2027phenomap,
  title     = {PhenoMap: Phenological Neural Fields for Ecological Mapping},
  author    = {Cher, Daniel and Wei, Brian and Sastry, Srikumar and Xing, Eric and Jarosz, Phoenix and Sandvig, Rowan and Jacobs, Nathan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
