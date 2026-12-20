# Training

```bash
pip install lightning pyyaml pyarrow   # on top of ../requirements.txt
python train/train.py --config train/config_l.yaml \
    --features features/pheno3m/train \
    --observations Pheno3M/observations/train.parquet \
    --out outputs/PhenoMap-L
python train/export.py outputs/PhenoMap-L/checkpoints/epoch=689.ckpt outputs/PhenoMap-L/export
```

`phenomap.load_phenomap("outputs/PhenoMap-L/export")` loads the result. Training uses one GPU in bfloat16. For PhenoMap-S use `config_s.yaml` and `epoch=344.ckpt`: these are the checkpoints released as PhenoMap-L and PhenoMap-S.

## Data

`--observations` is the Pheno3M observation table; training reads its `species` and `label` (phenophase 0-3: vegetative, budding, flowering, fruiting) columns. `--features` holds three arrays, row-aligned to it and made with the scripts in [`data/`](../data):

- `bioclip.npy` [N, 768]: raw [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) image features (fp16).
- `climate.npy` [N, 365, 7]: raw daily [PRISM](https://prism.oregonstate.edu) ppt, tmin, tmax, tmean, tdmean, vpdmax, vpdmin, newest first: index k is k days before the observation date.
- `alphaearth.npy` [N, 64]: [AlphaEarth](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) embedding of the location.

Species text embeddings (BioCLIP 2, bare binomial) are computed on the first run and cached in `<out>/species_embeddings.pt`.

## Recipe

loss = L_recon + w (L_species + L_phenology), with w = 0 for the first `align_start` epochs, then a linear ramp to 4 over `align_warmup` epochs.

- `L_recon`: a decoder reconstructs the BioCLIP 2 feature from the species and phenology embeddings.
- `L_species`: symmetric InfoNCE between image and field species embeddings (temperature 0.07); it does not update the shared image trunk.
- `L_phenology`: contrastive loss over the image and field phenology embeddings (temperature 0.1). The positive is the cross-modal pair, other rows of the same phase are masked, adjacent phases are negatives with weight 0.8 and the opposite phase with weight 1.
- PhenoMap-L only: species dropout replaces the field encoder's species condition with a learned null embedding, with probability 0.1 at `align_start` rising to 0.3 at the last epoch.

Each epoch is one round of a species-stratified sampler (up to 128 rows per species, split across its phases and capped at its median per-phase count): 41 batches of 8,192. AdamW (lr 5e-4, weight decay 1e-4), per-epoch cosine decay to 1e-6, gradient clipping at 1.0.
