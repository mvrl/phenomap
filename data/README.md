# Data

Code that builds [Pheno3M](https://huggingface.co/datasets/dcher95/Pheno3M) and [Pheno3M-USA-NPN](https://huggingface.co/datasets/dcher95/Pheno3M-USA-NPN) from public sources, and the model inputs (`features/`) from the released tables. Run every step from the repository root; each prints its row counts.

```bash
pip install pandas pyarrow requests rasterio scikit-learn earthengine-api
```

## Model inputs from the released tables

```bash
python -m data.context.prism --start 2012-01-02 --end 2025-12-31 --prism_dir prism
python -m data.pheno3m.01_fetch_inat --from_release Pheno3M/observations --photo_dir photos
python -m data.pheno3m.05_context --observations Pheno3M/observations --prism_dir prism --features_dir features --ee_project <project>
python -m data.pheno3m.06_bioclip --observations Pheno3M/observations --photo_dir photos --features_dir features
python -m data.usa_npn.03_context --visits Pheno3M-USA-NPN/visits/visits.parquet --prism_dir prism --features_dir features --ee_project <project>
```

These write, row-aligned to the tables:

- `features/pheno3m/<split>/bioclip.npy` [N, 768]: [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2) features of the row's first photo.
- `features/{pheno3m/<split>,usa_npn}/climate.npy` [N, 365, 7]: daily [PRISM](https://prism.oregonstate.edu) ppt, tmin, tmax, tmean, tdmean, vpdmax, vpdmin at the 800 m cell. Index k = k days before the observation date; index 0 = the observation day. Gaps of up to 5 days are filled from the more recent day; rows with more than 10% of days missing are NaN.
- `features/{pheno3m/<split>,usa_npn}/alphaearth.npy` [N, 64]: [AlphaEarth](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) embedding for the observation year (clamped to 2017-2024); zeros where there is none (`usa_npn/alphaearth_valid.npy`).

PRISM grids are about 46 MB per variable and day (about 1.6 TB for 2012-2025). The service blocks a file after two downloads in a day, and its [terms](https://prism.oregonstate.edu/terms) ask you to cite "PRISM Group, Oregon State University, https://prism.oregonstate.edu". AlphaEarth needs an [Earth Engine account](https://developers.google.com/earth-engine/guides/access). Photos are downloaded at about one per second.

## Pheno3M

```bash
python -m data.pheno3m.01_fetch_inat --out work/records.parquet
python -m data.pheno3m.02_filter --records work/records.parquet --prism_grid prism/20200101/prism_tmean_us_30s_20200101.tif --out work/filtered.parquet
python -m data.pheno3m.03_splits --records work/filtered.parquet --out_dir Pheno3M
python -m data.pheno3m.04_treeoflife --observations Pheno3M/observations
python -m data.pheno3m.07_concepts --observations Pheno3M/observations --photo_dir photos --out_dir Pheno3M   # after the photos
```

- `01_fetch_inat`: research-grade US plant observations with a "Plant Phenology" annotation from the [iNaturalist API](https://api.inaturalist.org/v1/docs/), one record per observation and annotation value.
- `02_filter`: keeps 2013-2025, points on the PRISM land grid, and species with at least 30 records.
- `03_splits`: splits the records into held-out species, held-out k-means regions, a random test set, val and train; then, within each split, merges the records of one species, location (4 decimals) and date into one row.
- `04_treeoflife`: flags test rows with a photo in [TreeOfLife-200M](https://huggingface.co/datasets/imageomics/TreeOfLife-200M), the training set of BioCLIP 2.
  The released column is the one used in the paper; matching by photo id, as this script does, flags 6,301 more test_random rows (77,698 vs 71,427).
- `07_concepts`: rates 25 phenological concepts with [InternVL3-38B](https://huggingface.co/OpenGVLab/InternVL3-38B) (`pip install transformers bitsandbytes`).

Released: 3,214,696 rows of 6,825 species (train 2,353,795; val 351,221; test_random 177,056; test_spatial 177,884; test_species 154,740).

- `observations/<split>.parquet`: `species` ("unknown" for records identified only above species level or as hybrids), `taxon_id`, `latitude`, `longitude`, `observed_on`, `label` (phase of the first record: 0 vegetative, 1 budding, 2 flowering, 3 fruiting), `multi_label` (every phase recorded at that species, location and date), the merged `observation_ids`, `photo_ids`, `photo_urls` and `licenses`, and `in_treeoflife` (test splits only).
- `concepts/<split>.parquet`: concept ratings (0 absent, 1 present, 2 prominent) and a caption for about 21,000 random rows of each test split and 7,500 of train; `idx` is the row of the observation table.

A rebuild will not match the release row for row: records change on iNaturalist, and the release holds a uniform 84% of the records that pass these filters, so a rebuild from the same records has about 18% more rows.

**Licences.** The tables link to photos and do not contain them. Each photo keeps its owner's licence (`licenses`); 348,954 of the 3,292,737 photos (11%) are "all rights reserved" and may not be redistributed.

## Pheno3M-USA-NPN

```bash
python -m data.usa_npn.01_pull --raw_dir work/npn
python -m data.usa_npn.02_visits --raw_dir work/npn --out_dir Pheno3M-USA-NPN
python -m data.usa_npn.03_context --visits Pheno3M-USA-NPN/visits/visits.parquet --prism_dir prism --features_dir features --ee_project <project>
python -m data.usa_npn.04_splits --visits Pheno3M-USA-NPN/visits/visits.parquet --features_dir features
```

- `01_pull`: Status & Intensity records from the [USA-NPN data services](https://www.usanpn.org/data/data_services), one month per request, and the species and phenophase lists.
- `02_visits`: keeps plants; drops uncertain statuses, status conflicts and missing coordinates; keeps a "yes" only after a "no" for the same plant and phenophase within the previous 14 days; keeps the CONUS box; one row per plant and date.
- `04_splits`: adds `split_random` (test: 20% of the plants; val: 10% of the other visits), `split_spatial` (k-means regions, stratified across the country) and `split_temporal` (train to 2021, val 2022, test 2023-2025). On the released visits it reproduces the random and temporal splits exactly; k-means draws different regions when rerun, so use the released `split_spatial`.

Released: 3,818,246 visits of 1,312 species. `visits.parquet` has `label_1`..`label_13` (1 yes, 0 no, null not observed), `applicable` (the classes USA-NPN monitors for the species) and the split columns (null for visits without climate or AlphaEarth inputs). A rebuild from the API in November 2026 had 903 more visits, from records entered, edited or deleted since.
