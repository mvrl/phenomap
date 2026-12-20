# Evaluation

| Script | Paper | Needs |
|---|---|---|
| `embed.py` | PhenoMap embeddings for every script below | Pheno3M, Pheno3M-USA-NPN, `features/` |
| `baselines.py` | baseline embeddings for Tables 2 and 3 | Pheno3M photos |
| `retrieval_bias.py` | Table 1: phenophase bias of species-name retrieval | Pheno3M |
| `matched_pair.py` | Table 2: species + phenophase retrieval | Pheno3M |
| `concept_ndcg.py` | Table 3: concept retrieval (NDCG@5), and the appendix four-phase version | Pheno3M |
| `usa_npn_probe.py` | USA-NPN probe vs training size (figure and appendix table) | Pheno3M-USA-NPN |

Run from the repository root. The scripts expect the datasets under `datasets/` and the model inputs made by [`data/`](../data) under `features/`:

```bash
huggingface-cli download dcher95/Pheno3M --repo-type dataset --local-dir datasets/Pheno3M
huggingface-cli download dcher95/Pheno3M-USA-NPN --repo-type dataset --local-dir datasets/Pheno3M-USA-NPN
```

## PhenoMap-L

```bash
python -m eval.embed --out outputs/eval/embeddings/PhenoMap-L
python -m eval.retrieval_bias --embeddings outputs/eval/embeddings/PhenoMap-L --out outputs/eval/PhenoMap-L/retrieval_bias.json
python -m eval.matched_pair --embeddings outputs/eval/embeddings/PhenoMap-L --out outputs/eval/PhenoMap-L/matched_pair.json
python -m eval.concept_ndcg --embeddings outputs/eval/embeddings/PhenoMap-L --out outputs/eval/PhenoMap-L/concept_ndcg.json
python -m eval.usa_npn_probe --embeddings outputs/eval/embeddings/PhenoMap-L --out outputs/eval/PhenoMap-L/usa_npn.json
```

Use `--model dcher95/PhenoMap-S` with `embed.py` for the small model.

## Baselines

```bash
python -m eval.baselines --model bioclip-2 --photos photos --out outputs/eval/embeddings/bioclip-2
python -m eval.matched_pair --embeddings outputs/eval/embeddings/bioclip-2 --out outputs/eval/bioclip-2/matched_pair.json
python -m eval.concept_ndcg --embeddings outputs/eval/embeddings/bioclip-2 --out outputs/eval/bioclip-2/concept_ndcg.json
python -m eval.usa_npn_probe --baseline --out outputs/eval/bioclip-2/usa_npn.json
```

`--model` is one of `bioclip`, `bioclip-2`, `biotrove-clip`, `taxabind`, `rcme`. `--photos` is the folder of `<photo_id>.jpg` written by `data/pheno3m/01_fetch_inat.py --from_release`. As in the paper, BioCLIP sees photos through its own open_clip preprocessing, the other models through PhenoMap's transform (resize 256, centre crop 224, ImageNet statistics), and every model is queried with the bare species name. The USA-NPN baseline is BioCLIP 2's species-name embedding with growing degree days.

The retrieval scripts use a GPU when one is available. The USA-NPN probe trains on the CPU, as in the paper.
