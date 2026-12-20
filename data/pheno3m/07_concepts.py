import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

# Ratings of 25 visible phenological concepts (0 absent, 1 present, 2 prominent) plus a short caption, from
# InternVL3-38B (https://huggingface.co/OpenGVLab/InternVL3-38B) in 8-bit with sampling.
MODEL = 'OpenGVLab/InternVL3-38B'
CONCEPTS = ['bud_dormant', 'bark_only', 'leaf_fallen', 'withered_stems', 'bud_swelling', 'bud_burst', 'leaf_emerging',
            'leaf_expanding', 'new_growth', 'flower_bud', 'flower_open', 'flower_wilting', 'petal_fall', 'dead_flowers',
            'seed_head', 'fruit_green', 'fruit_colored', 'fruit_set', 'fruit_developing', 'fruit_mature',
            'fruit_dispersing', 'seed_pod', 'leaf_mature', 'leaf_coloring', 'leaf_senescent']
STAGES = ['No phenology present (no buds, flowers, or fruit observed)', 'Budding (new buds or leaves emerging)',
          'Flowering (flowers present)', 'Fruiting/Ripe (fruit or seed development)']
GENERATION = dict(max_new_tokens=512, do_sample=True, top_p=0.9, temperature=0.6)
TILE, MAX_TILES = 448, 6
TRANSFORM = T.Compose([
    T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
    T.Resize((TILE, TILE), interpolation=InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def build_prompt(multi_label):
    """The prompt used for the released ratings, verbatim. The species name is left out on purpose."""
    concept_keys = ", ".join(f'"{c}"' for c in CONCEPTS)
    stages_str = " AND ".join(s for s, v in zip(STAGES, multi_label) if v >= 1)
    label_block = (
        f"\n\nExpert phenological observers have classified this plant "
        f"as: {stages_str}. Use this context to guide your "
        f"interpretation of ambiguous structures (e.g. distinguishing "
        f"fruit from flowers), but still describe only what you can "
        f"actually see."
    )
    return f"""\
You are a plant phenology expert. Examine this image of a plant \
and describe its phenological state.{label_block}

First, output a JSON object rating each phenological attribute \
(0 = absent, 1 = present, 2 = prominent):

{{{concept_keys}}}

Rate ONLY what you can see in the image. Use 0 if unsure.

Then write a 1-2 sentence caption describing the visible phenological state, \
focusing on: growth stage, reproductive status, leaf condition, and any \
transitional features. Be specific about what you observe, not what you expect. \
Do NOT mention or guess the species name.

Output format (no other text):
```json
{{...ratings...}}
```
Caption: <your caption>"""


def parse_ratings(text):
    m = re.search(r"```json\s*(\{[^`]+\})\s*```", text, re.DOTALL) or re.search(r"(\{[^}]+\})", text, re.DOTALL)
    if not m:
        return None
    try:
        raw = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    ratings = {}
    for c in CONCEPTS:
        try:
            ratings[c] = max(0, min(2, int(raw.get(c, 0))))
        except (ValueError, TypeError):
            ratings[c] = 0
    return ratings


def parse_caption(text):
    m = re.search(r"Caption:\s*(.+)", text, re.DOTALL) or re.search(r"```\s*\n(.+)", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def tiles(image):
    """InternVL dynamic resolution: up to 6 448-px tiles on the closest aspect-ratio grid, plus a thumbnail."""
    width, height = image.size
    aspect = width / height
    grids = sorted({(i, j) for n in range(1, MAX_TILES + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                    if i * j <= MAX_TILES}, key=lambda g: g[0] * g[1])
    best, best_diff = (1, 1), float('inf')
    for g in grids:
        diff = abs(aspect - g[0] / g[1])
        if diff < best_diff:
            best, best_diff = g, diff
        elif diff == best_diff and width * height > 0.5 * TILE * TILE * g[0] * g[1]:
            best = g
    resized = image.resize((best[0] * TILE, best[1] * TILE))
    crops = [resized.crop((c * TILE, r * TILE, (c + 1) * TILE, (r + 1) * TILE)) for r in range(best[1]) for c in range(best[0])]
    crops.append(image.resize((TILE, TILE)))
    return torch.stack([TRANSFORM(c) for c in crops]).to(torch.bfloat16).cuda()


def main():
    ap = argparse.ArgumentParser(description='Rate phenological concepts in Pheno3M photos with InternVL3-38B.')
    ap.add_argument('--observations', required=True, help='folder of <split>.parquet')
    ap.add_argument('--photo_dir', required=True, help='photos from `01_fetch_inat.py --from_release`')
    ap.add_argument('--out_dir', required=True, help='writes <out_dir>/concepts/<split>.parquet')
    ap.add_argument('--splits', nargs='+', default=['test_random', 'test_spatial', 'test_species'])
    ap.add_argument('--per_split', type=int, default=25000, help='random rows rated per split')
    ap.add_argument('--batch_size', type=int, default=16)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                                      torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_flash_attn=True,
                                      trust_remote_code=True).eval()
    files = {int(p.stem): p for p in Path(args.photo_dir).iterdir()}
    out = Path(args.out_dir) / 'concepts'
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        obs = pd.read_parquet(Path(args.observations) / f'{split}.parquet',
                              columns=['idx', 'observation_ids', 'photo_ids', 'multi_label'])
        obs = obs[[p[0] in files for p in obs['photo_ids']]]
        obs = obs.sample(min(args.per_split, len(obs)), random_state=42).sort_values('idx')
        rows = []
        for start in range(0, len(obs), args.batch_size):
            batch = obs.iloc[start:start + args.batch_size]
            pixels = [tiles(Image.open(files[p[0]])) for p in batch['photo_ids']]
            answers = model.batch_chat(tokenizer, pixel_values=torch.cat(pixels), num_patches_list=[len(p) for p in pixels],
                                       questions=[build_prompt(m) for m in batch['multi_label']], generation_config=GENERATION)
            for (_, row), text in zip(batch.iterrows(), answers):
                ratings = parse_ratings(text)
                if ratings is not None:
                    rows.append({'split': split, 'idx': row['idx'], 'observation_id': row['observation_ids'][0],
                                 'photo_id': row['photo_ids'][0], **ratings, 'caption': parse_caption(text)})
            print(f'{split}: {start + len(batch):,}/{len(obs):,} rated', flush=True)
        df = pd.DataFrame(rows)
        df[CONCEPTS] = df[CONCEPTS].astype(np.int8)
        df.to_parquet(out / f'{split}.parquet', index=False)


if __name__ == '__main__':
    main()
