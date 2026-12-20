import argparse
import sys
from pathlib import Path
import lightning as L
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `import phenomap`
from data import Pheno3M, SpeciesPhaseSampler
from module import PhenoMapTraining


def main():
    parser = argparse.ArgumentParser(description='Train PhenoMap on Pheno3M.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--features', required=True, help='train-split directory with bioclip.npy, climate.npy, alphaearth.npy')
    parser.add_argument('--observations', required=True, help='Pheno3M observations/train.parquet (row-aligned to --features)')
    parser.add_argument('--out', default='outputs/phenomap')
    args = parser.parse_args()
    config = yaml.safe_load(open(args.config))
    batch_size, seed, checkpoint_every = config.pop('batch_size'), config.pop('seed'), config.pop('checkpoint_every')
    out = Path(args.out)

    L.seed_everything(seed)
    module = PhenoMapTraining(**config)
    data = Pheno3M(args.features, args.observations, out / 'species_embeddings.pt')
    loader = DataLoader(data, sampler=SpeciesPhaseSampler(data.species, data.phase, batch_size, seed),
                        batch_size=None, pin_memory=True)
    checkpoints = ModelCheckpoint(out / 'checkpoints', filename='{epoch}', every_n_epochs=checkpoint_every, save_top_k=-1)
    trainer = L.Trainer(max_epochs=config['epochs'], devices=1, precision='bf16-mixed', gradient_clip_val=1.0,
                        logger=CSVLogger(out), callbacks=[checkpoints], default_root_dir=out)
    trainer.fit(module, loader)
    trainer.save_checkpoint(out / 'checkpoints' / 'last.ckpt')


if __name__ == '__main__':
    main()
