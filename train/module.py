import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from phenomap import PhenoMap
from phenomap.image import BIOCLIP_DIM
from losses import phenology_loss, reconstruction_loss, species_loss


class Decoder(nn.Module):
    """Reconstructs the BioCLIP 2 image feature from the species and phenology embeddings (training only)."""

    def __init__(self, species_dim, phenology_dim, decoder_dim):
        super().__init__()
        self.species_proj = nn.Linear(species_dim, decoder_dim)
        self.phenology_proj = nn.Linear(phenology_dim, decoder_dim)
        self.token_type = nn.Embedding(2, decoder_dim)
        layer = nn.TransformerEncoderLayer(decoder_dim, 4, 4 * decoder_dim, dropout=0.0, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.Linear(2 * decoder_dim, decoder_dim), nn.GELU(), nn.Linear(decoder_dim, BIOCLIP_DIM))

    def forward(self, species, phenology):
        tokens = torch.stack([self.species_proj(species) + self.token_type.weight[0],
                              self.phenology_proj(phenology) + self.token_type.weight[1]], dim=1)
        return self.out(self.transformer(tokens).flatten(1))


class PhenoMapTraining(L.LightningModule):
    """PhenoMap plus its training-only parts: the reconstruction decoder and a learned null species embedding.

    loss = reconstruction + w * (species + phenology). w is 0 for the first `align_start` epochs, then ramps
    linearly to 4 over `align_warmup` epochs. Species dropout replaces the species condition of the field
    encoder's AdaLN blocks with the null embedding, with a probability ramped linearly from
    species_dropout[0] at `align_start` to species_dropout[1] at the last epoch.
    """

    def __init__(self, model, decoder_dim, epochs, align_start, align_warmup, species_dropout=(0.0, 0.0), lr=5e-4):
        super().__init__()
        self.save_hyperparameters()
        self.phenomap = PhenoMap(**model).train()
        self.decoder = Decoder(model['species_dim'], model['phenology_dim'], decoder_dim)
        self.null_species = nn.Parameter(0.02 * torch.randn(BIOCLIP_DIM))
        field = self.phenomap.field
        nn.init.normal_(field.cls, std=0.02)
        nn.init.normal_(field.pos_emb)
        for modulation in [block.modulation for block in field.blocks] + [field.readout_modulation]:
            nn.init.zeros_(modulation[-1].weight)  # AdaLN-Zero
            nn.init.zeros_(modulation[-1].bias)

    def align_weight(self):
        if self.current_epoch < self.hparams.align_start:
            return 0.0
        return 4.0 * min(1.0, (self.current_epoch - self.hparams.align_start) / self.hparams.align_warmup)

    def species_dropout(self):
        start, end = self.hparams.species_dropout
        progress = (self.current_epoch - self.hparams.align_start) / (self.hparams.epochs - self.hparams.align_start)
        return start + (end - start) * min(1.0, progress)

    def encode_field(self, species, climate, alphaearth):
        condition = species
        p = self.species_dropout()
        if p > 0:
            drop = torch.rand(len(species), device=species.device) < p
            condition = torch.where(drop[:, None], self.null_species, species)
        _, phenology = self.phenomap.field(condition, climate, alphaearth)
        return self.phenomap.field.species_proj(species), phenology

    def training_step(self, batch, batch_idx):
        image = self.phenomap.image
        x = F.normalize(batch['bioclip'].float(), dim=-1)
        h = image.trunk(x)
        species, phenology = image.species_head(h), image.phenology_head(h)
        losses = {'reconstruction': reconstruction_loss(self.decoder(species, phenology), x)}
        loss = losses['reconstruction']
        weight = self.align_weight()
        if weight > 0:
            field_species, field_phenology = self.encode_field(batch['species'], batch['climate'], batch['alphaearth'])
            # The species loss trains the species head but not the shared trunk.
            losses['species'] = species_loss(image.species_head(h.detach()), field_species)
            losses['phenology'] = phenology_loss(phenology, field_phenology, batch['phase'])
            loss = loss + weight * (losses['species'] + losses['phenology'])
        self.log_dict({f'train/{k}': v for k, v in losses.items()})
        self.log('train/loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.hparams.epochs, eta_min=1e-6)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}
