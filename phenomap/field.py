import torch
import torch.nn as nn
from .image import BIOCLIP_DIM

CLIMATE_DAYS = 365
CLIMATE_CHANNELS = 7  # PRISM (https://prism.oregonstate.edu): ppt, tmin, tmax, tmean, tdmean, vpdmax, vpdmin
ALPHAEARTH_DIM = 64  # https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL
N_TOKENS = 2 + (CLIMATE_DAYS - 7) // 7 + 1  # [CLS], AlphaEarth, 52 weekly climate tokens


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNBlock(nn.Module):
    """DiT block: the species condition sets the shift / scale / gate of both sublayers."""

    def __init__(self, dim, n_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(approximate="tanh"), nn.Linear(2 * dim, dim))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.modulation(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_attn, scale_attn)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_attn.unsqueeze(1) * a
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        return x + gate_mlp.unsqueeze(1) * self.mlp(h)


class FieldEncoder(nn.Module):
    """(species, climate, AlphaEarth) -> (species, phenology), without a photograph.

    species:    [B, 768] BioCLIP 2 text embedding of the binomial, unnormalized
    climate:    [B, 365, 7] raw daily PRISM, newest first: index k is k days before the observation date;
                ppt in mm, temperatures in degC, vpd in hPa (not standardized)
    alphaearth: [B, 64] AlphaEarth embedding, L2-normalized
    """

    def __init__(self, species_dim, phenology_dim, field_dim, field_layers):
        super().__init__()
        self.species_proj = nn.Linear(BIOCLIP_DIM, species_dim)
        self.climate_conv = nn.Conv1d(CLIMATE_CHANNELS, field_dim, kernel_size=7, stride=7)
        self.alphaearth_proj = nn.Linear(ALPHAEARTH_DIM, field_dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, field_dim))
        self.pos_emb = nn.Parameter(torch.zeros(N_TOKENS, field_dim))
        self.species_cond = nn.Sequential(nn.Linear(BIOCLIP_DIM, field_dim), nn.SiLU(), nn.Linear(field_dim, field_dim))
        self.blocks = nn.ModuleList([AdaLNBlock(field_dim) for _ in range(field_layers)])
        self.readout_norm = nn.LayerNorm(field_dim, elementwise_affine=False, eps=1e-6)
        self.readout_modulation = nn.Sequential(nn.SiLU(), nn.Linear(field_dim, 2 * field_dim))
        self.readout = nn.Linear(field_dim, phenology_dim)

    def forward(self, species, climate, alphaearth):
        x = torch.cat([
            self.cls.expand(len(species), -1, -1),
            self.alphaearth_proj(alphaearth).unsqueeze(1),
            self.climate_conv(climate.transpose(1, 2)).transpose(1, 2),
        ], dim=1) + self.pos_emb
        c = self.species_cond(species)
        for block in self.blocks:
            x = block(x, c)
        shift, scale = self.readout_modulation(c).chunk(2, dim=-1)
        phenology = self.readout(self.readout_norm(x[:, 0]) * (1 + scale) + shift)
        return self.species_proj(species), phenology
