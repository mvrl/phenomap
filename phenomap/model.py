from typing import NamedTuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from .field import FieldEncoder
from .image import PREPROCESS, ImageEncoder, load_bioclip


class Embedding(NamedTuple):
    species: torch.Tensor
    phenology: torch.Tensor


class PhenoMap(nn.Module, PyTorchModelHubMixin):
    """Species and phenology embeddings from a photograph (image path) or from species, climate and
    satellite data (field path), in shared spaces. __init__ kwargs are the saved config; S / M / L
    differ only in these shapes. BioCLIP 2 is not part of the weights and loads on first use."""

    def __init__(
        self,
        species_dim: int = 576,
        phenology_dim: int = 192,
        trunk_dim: int = 512,
        species_head_dim: int = 768,
        phenology_head_dim: int = 256,
        phenology_head_layers: int = 4,
        field_dim: int = 512,
        field_layers: int = 4,
    ):
        super().__init__()
        self.image = ImageEncoder(trunk_dim, species_dim, species_head_dim, phenology_dim, phenology_head_dim,
                                  phenology_head_layers)
        self.field = FieldEncoder(species_dim, phenology_dim, field_dim, field_layers)
        self.eval()

    @property
    def device(self) -> torch.device:
        return self.field.cls.device

    @torch.no_grad()
    def encode_image(self, images) -> Embedding:
        """images: list of PIL images, or a [B, 3, 224, 224] tensor made with PREPROCESS."""
        if not torch.is_tensor(images):
            images = torch.stack([PREPROCESS(image.convert("RGB")) for image in images])
        bioclip, _ = load_bioclip(self.device)
        return self.encode_bioclip(bioclip.encode_image(images.to(self.device)))

    @torch.no_grad()
    def encode_bioclip(self, features) -> Embedding:
        """features: [B, 768] raw BioCLIP 2 image features; L2-normalized here, as in training."""
        x = F.normalize(torch.as_tensor(features, device=self.device).float(), dim=-1)
        return Embedding(*self.image(x))

    @torch.no_grad()
    def encode_species(self, names) -> torch.Tensor:
        """Binomials ("Acer saccharum") -> [B, 768] raw BioCLIP 2 text embeddings."""
        bioclip, tokenizer = load_bioclip(self.device)
        return bioclip.encode_text(tokenizer(names).to(self.device)).float()

    @torch.no_grad()
    def encode_field(self, species, climate, alphaearth) -> Embedding:
        """species: list of binomials, or [B, 768] from encode_species.
        climate: [B, 365, 7] raw daily PRISM (ppt, tmin, tmax, tmean, tdmean, vpdmax, vpdmin),
            newest first: index k is k days before the observation date.
        alphaearth: [B, 64] L2-normalized AlphaEarth embedding of the location."""
        if not torch.is_tensor(species):
            species = self.encode_species(species)
        species, climate, alphaearth = (torch.as_tensor(x, device=self.device).float()
                                        for x in (species, climate, alphaearth))
        return Embedding(*self.field(species, climate, alphaearth))
