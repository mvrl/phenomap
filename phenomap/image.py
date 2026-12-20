from functools import cache
import open_clip
import torch.nn as nn
import torchvision.transforms as T

BIOCLIP = "hf-hub:imageomics/bioclip-2"
BIOCLIP_DIM = 768

# The transform the training features were extracted with. open_clip's own BioCLIP 2
# preprocess (CLIP statistics, resize 224) gives different features.
PREPROCESS = T.Compose([
    T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@cache
def load_bioclip(device):
    """Frozen BioCLIP 2 (https://huggingface.co/imageomics/bioclip-2) and its tokenizer."""
    model, _, _ = open_clip.create_model_and_transforms(BIOCLIP)
    return model.to(device).eval(), open_clip.get_tokenizer(BIOCLIP)


def mlp_layers(in_dim, hidden_dim, n_layers):
    layers = []
    for i in range(n_layers):
        layers += [nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
    return layers


class ImageEncoder(nn.Module):
    """L2-normalized BioCLIP 2 image feature -> (species, phenology) through a shared trunk."""

    def __init__(self, trunk_dim, species_dim, species_head_dim, phenology_dim, phenology_head_dim,
                 phenology_head_layers):
        super().__init__()
        self.trunk = nn.Sequential(*mlp_layers(BIOCLIP_DIM, trunk_dim, 2))
        self.species_head = nn.Sequential(*mlp_layers(trunk_dim, species_head_dim, 4),
                                          nn.Linear(species_head_dim, species_dim))
        self.phenology_head = nn.Sequential(*mlp_layers(trunk_dim, phenology_head_dim, phenology_head_layers),
                                            nn.Linear(phenology_head_dim, phenology_dim))

    def forward(self, x):
        h = self.trunk(x)
        return self.species_head(h), self.phenology_head(h)
