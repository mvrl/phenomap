import math
import torch
import torch.nn.functional as F


def reconstruction_loss(reconstruction, target):
    """Squared error between the L2-normalized reconstruction and the unit BioCLIP 2 feature, summed over dims."""
    return (F.normalize(reconstruction, dim=-1) - target).pow(2).sum(dim=-1).mean()


def species_loss(image, field, temperature=0.07):
    """Symmetric InfoNCE between paired image and field species embeddings, divided by log B."""
    logits = F.normalize(field, dim=-1) @ F.normalize(image, dim=-1).T / temperature
    target = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / (2 * math.log(len(logits)))


def phenology_loss(image, field, phase, temperature=0.1, adjacent_weight=0.8):
    """Cyclic phenophase contrastive loss (paper Eq. 4), divided by log 2B.

    Anchors are the 2B image and field embeddings. Each anchor's positive is its cross-modal pair; other
    rows of the same phase are masked out; rows one phase away on the cycle vegetative -> budding ->
    flowering -> fruiting are negatives with weight `adjacent_weight`, the opposite phase with weight 1.
    """
    z = F.normalize(torch.cat([image, field]), dim=-1)
    logits = z @ z.T / temperature
    phase = phase.repeat(2)
    distance = (phase[:, None] - phase[None]).abs()
    distance = torch.minimum(distance, 4 - distance)
    is_pair = torch.eye(len(z), dtype=torch.bool, device=z.device).roll(len(image), dims=1)
    weight = torch.where(distance == 1, adjacent_weight, 1.0) * (distance > 0) + is_pair
    loss = torch.logsumexp(logits + weight.log(), dim=1) - logits[is_pair]
    return loss.mean() / math.log(len(z))
