from .model import PhenoMap


def load_phenomap(path_or_repo: str, device: str = "cpu") -> PhenoMap:
    """Load PhenoMap-S or PhenoMap-L from a HuggingFace repo id (e.g. "dcher95/PhenoMap-L") or a local
    save_pretrained directory. Loads strictly: from_pretrained's default skips mismatched keys."""
    return PhenoMap.from_pretrained(path_or_repo, strict=True).to(device)
