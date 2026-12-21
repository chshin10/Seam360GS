"""Shared checkpoint handling for rendering and evaluation."""
from pathlib import Path

import torch

from .data import load_views
from .gaussians import Gaussians


def load_scene(source: Path, checkpoint: Path):
    """Validate the training split and restore the recorded evaluation order."""
    ckpt = torch.load(checkpoint, map_location="cuda", weights_only=True)
    if ckpt.get("scene", source.resolve().name) != source.resolve().name:
        raise ValueError("Checkpoint belongs to a different scene")
    state = ckpt.pop("model")
    params = [state["points." + key] for key in
              ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")]
    model = Gaussians(*params, state["gap"], state["front"], state["back"],
                      ckpt["dataset"], ckpt["extent"], inference=True)
    model.requires_grad_(False).eval()
    train, test, _ = load_views(source, ckpt["dataset"])
    if (sorted(c.name for c in test) != sorted(ckpt["test_views"]) or
            sorted(c.name for c in train) != sorted(ckpt["train_views"])):
        raise ValueError("Scene split differs from the checkpoint")
    by_name = {c.name: c for c in test}
    return model, [by_name[key] for key in ckpt["test_views"]], ckpt
