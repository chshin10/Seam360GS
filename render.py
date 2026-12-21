"""Render the held-out views recorded by train.py."""
import argparse
from pathlib import Path

import torch
from PIL import Image

from seam360gs.checkpoint import load_scene
from seam360gs.renderer import render, render_ideal


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source", required=True, type=Path)
    parser.add_argument("-m", "--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--ideal", action="store_true",
                        help="Render a single-center panorama without lens corrections.")
    args = parser.parse_args()
    model, test, ckpt = load_scene(args.source, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    background = model.get_xyz.new_zeros(3)
    for camera in sorted(test, key=lambda c: int(c.name)):
        if args.ideal:
            image = render_ideal(camera, model, background, ckpt["sh_degree"])
        else:
            image = render(camera, model, background, ckpt["sh_degree"]).image
        if not torch.isfinite(image).all():
            raise ValueError(f"Non-finite render for {camera.name}")
        rgb = image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0)
        with (args.output / f"{camera.name}.png").open("xb") as stream:
            Image.fromarray(rgb.cpu().numpy()).save(stream, format="PNG")
    print(f"Rendered {len(test)} test views")


if __name__ == "__main__":
    main()
