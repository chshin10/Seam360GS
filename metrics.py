"""Evaluate held-out views directly from a Seam360GS checkpoint."""
import argparse
import json
import math
from pathlib import Path

import torch

from seam360gs.storage import atomic_output

from seam360gs.checkpoint import load_scene
from seam360gs.renderer import render


def evaluation_region(image, target, dataset):
    if dataset == "360roam":
        return image[:, :712], target[:, :712]
    if dataset == "ricoh360":
        return image, target
    raise ValueError(dataset)


def score(image, target, perceptual, dataset):
    from fused_ssim import fused_ssim

    if image.shape != target.shape or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected matching RGB images in CHW format")
    image, target = image.clamp(0, 1), target.clamp(0, 1)
    image, target = evaluation_region(image, target, dataset)
    diff = image - target
    # The training evaluator averages channel PSNRs, then averages views.
    mse = diff.square().reshape(3, -1).mean(1, keepdim=True)
    psnr = (20 * torch.log10(1.0 / torch.sqrt(mse))).mean()
    a, b = image[None].contiguous(), target[None].contiguous()
    return dict(l1=diff.abs().mean().double(), psnr=psnr.double(),
                ssim=fused_ssim(a, b), lpips_alex=perceptual(a, b).item())


def write_json(path, data):
    with atomic_output(path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


@torch.no_grad()
def evaluate(source, checkpoint, output):
    import lpips

    output.mkdir(parents=True, exist_ok=True)
    for name in ("results.json", "per_view.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    model, views, info = load_scene(source, checkpoint)
    network = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    background = model.get_xyz.new_zeros(3)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    degree = info["sh_degree"]
    render(views[0], model, background, degree)
    torch.cuda.synchronize()
    elapsed = 0.0
    records, totals = {}, {}
    for camera in views:
        start.record()
        image = render(camera, model, background, degree).image
        stop.record()
        stop.synchronize()
        elapsed += start.elapsed_time(stop)
        values = score(image, camera.target(), network, info["dataset"])
        if not all(math.isfinite(float(v)) for v in values.values()):
            raise ValueError(f"Non-finite score for {camera.name}. Check inputs and zero channel MSE.")
        records[camera.name] = {k: float(v) for k, v in values.items()}
        for k, v in values.items():
            totals[k] = totals.get(k, 0.0) + v
    results = dict(scene=source.resolve().name, dataset=info["dataset"],
                   iterations=info["iterations"], views=len(views),
                   points=len(model.get_xyz), render_fps=1000 * len(views) / elapsed,
                   train_seconds=info.get("train_seconds"),
                   peak_allocated_mib=info.get("peak_allocated_mib"))
    results.update({k: float(v / len(views)) for k, v in totals.items()})
    write_json(output / "per_view.json", records)
    write_json(output / "results.json", results)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("-m", "--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.source, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
