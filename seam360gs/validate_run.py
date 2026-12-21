"""Check cached batch outputs before skipping training or evaluation."""
import json
import math
import sys
from pathlib import Path

import torch

from .data import load_views


def validate(dataset, source, run, step):
    checkpoint = run / f"model_{step}.pt"
    evaluation = run / f"eval{step}"
    result = evaluation / "results.json"
    views = evaluation / "per_view.json"
    if not checkpoint.exists():
        if result.exists() or views.exists():
            raise ValueError("Scores exist without a checkpoint")
        return
    if checkpoint.stat().st_size == 0:
        raise ValueError(f"Empty checkpoint {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    scene = source.resolve().name
    if (saved["dataset"], saved["iterations"], saved.get("scene", scene)) != (dataset, step, scene):
        raise ValueError("Checkpoint metadata mismatch")
    train, test, _ = load_views(source, dataset, device="cpu")
    for split, cameras in (("train_views", train), ("test_views", test)):
        if sorted(saved[split]) != sorted(c.name for c in cameras):
            raise ValueError(f"Checkpoint mismatch in {split}")
    points = len(saved["model"]["points.xyz"])
    if not points:
        raise ValueError("Empty point cloud")
    if not result.exists() and not views.exists():
        return
    if not result.exists() or not views.exists():
        raise ValueError("Incomplete evaluation. Move the evaluation folder aside and retry")
    scores = json.loads(result.read_text())
    records = json.loads(views.read_text())
    if (scores["dataset"], scores["scene"], scores["iterations"], scores["points"],
            scores["views"]) != (dataset, scene, step, points, len(test)):
        raise ValueError("Cached result metadata mismatch")
    if set(records) != set(saved["test_views"]):
        raise ValueError("Cached view IDs differ from checkpoint")
    for key in ("psnr", "ssim", "lpips_alex", "l1"):
        mean = math.fsum(record[key] for record in records.values()) / len(records)
        if not math.isfinite(mean) or not math.isclose(mean, scores[key], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"Inconsistent cached {key}")


if __name__ == "__main__":
    _, dataset, source, run, step = sys.argv
    try:
        validate(dataset, Path(source), Path(run), int(step))
    except Exception as exc:
        raise SystemExit(f"Cannot reuse {run}: {exc}. Check the files or use a new output directory.")
