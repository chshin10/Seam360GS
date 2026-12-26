#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import argparse
import os
import random
import time
from pathlib import Path

# Group similar rasterization buffer sizes before PyTorch initializes CUDA.
if __name__ == "__main__" and "PYTORCH_ALLOC_CONF" not in os.environ:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "roundup_power2_divisions:[256:8,>:4]")

import numpy as np
import torch

from seam360gs.storage import atomic_output

from seam360gs.config import POSE_RATES
from seam360gs.data import initialize, load_views
from seam360gs.density import densify_and_prune
from seam360gs.renderer import render
from seam360gs.training import image_loss, refinement_active, regularize_pose


def optimize(model, cameras, extent, dataset, iterations, save_at=(), save=None):
    background = model.get_xyz.new_zeros(3)
    targets = {camera.name: camera.target() for camera in cameras}
    stack = []
    for step in range(1, iterations + 1):
        rotation_lr = model.update_learning_rate(step)
        if not stack:
            stack = cameras.copy()
        camera = stack.pop(random.randrange(len(stack)))
        # Preserve the original camera sampler's additional random draw.
        random.randrange(9 - step if step <= 8 else 1)
        active = refinement_active(step)
        result = render(camera, model, background, min(step // 1000, 3))
        loss = image_loss(result.image, targets[camera.name], dataset)
        loss = regularize_pose(loss, model.gap, model.front, model.back, step, active, rotation_lr)
        loss.backward()
        if step < 15000:
            result.accumulate(model)
            if step % 100 == 0:
                threshold = 6000 if camera.image_height == camera.image_width else 3000
                densify_and_prune(model, 0.005, extent, 20 if step > threshold else None,
                                  camera.camera_center, result.latitude)
            if step % 3000 == 0:
                model.reset_opacity()
        if step in save_at:
            save(step)
        if step < iterations:
            model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % 100 == 0 or step == iterations:
            print(f"Step {step}/{iterations}  loss {loss.item():.6f}  points {len(model.get_xyz)}")
        del result, loss
        # Release unused blocks only when the allocator has reserved over 8 GiB.
        if step % 100 == 0 and torch.cuda.memory_reserved() > 8 * 2**30:
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Train Seam360GS")
    parser.add_argument("-s", "--source", required=True, type=Path)
    parser.add_argument("-m", "--output", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=sorted(POSE_RATES))
    parser.add_argument("--iterations", default=32000, type=int)
    parser.add_argument("--save-at", type=int, nargs="+", default=[],
                        help="Also save inference checkpoints at these steps")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("Iterations must be positive")
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA")
    if any(step < 1 or step >= args.iterations for step in args.save_at):
        parser.error("Intermediate steps must be positive and below the final step")
    for step in [*args.save_at, args.iterations]:
        checkpoint = args.output / f"model_{step}.pt"
        if checkpoint.exists():
            parser.error(f"Checkpoint already exists at {checkpoint}")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    train, test, extent = load_views(args.source, args.dataset)
    model = initialize(args.source, args.dataset, extent)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    def save(step):
        nonlocal started
        torch.cuda.synchronize()
        now = time.perf_counter()
        peak = torch.cuda.max_memory_allocated() / 2**20
        checkpoint = args.output / f"model_{step}.pt"
        with atomic_output(checkpoint, binary=True) as stream:
            torch.save(dict(scene=args.source.resolve().name, model=model.state_dict(), dataset=args.dataset, extent=extent,
                            train_seconds=now - started, peak_allocated_mib=peak,
                            iterations=step, sh_degree=min(step // 1000, 3),
                            train_views=[v.name for v in train],
                            test_views=[v.name for v in test]), stream)
        started += time.perf_counter() - now

    optimize(model, train, extent, args.dataset, args.iterations, set(args.save_at), save)
    save(args.iterations)


if __name__ == "__main__":
    main()
