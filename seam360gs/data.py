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

import json
import math
import random
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image

from . import colmap
from .gaussians import Gaussians

RICOH_SCENES = {
    "bricks", "bridge", "bridge_under", "cat_tower", "center", "farm",
    "flower", "gallery_chair", "gallery_park", "gallery_pillar", "garden", "poster",
}


class Camera(NamedTuple):
    name: str
    path: Path
    image_width: int
    image_height: int
    FoVx: float
    FoVy: float
    R_ref: np.ndarray
    world_view_transform: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor

    raw: bool = False

    def target(self):
        if self.raw:
            import cv2
            bgr = cv2.imdecode(np.fromfile(self.path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode {self.path}")
            resized = cv2.resize(bgr, (self.image_width, self.image_height),
                                 interpolation=cv2.INTER_AREA)
            pixels = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        else:
            with Image.open(self.path) as image:
                pixels = np.array(image.convert("RGB"))
        return (torch.from_numpy(pixels) / 255.).permute(2, 0, 1).to(self.camera_center.device)


def world_to_view(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)

def projection_matrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def _camera(extr, intr, folder, device):
    path = folder / Path(extr.name).name
    with Image.open(path) as image:
        width, height = image.size
    if intr.model == "OPENCV_SPHERICAL":
        fx = fy = intr.height
    elif intr.model == "PINHOLE":
        fx, fy = intr.params[:2]
    elif intr.model == "SIMPLE_PINHOLE":
        fx = fy = intr.params[0]
    else:
        raise ValueError(f"Unsupported camera model {intr.model}")
    fovx = 2 * math.atan(intr.width / (2 * fx))
    fovy = 2 * math.atan(intr.height / (2 * fy))
    ref = colmap.quaternion_to_rotation(extr.qvec).T
    matrix = world_to_view(ref, extr.tvec)
    return _view(path, width, height, fovx, fovy, ref, matrix, device)


def _view(path, width, height, fovx, fovy, ref, matrix, device, raw=False):
    view = torch.tensor(matrix, device=device).T
    proj = projection_matrix(0.01, 100., fovx, fovy).T.to(device)
    camera = Camera(path.stem, path, width, height, fovx, fovy, ref, view,
                    (view[None] @ proj[None])[0], view.inverse()[3, :3], raw)
    return camera, np.linalg.inv(matrix)[:3, 3]


def _roam_views(root, device):
    records = json.loads((root / "pose_c2w.json").read_text(encoding="utf8"))
    folder = root / "images"
    available = {f.name for f in folder.iterdir() if f.is_file()}
    seen = set()

    def split(key):
        rows = []
        for entry in records[key]:
            name = Path(entry["rgb_file"]).name
            if name not in available:
                raise FileNotFoundError(folder / name)
            if Path(name).stem in seen:
                raise ValueError(f"Duplicate frame {name}")
            seen.add(Path(name).stem)
            c2w = np.asarray(entry["transform_matrix"], dtype=np.float64)
            if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
                raise ValueError(f"Invalid camera pose for {name}")
            u, _, vt = np.linalg.svd(c2w[:3, :3])
            ref = u @ vt
            if np.linalg.det(ref) < 0:
                raise ValueError(f"Invalid camera orientation for {name}")
            matrix = world_to_view(ref, -ref.T @ c2w[:3, 3])
            rows.append(_view(folder / name, 1520, 760, math.pi / 2,
                              2 * math.atan(0.5), ref, matrix, device, raw=True))
        return sorted(rows, key=lambda row: int(row[0].name))

    return split("train"), split("test")


def load_views(root, dataset, device="cuda"):
    root = Path(root)
    if dataset == "360roam" and (root / "pose_c2w.json").is_file():
        train, test = _roam_views(root, device)
    else:
        train, test = _colmap_views(root, device)
    return _prepare_views(root, dataset, train, test)


def _colmap_views(root, device):
    root = Path(root)
    folder = root / "output_dir" / "colmap"
    images = root / "images" if (root / "images").is_dir() else root / "imgs"
    if all((folder / f"{key}.bin").exists() for key in ("images", "cameras")):
        poses = colmap.read_extrinsics_binary(folder / "images.bin")
        lenses = colmap.read_intrinsics_binary(folder / "cameras.bin")
    else:
        poses = colmap.read_extrinsics_text(folder / "images.txt")
        lenses = colmap.read_intrinsics_text(folder / "cameras.txt")
    # COLMAP can include poses outside the released image subset.
    available = {f.name for f in images.iterdir() if f.is_file()}
    rows = [_camera(p, lenses[p.camera_id], images, device) for p in poses.values()
            if Path(p.name).name in available]
    rows.sort(key=lambda row: int(row[0].name))
    return _split_ricoh(root, rows)


def _split_ricoh(root, rows):
    available = {camera.name for camera, _ in rows}
    if len(available) != len(rows):
        raise ValueError("Duplicate camera IDs in Ricoh360")
    assigned = set()
    splits = []
    for key in ("train", "test"):
        path = root / f"{key}.txt"
        ids = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        names = set(ids)
        if len(names) != len(ids) or names & assigned:
            raise ValueError(f"Duplicate or overlapping view IDs in {path}")
        if names - available:
            raise ValueError(f"Missing images or poses for {sorted(names - available)[:5]} in {path}")
        assigned.update(names)
        splits.append([row for row in rows if row[0].name in names])
    if available - assigned:
        raise ValueError(f"Unassigned views in {root}: {sorted(available - assigned)[:5]}")
    return tuple(splits)


def _prepare_views(root, dataset, train, test):
    if {c.name for c, _ in train} & {c.name for c, _ in test}:
        raise ValueError("Training and evaluation views overlap")
    if len(train) < 2 or not test:
        raise ValueError("Expected at least two training views and one test view")
    centers = np.stack([center for _, center in train], axis=1)
    distances = np.linalg.norm(centers - centers.mean(axis=1, keepdims=True), axis=0)
    extent = distances.max() * 1.1
    if dataset == "ricoh360" and root.name in RICOH_SCENES:
        extent *= 10
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid camera extent")
    random.shuffle(train)
    random.shuffle(test)
    return [c for c, _ in train], [c for c, _ in test], float(extent)


def read_points(root):
    folder = Path(root) / "output_dir" / "colmap"
    ply = folder / "points3D.ply"
    if (Path(root) / "pose_c2w.json").is_file():
        ply = Path(root) / "scene.ply"
        if not ply.exists():
            ply = Path(root) / (Path(root).name + ".ply")
        if not ply.exists():
            raise FileNotFoundError(f"Missing scene point cloud in {root}")
    if ply.exists():
        from plyfile import PlyData
        v = PlyData.read(str(ply))["vertex"]
        xyz = np.stack([v[k] for k in ("x", "y", "z")], axis=1)
        rgb = np.stack([v[k] for k in ("red", "green", "blue")], axis=1)
    elif (folder / "points3D.bin").exists():
        xyz, rgb, _ = colmap.read_points3D_binary(folder / "points3D.bin")
    else:
        xyz, rgb, _ = colmap.read_points3D_text(folder / "points3D.txt")
    if len(xyz) < 4:
        raise ValueError("Need at least four points for three-neighbor initialization")
    return xyz, rgb / 255.


def initialize(root, dataset, extent, device="cuda"):
    from simple_knn._C import distCUDA2

    points, colors = read_points(root)
    xyz = torch.as_tensor(points, dtype=torch.float32, device=device).contiguous()
    rgb = torch.as_tensor(colors, dtype=torch.float32, device=device)
    dc = (rgb - 0.5) / 0.28209479177387814
    n = len(xyz)
    distances = distCUDA2(xyz).clamp_min(1e-7)
    scaling = distances.sqrt().log()[:, None].repeat(1, 3)
    rotation = xyz.new_zeros(n, 4)
    rotation[:, 0] = 1
    p = xyz.new_full((n, 1), 0.1)
    return Gaussians(xyz, dc[:, None].contiguous(), xyz.new_zeros(n, 15, 3),
                     torch.log(p / (1 - p)), scaling, rotation, xyz.new_zeros(2, 3),
                     xyz.new_zeros(1, 3, 64, 128), xyz.new_zeros(1, 3, 64, 128),
                     dataset, extent)
