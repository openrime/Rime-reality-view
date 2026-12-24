"""Custom ego 3D model loader: converts a .glb / .gltf / .obj / .ply mesh into
surface Gaussians in the AV2 ego frame (+X forward, +Y left, +Z up, ground at z=0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def _sample_mesh_colors(mesh: trimesh.Trimesh, face_idx: np.ndarray, pts: np.ndarray, node_name: str = "") -> np.ndarray:
    """Extract per-sample RGB in [0, 1] from texture, vertex colors, or PBR baseColorFactor."""
    n = len(pts)
    mat = getattr(mesh.visual, "material", None)
    # 1) Try textured UVs if present
    if mat is not None and getattr(mat, "baseColorTexture", None) is not None:
        uv = getattr(mesh.visual, "uv", None)
        if uv is not None and len(uv) == len(mesh.vertices):
            try:
                vc = mesh.visual.to_color().vertex_colors
                if vc is not None and len(vc) == len(mesh.vertices):
                    # Barycentric-nearest vertex color on each sampled face
                    c = vc[mesh.faces[face_idx][:, 0], :3].astype(np.float32) / 255.0
                    return np.clip(c, 0.0, 1.0)
            except Exception:
                pass
    # 2) Try vertex colors
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if len(vc) == len(mesh.vertices) and vc.ndim == 2 and vc.shape[1] >= 3:
            c = vc[mesh.faces[face_idx][:, 0], :3].astype(np.float32)
            if c.max() > 1.5:
                c = c / 255.0
            return np.clip(c, 0.0, 1.0)
    # 3) PBR baseColorFactor
    col = np.array([0.72, 0.72, 0.75], dtype=np.float32)
    if mat is not None:
        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None:
            col = np.array(bcf[:3], dtype=np.float32)
            if col.max() > 1.5:
                col = col / 255.0
    # Make untextured white rubber tires look realistic dark charcoal
    low = node_name.lower()
    if "tire" in low and col.mean() > 0.85:
        col = np.array([0.14, 0.14, 0.15], dtype=np.float32)
    elif "saddle" in low and col.mean() > 0.85:
        col = np.array([0.18, 0.18, 0.20], dtype=np.float32)
    elif "handle" in low and "bracket" not in low and col.mean() > 0.85:
        col = np.array([0.18, 0.18, 0.20], dtype=np.float32)
    return np.tile(np.clip(col, 0.0, 1.0), (n, 1))


def build_ego_model(
    model_path: str | Path,
    *,
    num_points: int = 55000,
    target_height_m: float = 1.78,
    yaw_deg: float = 0.0,
    radius_m: float = 0.015,
    up_axis: str = "auto",
    z_offset_m: float = 0.0,
    x_offset_m: float = 0.0,
    sky: tuple[float, float, float] = (0.62, 0.72, 0.86),
    ground: tuple[float, float, float] = (0.38, 0.36, 0.34),
) -> dict[str, np.ndarray]:
    """Load an external 3D model (.glb/.gltf/.obj/.ply) and convert it into ego-frame Gaussians."""
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ego model not found: {path}")

    if path.suffix.lower() == ".npz":
        d = np.load(str(path))
        return {
            "xyz": np.asarray(d["xyz"], dtype=np.float32),
            "rgb": np.asarray(d["rgb"], dtype=np.float32),
            "radius": np.asarray(d["radius"], dtype=np.float32),
        }

    scene = trimesh.load(str(path), force="scene")
    nodes = list(scene.graph.nodes_geometry)
    if not nodes:
        raise ValueError(f"ego model contains no geometry: {path}")

    # Collect per-node surface areas to allocate sample budget proportionally
    items: list[tuple[str, trimesh.Trimesh, float]] = []
    total_area = 0.0
    for node in nodes:
        T, geom_name = scene.graph[node]
        m = scene.geometry[geom_name].copy()
        m.apply_transform(T)
        area = float(max(m.area, 1e-6))
        items.append((node, m, area))
        total_area += area

    # Heuristic for rigged Blender glTFs where skinned character nodes stay Z-up while rigid props are Y-up
    has_bike_nodes = any(n.lower().startswith("bike_") for n, _, _ in items)

    pts_all: list[np.ndarray] = []
    nrm_all: list[np.ndarray] = []
    rgb_all: list[np.ndarray] = []
    for node, m, area in items:
        count = max(250, int(round(num_points * (area / max(total_area, 1e-6)))))
        pts, fidx = trimesh.sample.sample_surface(m, count)
        nrm = np.asarray(m.face_normals[fidx], dtype=np.float32)
        col = _sample_mesh_colors(m, fidx, pts, node_name=node)

        # Convert to AV2 ego frame (+X forward, +Y left, +Z up)
        if up_axis == "z":
            p_ego = pts.astype(np.float32)
            n_ego = nrm
        elif up_axis == "y":
            p_ego = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], axis=1).astype(np.float32)
            n_ego = np.stack([nrm[:, 0], -nrm[:, 2], nrm[:, 1]], axis=1).astype(np.float32)
        else:
            # auto: handle mixed Z-up skinned rider + Y-up bike nodes, otherwise standard glTF Y-up -> Z-up
            if has_bike_nodes and node.startswith("Mesh004"):
                p_ego = pts.astype(np.float32)
                n_ego = nrm
            else:
                p_ego = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], axis=1).astype(np.float32)
                n_ego = np.stack([nrm[:, 0], -nrm[:, 2], nrm[:, 1]], axis=1).astype(np.float32)

        pts_all.append(p_ego)
        nrm_all.append(n_ego)
        rgb_all.append(col)

    xyz = np.concatenate(pts_all, axis=0)
    nrm = np.concatenate(nrm_all, axis=0)
    albedo = np.concatenate(rgb_all, axis=0)

    # Normalize normals
    nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(nrm_len, 1e-6)

    # Center X/Y around midpoint, ground Z at 0, scale to target_height_m
    cx = 0.5 * (xyz[:, 0].min() + xyz[:, 0].max())
    cy = 0.5 * (xyz[:, 1].min() + xyz[:, 1].max())
    xyz[:, 0] -= cx
    xyz[:, 1] -= cy
    xyz[:, 2] -= xyz[:, 2].min()

    h = float(max(xyz[:, 2].max(), 1e-4))
    scale = float(target_height_m) / h
    xyz *= scale

    # Optional yaw around +Z (degrees)
    if abs(yaw_deg) > 1e-3:
        rad = np.deg2rad(yaw_deg)
        c_, s_ = float(np.cos(rad)), float(np.sin(rad))
        R = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        xyz = xyz @ R.T
        nrm = nrm @ R.T

    xyz[:, 0] += float(x_offset_m)
    xyz[:, 2] += float(z_offset_m)

    # Directional sunlight + hemisphere ambient shading (matches outdoor daylight scene)
    sky_arr = np.array(sky, dtype=np.float32)
    gnd_arr = np.array(ground, dtype=np.float32)
    up = np.clip(nrm[:, 2], -1.0, 1.0)[:, None]
    env = np.where(
        up > 0.0,
        sky_arr * up + (sky_arr * 0.6 + gnd_arr * 0.4) * (1.0 - up),
        gnd_arr * (-up) + (sky_arr * 0.6 + gnd_arr * 0.4) * (1.0 + up),
    )
    sun_dir = np.array([0.35, 0.40, 0.85], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)
    sun = np.clip(nrm @ sun_dir, 0.0, 1.0)[:, None]
    rgb = np.clip(albedo * (0.50 + 0.48 * sun) + env * 0.14, 0.0, 1.0).astype(np.float32)

    rad_arr = np.full(len(xyz), float(radius_m), dtype=np.float32)

    # Add soft elliptical ground contact shadow beneath the ego model
    x_span = max(0.5 * (xyz[:, 0].max() - xyz[:, 0].min()) + 0.15, 0.55)
    y_span = max(0.5 * (xyz[:, 1].max() - xyz[:, 1].min()) + 0.15, 0.35)
    sx, sy = np.meshgrid(
        np.arange(-x_span, x_span + 1e-4, 0.04, dtype=np.float32),
        np.arange(-y_span, y_span + 1e-4, 0.04, dtype=np.float32),
        indexing="ij",
    )
    e = (sx / x_span) ** 2 + (sy / y_span) ** 2
    m = e < 1.0
    shadow_xyz = np.stack([sx[m] + float(x_offset_m), sy[m], np.full(int(m.sum()), 0.015 + float(z_offset_m), dtype=np.float32)], axis=1)
    shadow_rgb = (gnd_arr[None, :] * (0.22 + 0.48 * e[m][:, None])).astype(np.float32)
    shadow_rad = np.full(len(shadow_xyz), 0.032, dtype=np.float32)

    return {
        "xyz": np.concatenate([xyz, shadow_xyz], axis=0).astype(np.float32),
        "rgb": np.concatenate([rgb, shadow_rgb], axis=0).astype(np.float32),
        "radius": np.concatenate([rad_arr, shadow_rad], axis=0).astype(np.float32),
    }
