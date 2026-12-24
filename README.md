# Rime Reality View

A 360° panoramic / surround-camera third-person 3D world reconstruction & visualization runtime, built as a downstream fork of [OpenRealityView/open-reality-view](https://github.com/OpenRealityView/open-reality-view).

Feed in horizon-stabilized 6-camera surround views sliced from dual-fisheye / 360° panoramic footage (or Argoverse 2 / Tesla / PandaSet logs), and **Rime Reality View** builds a causal streaming 3D Gaussian world on GPU and renders a free-viewpoint third-person view around a customizable ego model (motorcycle, road bicycle, car, or any `.glb`/`.obj`/`.ply`/`.npz` asset).

> **Research and non-commercial use only.** This fork preserves the upstream
> [PolyForm Noncommercial License 1.0.0](LICENSE) from [OpenRealityView/open-reality-view](https://github.com/OpenRealityView/open-reality-view).
> Pretrained models (`DA3METRIC-LARGE`, `NVIDIA Difix`, etc.) carry their own licences — see [`THIRD_PARTY.md`](THIRD_PARTY.md).

![Rime Reality View — Motorcyclist third-person view with Difix refinement](docs/rime/moto_difix_chase.jpg)

*Real-world 360° panoramic waterfront ride sliced into 6 co-located pinhole views (`front`, `left_pillar`, `right_pillar`, `left_repeater`, `right_repeater`, `back`) with horizon-leveled 6DoF poses, `DA3METRIC-LARGE` metric depth, streaming 3D Gaussians, and a custom motorcyclist ego model.*

---

## Showcase

| 360° Orbit Side View (Motorcyclist + Difix) | Custom Ego Swap: Road Cyclist (+ Difix) |
| :---: | :---: |
| ![Motorcyclist side orbit view](docs/rime/moto_difix_side.jpg) | ![Cyclist chase view](docs/rime/cyclist_difix_chase.jpg) |

| Fast Mode: Projective Texture (`refine: null`, 1280×720) | Refined Mode: Single-Step Diffusion (`refine: difix`, 1024×576) |
| :---: | :---: |
| ![Projective texture mode](docs/rime/moto_projtex_chase.jpg) | ![Difix refined mode](docs/rime/moto_difix_chase.jpg) |

*Bottom & right strips show the 6 synchronized surround pinhole input streams; the main viewport is the synthesized virtual third-person camera (`--tour`: chase → 360° orbit → front view).*

---

## What's New in Rime Reality View

Built cleanly on top of upstream [`80a0db0`](https://github.com/OpenRealityView/open-reality-view/commit/80a0db0) (tracked on `upstream-main`) with minimal upstream surface area so future upstream updates can be merged cleanly:

1. **Windows Native CUDA Support**
   - Guards Unix-only `signal.SIGUSR1` in `scripts/run_live.py`.
   - Disables `torch.compile` (`triton`-dependent fast path) on Windows in `rv/generator/difix_refiner.py` and falls back to online Hugging Face download when local cache is absent.
2. **Co-located 6-Camera Panoramic Rig & `DA3METRIC-LARGE` Support**
   - Supports monocular metric depth models (`cam_enc is None`, e.g. `depth-anything/DA3METRIC-LARGE`) with processed focal-length scaling (`f_proc / 300.0`) in `rv/encoder/da3.py`.
   - Handles `pred.conf is None` in `rv/splat/da3_source.py`.
   - Gracefully falls back when co-located virtual cameras (zero inter-camera baseline sliced from 360° ERP) trigger `Degenerate covariance rank` during Umeyama pose alignment.
3. **Custom Ego 3D Model Replacement & Camera Framing**
   - New [`rv/compose/ego_model.py`](rv/compose/ego_model.py): loads `.glb`, `.gltf`, `.obj`, `.ply`, or pre-baked `.npz` ego models into AV2 ego-frame Gaussians (`+X` forward, `+Y` left, `+Z` up, grounded at `z = 0`) with directional sunlight + hemisphere ambient shading and elliptical ground contact shadow.
   - Configurable chase-camera framing (`cam_distance`, `cam_height`, `cam_look_ahead`) in `scripts/run_live.py` so smaller ego subjects (cyclists / motorcycles) frame naturally.
   - Bundled ready-to-use ego assets: [`assets/cyclist.glb`](assets/cyclist.glb) and [`assets/motorcyclist.npz`](assets/motorcyclist.npz).

---

## Rendering Modes & Measured Performance

Verified on **Windows 11 + NVIDIA RTX 3090 (24 GB VRAM, CUDA 12.8)** on an 8-second horizon-stabilized 6-camera panoramic ride (`1008×672 × 6` input streams @ 10 Hz, `DA3METRIC-LARGE` @ 504 px):

| Mode | Render Res | Config Highlights | Gaussians (Static) | Wall Time (60–80 ticks) | Peak VRAM | Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Fast (Projective Texture)** | `1280×720` | `projective_texture: true`, `texture_memory: true`, `refine: null` | ~8.5M (80 ticks) | ~22 s (~3.7 Hz) | ~6.2 GiB | Sharp camera-projected ground/foliage, supports `--save_world` interactive 3D export |
| **Refined (Difix)** | `1024×576` | `projective_texture: false`, `refine: difix` | ~6.5M (60 ticks) | ~38–55 s (~1.4 Hz) | ~9.0 GiB | Smoother surfaces and cleaner silhouettes via 1-step diffusion refinement |

---

## Quick Start (Windows / Linux)

### 1. Clone & Install

```bash
git clone https://github.com/openrime/Rime-reality-view.git
cd Rime-reality-view

uv venv --python 3.11 .venv
# Install CUDA PyTorch first (example: CUDA 12.8)
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

On Linux/macOS, replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

### 2. Swap the Ego 3D Model in Your YAML Config

Point `ego_car` to any `.glb`, `.gltf`, `.obj`, `.ply`, or `.npz` file (instead of `"basic"` or `"pbr"`), and tighten the follow camera for two-wheelers:

```yaml
# Motorcyclist (bundled pre-baked Gaussians)
ego_car: assets/motorcyclist.npz
cam_distance: 6.8
cam_height: 3.1
cam_look_ahead: 4.2

# Or Road Cyclist (bundled GLB, auto-sampled & shaded on startup)
# ego_car: assets/cyclist.glb
# ego_height_m: 1.78
# ego_radius_m: 0.015
# ego_num_points: 55000
# ego_yaw_deg: 0.0
# ego_up_axis: auto   # "auto", "y", or "z"
```

### 3. Run Headless Demo & Save 3D World

```bash
# Headless tour video (chase -> 360 orbit -> front) + export interactive 3D world
python scripts/run_live.py \
  --config path/to/your_config.yaml \
  --headless --tour \
  --name my_moto_demo \
  --save_world runs/my_moto_world
```

Outputs are written to `runs/<timestamp>_<name>/` (`demo.mp4`, periodic `snapshots/*.jpg`, and `metrics.json`).

### 4. Interactive 3D World Viewer

```bash
python scripts/world_viewer.py --world runs/my_moto_world --port 8765
# Open http://localhost:8765 — drag to orbit, scroll to zoom, Space to play/pause
```

---

## Upstream Sync Workflow

This repository tracks [OpenRealityView/open-reality-view](https://github.com/OpenRealityView/open-reality-view) as `upstream` and keeps a clean mirror branch `upstream-main` so new upstream improvements (e.g. RV-Fix, rasterizer upgrades, new geometry sources) can be pulled in cleanly:

```bash
git remote add upstream https://github.com/OpenRealityView/open-reality-view.git
git fetch upstream
git checkout main
git merge upstream/main
```

---

## Repository Layout

```text
assets/        bundled custom ego 3D assets (cyclist.glb, motorcyclist.npz)
rv/compose/    ego_model.py (custom 3D mesh/Gaussian loader), ego_car, sky, fill, projective texture
rv/data/       causal replay harness, Argoverse 2 / PandaSet / Tesla loaders
rv/encoder/    Depth Anything 3 (DA3 / DA3METRIC-LARGE) & multi-view geometry adapters
rv/splat/      streaming 3D Gaussian map & rasterizers
rv/generator/  Difix / RV-Fix / diffusion refiner wrappers
rv/runtime/    device selection, profiler, memory guard, video writer
scripts/       run_live.py, world_viewer.py, fly_map.py, export_world.py, video_check.py
docs/          ARCHITECTURE.md, DESIGN.md, EXPERIMENTS.md, and docs/rime/ screenshots
```

For full pipeline architecture and upstream experiment history, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Attribution & Licence

- **Upstream project:** [OpenRealityView/open-reality-view](https://github.com/OpenRealityView/open-reality-view)
- **Code licence:** [PolyForm Noncommercial License 1.0.0](LICENSE) (research and non-commercial use only).
- **Pretrained models & third-party assets:** subject to their respective licences; see [`THIRD_PARTY.md`](THIRD_PARTY.md). The bundled `motorcyclist.npz` incorporates sportbike geometry adapted from *Motorcycle* by Poly by Google (CC-BY 3.0).
