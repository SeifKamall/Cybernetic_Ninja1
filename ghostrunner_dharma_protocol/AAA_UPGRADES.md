# Ghostrunner: Dharma Protocol — AAA Upgrade Notes

## What Was Upgraded
1. **Real-Time 2048x2048 Directional Shadow Mapping (`renderer.py`)**: 3x3 PCF soft shadows tracking the player across rooftops.
2. **Cook-Torrance PBR + 16 Dynamic Neon Point Lights (`renderer.py`)**: GGX specular, Schlick Fresnel, animated raindrop ripple normals on wet rooftops, and real-time point lights from plasma bolts, shurikens, security lasers, grapple anchors, and katana slashes.
3. **HDR Float16 Post-Processing Pipeline (`renderer.py`)**: Depth-based SSAO, 6-pass ping-pong Gaussian Bloom, ACES Filmic Tone Mapping, FXAA anti-aliasing, dynamic chromatic aberration, speed radial blur, and kill-impact flash.
4. **GPU Instancing (`renderer.py`)**: 180 neon rain streaks, 48 flying megacity traffic lanes, and all spark debris rendered in a single GPU-instanced pass.
5. **HUD Dirty-Tracking (`renderer.py`)**: Avoids redundant full-screen CPU-to-GPU RGBA uploads on static frames.
6. **glTF 2.0 Asset Loader (`asset_loader.py`) & PyGLM Acceleration**: Drop Blender `.glb` models into `assets/` and custom `.wav`/`.ogg` Foley into `assets/sfx/` with zero code changes.
7. **Adaptive Audio (`audio.py`)**: Low-pass muffled slow-motion soundtrack crossfade during Sensory Boost, continuous cyberpunk rain ambience bed, and 3D stereo panning support.
8. **Project Hygiene**: Removed stale `__pycache__/` binaries and added `.gitignore`.

## How to Run
```bash
pip install -r requirements.txt
python main.py
```
