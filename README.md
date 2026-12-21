# brodiffusion

[![CI](https://github.com/wlejon/brodiffusion/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/brodiffusion/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/brodiffusion/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/brodiffusion/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Diffusion-model inference written from scratch in C++20: text/reference-to-image,
text-to-motion, and terrain generation via CLI and library, plus image-to-3D
Gaussian splats as a library. Part of the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md).

Inside [bro](https://github.com/wlejon/bro), it backs `bro.diffusion`
(including terrain), `bro.triposplat`, and `bro.motion`. Built on `brotensor`,
`bromath`, `brolm`, `broimage`, and `brovisionml`.

Every model is ported weight-for-weight from Hugging Face `diffusers` and
validated component-by-component. Runtime dispatch selects CPU (FP32) or GPU
(FP16/BF16 on CUDA, Metal, or Vulkan) with no rebuild.

## Models & Modalities

| Model / Module | Modality | Interface | Highlights |
|---|---|---|---|
| **Stable Diffusion 1.5** | text / img → image | CLI + library | CLIP + U-Net, DDIM/LCM, img2img, inpaint, ControlNet, LoRA, INT8 |
| **Flux.1** | text / img → image | CLI + library | CLIP + T5-XXL, joint-attention DiT, flow-match Euler (`schnell` 4-step), img2img |
| **Sana / Sana-Sprint** | text → image | CLI + library | Gemma-2 + linear-attention DiT, native 1024px (Sprint: 2-step) |
| **PixArt-Sigma** | text → image | CLI + library | T5-XXL + ada-norm DiT, DPM-Solver++ (2M), native 1024px |
| **Krea 2 (Raw / Turbo)** | text → image | CLI + library | Qwen3-VL + single-stream DiT, live-rescale LoRA, optional INT8 |
| **Qwen-Image 2.1** | text / ref → image | CLI + library | Qwen3-VL-8B + block-causal DiT, 16x RGBA VAE, INT8 default on GPU |
| **TripoSplat** | image → 3D splats | library (`triposplat/`) + JS API | Flux.2 VAE + flow DiT + `OctreeGaussianDecoder` (up to 262k splats) |
| **ARDY** | text → motion | CLI (`ardy-*`) + library (`ardy/`) + JS API (`bro.motion`) | Unitree G1 autoregressive motion via FSQ + LLM2Vec (414-dim) |
| **terrain-diffusion** | seed → terrain | CLI (`terrain-*`) + library (`terrain/`) + JS API | Infinite tile-cached EDM2 elevation + climate (`WorldPipeline`) |

See [docs/models.md](docs/models.md) for full architecture notes, download
scripts, converters, and CLI flag reference.

## Quick Start

Fetch a diffusers-format model directory and run `txt2img` (the loader reads
`model_index.json` to auto-detect the family and reference defaults):

```bash
scripts/download-weights.sh sd15
brodiffusion txt2img --model weights/sd15 \
                     --prompt "a cat astronaut" --out cat.png

# SD1.5 also supports img2img, inpaint, LoRA, ControlNet, and INT8:
brodiffusion img2img --model weights/sd15 --init cat.png --strength 0.6 \
                     --prompt "watercolor painting" --out cat_wc.png
```

On Windows, run `pwsh scripts/download-weights.ps1 -Model sd15`. Full download
targets, converters, and SD1.5 per-component / LoRA / ControlNet / `img2img` /
`inpaint` flags live in [docs/models.md](docs/models.md#cli-reference).

## Building

`brodiffusion` builds as pure C++20 (no `nvcc`, Objective-C++, or `glslc`); a
plain clone resolves sibling dependencies from `../<name>` or fetches them at
configure:

```bash
# CPU-only (FP32 default)
cmake -B build && cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure

# GPU backends (forward to brotensor: CUDA, Metal, or Vulkan/AMD)
cmake -B build -DBROTENSOR_WITH_CUDA=ON
cmake -B build -DBROTENSOR_WITH_METAL=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON
```

Key CMake options (full table and workspace layout in
[docs/models.md](docs/models.md#architecture-build-and-layout)):

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Enable GPU backend in `brotensor` |
| `BRODIFFUSION_CLI` / `_TESTS` | `ON` standalone | Build the `brodiffusion` CLI and test suite |
| `BRODIFFUSION_ENABLE_API` | `ON` | Build `brodiffusion_api` (`bronze` JS bindings) |
| `BRODIFFUSION_KREA2_CAPI` / `_QWENIMAGE21_CAPI` | `ON` standalone | Flat C API shared libraries for Krea 2 / Qwen-Image 2.1 |
| `BRODIFFUSION_COVERAGE` | `OFF` | Instrument build for gcov / llvm-cov coverage (GCC/Clang) |
| `BRODIFFUSION_INSTALL` | `OFF` | Install static lib + headers (opt-in; prefer `add_subdirectory`) |

Tests needing downloaded weights or a GPU skip when absent. CI covers CPU
builds on Linux (GCC, Clang), Windows (MSVC), and macOS (Apple Silicon).

## Documentation

- [docs/models.md](docs/models.md): full model catalog, TripoSplat / ARDY /
  terrain-diffusion specs, weight scripts, CLI flags, CMake options, and layout.
- [docs/qwenimage21_edit_bindings.md](docs/qwenimage21_edit_bindings.md):
  Qwen-Image 2.1 image-conditioned editing architecture and bindings.
- JavaScript API (`bro`):
  [diffusion-api.js](https://github.com/wlejon/bro/blob/main/docs/diffusion-api.js),
  [diffusion-control-api.js](https://github.com/wlejon/bro/blob/main/docs/diffusion-control-api.js),
  [triposplat-api.js](https://github.com/wlejon/bro/blob/main/docs/triposplat-api.js),
  [terrain-api.js](https://github.com/wlejon/bro/blob/main/docs/terrain-api.js),
  [motion-api.js](https://github.com/wlejon/bro/blob/main/docs/motion-api.js).

## License

[MIT](LICENSE)
