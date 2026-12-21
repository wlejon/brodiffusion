# AGENTS.md: brodiffusion

## Role & Boundaries

`brodiffusion` is the pure C++20 diffusion inference library for the **bro** ecosystem, covering image generation (SD1.5, Flux.1, Sana / Sana-Sprint, PixArt-Sigma, Krea 2 Raw/Turbo, Qwen-Image 2.1 incl. reference/edit), image-to-3D Gaussian splats (TripoSplat), text-to-motion (ARDY), and infinite procedural terrain (`terrain-diffusion`).

- **Pure C++20 + Brass MIR only for domain kernels.** No `nvcc`, Objective-C++, or `glslc` here. General ops and fused resblocks/GEGLU (`src/fused.cpp`) route through `brotensor`; domain-specific GPU kernels (`src/triposplat/flow_rope_mir.cpp`, `src/triposplat/splat_pack_mir.cpp`) lower from single-source Brass MIR via `brotensor::interop`. If a generic tensor op is missing, add it to `../brotensor`.
- **Sibling dependencies** (via `bro_dependency()` in `cmake/bro_deps.cmake`, tracking `main`): `bromath`, `bronze` (+ `brass`), `brotensor`, `broimage`, `brolm` (tokenizers & text encoders), and `brovisionml` (DINOv3/BiRefNet for TripoSplat in `brodiffusion_api`). Vendored header-only `third_party/fastnoiselite` stays `PRIVATE` behind pimpl.
- **Runtime dispatch:** CPU (FP32) by default; CUDA, Metal, or Vulkan (FP16/BF16, optional INT8) selected at runtime when built with the corresponding `BROTENSOR_WITH_*` flag.
- **JavaScript binding (`brodiffusion_api`):** Mounts `bro.diffusion` (pipelines, `PipelineState`, LoRA, ControlNet, VAE, Krea 2 / Qwen-Image hooks, terrain) and `bro.triposplat`.

## Build & Test

```bash
# Linux / macOS (Ninja, single-config)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# GPU backends (forward to brotensor)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_CUDA=ON
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_METAL=ON
cmake -B build_vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DBROTENSOR_WITH_VULKAN=ON

# Windows (MSVC multi-config)
cmake -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Tests requiring downloaded weights or a GPU skip cleanly when absent.

## CMake Options & Targets

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` |
| `BRODIFFUSION_CLI` | `ON` standalone | Build `brodiffusion_cli` (binary `brodiffusion`), `dit_race`, `bench_krea2_kernels`, `bench_terrain` |
| `BRODIFFUSION_ENABLE_API` | `ON` | Build `brodiffusion_api` (`bronze` JS binding) |
| `BRODIFFUSION_KREA2_CAPI` | `ON` standalone | Build `krea2_capi` shared C API library |
| `BRODIFFUSION_QWENIMAGE21_CAPI` | `ON` standalone | Build `qwenimage21_capi` shared C API library |
| `BRODIFFUSION_TESTS` | `ON` standalone | Build ctest suite under `tests/` |
| `BRODIFFUSION_COVERAGE` | `OFF` | Enable `-O0 -g --coverage` (GCC/Clang) |
| `BRODIFFUSION_INSTALL` | `OFF` | Generate install / package-config targets |

**Targets:** `brodiffusion` (`brodiffusion::brodiffusion`), `brodiffusion_api`, `brodiffusion_cli` (`OUTPUT_NAME brodiffusion`), `dit_race`, `bench_krea2_kernels`, `bench_terrain`, `krea2_capi`, `qwenimage21_capi`.

## Weights & Environment Variables

- Checkpoints live under gitignored `weights/<model>/`. Fetch with `scripts/download-weights.sh` (Linux/macOS), `scripts/download-weights.ps1` (Windows subset), `scripts/download-triposplat.sh`, `scripts/download-ardy.sh`, `scripts/download-terrain-diffusion.sh` + `bronze run scripts/convert-terrain-diffusion.js`. `weights/qwen-image-2.1/` expects HF `Qwen/Qwen-Image-2.1` diffusers layout.
- Weight/test overrides: `BRODIFFUSION_WEIGHTS_DIR`, `BRODIFFUSION_T5_DIR`, `BRODIFFUSION_SD15_DIR`, `BRODIFFUSION_TERRAIN_DIR`, `BRODIFFUSION_DINOV3`, `BRODIFFUSION_KREA2_DIT_REAL`, `BRODIFFUSION_QI21_DIT_REAL`.
- Diagnostics: `BRODIFFUSION_TIME`, `BRODIFFUSION_DISABLE_STEP_GRAPH`, `BRODIFFUSION_FLOW_PROFILE`, `BRODIFFUSION_FLUX_NANCHECK`, `BRODIFFUSION_VAE_DUMP`, `BRO_TRIPOSPLAT_PROFILE`.

## Directory Map

```
include/brodiffusion/   Public headers (pipeline, unet, vae*, dit/, ardy/, terrain/, triposplat/, capi, api)
src/                    Core library + dit/, ardy/, terrain/, triposplat/, detail/, capi/, api/
cli/                    brodiffusion CLI (txt2img, img2img, inpaint, make-mask, t5, bench, *-fwd, terrain-*, ardy-*)
tools/                  dit_race, bench_krea2_kernels, bench_terrain
tests/                  Unit & weight-gated parity tests (ctest)
scripts/                Weight downloaders, terrain converter (Bronze JS), smoke/benchmark helpers
docs/                   models.md, qwenimage21_edit_bindings.md
weights/                Local checkpoints (gitignored)
```

## Load-Bearing Invariants

- **File size:** Keep all source files strictly `< 1,000` lines; decompose before crossing.
- **Sibling edits:** Edit sibling repos in `../<name>`, never in `_deps/<name>-src`.
- **Dependencies track `main`:** `cmake/bro_deps.cmake` resolves existing target → `../<name>` → GitHub `main` (no commit pins on `main`).
- **Zero Python:** Pure C++20 runtime/build/tests; scripts use POSIX shell / PowerShell / Bronze JS only.
- **PIC enabled globally:** `CMAKE_POSITION_INDEPENDENT_CODE ON` is set before `bro_dependency()` so static libs link cleanly into `krea2_capi` / `qwenimage21_capi` shared libraries on ELF.
