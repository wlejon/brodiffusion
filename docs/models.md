# brodiffusion Models, CLI & Build Reference

Complete catalog of diffusion families, additional modalities, weight
downloaders and converters, CLI flags, standalone tools, architecture, and build
options for `brodiffusion`.

Every model family is ported weight-for-weight from its Hugging Face `diffusers`
or reference implementation and checked component-by-component (text encoder,
denoiser, VAE, scheduler) within FP16/BF16 tolerance (see the reference cases
in `tests/`).

## Image Model Families

All image families run end-to-end through `brodiffusion txt2img --model <dir>`
against a downloaded diffusers model directory; the loader reads
`model_index.json` and auto-detects the family.

| Family | Text encoder | Denoiser | Scheduler | Notes |
|---|---|---|---|---|
| Stable Diffusion 1.5 | CLIP | U-Net | DDIM / LCM | img2img, inpaint, ControlNet, LoRA, optional INT8 U-Net |
| Flux.1 | CLIP-pooled + T5-XXL | DiT, double/single-stream joint attention | flow-match Euler | `schnell` defaults to 4 steps; img2img |
| Sana / Sana-Sprint | Gemma-2 | linear-attention DiT | flow-match Euler / SCM (TrigFlow) | native 1024px; Sprint is the 2-step guidance-distilled variant |
| PixArt-Sigma | T5-XXL | DiT (ada-norm-single) | DPM-Solver++ (2M) | native 1024px |
| Krea 2 (Raw / Turbo) | Qwen3-VL, 12 tapped decoder layers | single-stream flow-matching DiT | flow-match Euler | Turbo is the distilled, no-CFG, 8-step checkpoint; LoRA as runtime adapters (INT8-safe, live rescale), optional INT8 DiT |
| Qwen-Image 2.1 | Qwen3-VL-8B, last hidden state | block-causal single-stream DiT, prefix KV cache | flow-match Euler (dynamic shift) | native 1024px, 40 steps, `true_cfg_scale` 1.0 (no CFG by default); 16x RGBA VAE, 64-ch unpacked latents; INT8 text encoder and DiT by default on a GPU (BF16 for both does not fit 24 GB) |

For Qwen-Image 2.1 reference/edit conditioning, see
[qwenimage21_edit_bindings.md](qwenimage21_edit_bindings.md).

## Additional Modalities (3D, Motion, Terrain)

Three additional ports extend beyond 2D image generation. **TripoSplat** has no
CLI subcommand (drive it through its C++ headers or `bro.triposplat`); **ARDY**
and **terrain-diffusion** expose both C++ headers and `ardy-*` / `terrain-*`
CLI subcommands (and terrain is also exposed through `brodiffusion_api`). Each
is validated against its reference implementation.

### TripoSplat: single image → 3D Gaussian splats

The generative core of
[VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat): a Flux.2 VAE
image encoder, a flow-matching DiT, and an `OctreeGaussianDecoder` producing up
to 262,144 splats. Headers live under `brodiffusion/triposplat/`.
`brodiffusion` owns the generative core; the image encoders (DINOv3 + BiRefNet)
live in `brovisionml` and the renderer / `GaussianSplatCloud` container live in
`bromesh`.

### ARDY: text → humanoid motion

[nvidia/ARDY-G1-RP](https://huggingface.co/nvidia/ARDY-G1-RP-25FPS-Horizon52),
autoregressive text-to-motion for the Unitree G1. Headers live under
`brodiffusion/ardy/`: a G1 skeleton + forward kinematics + motion-rep codec
(`motion_rep.h`), an FSQ motion-tokenizer decoder, a two-stage x0-prediction
denoiser, LLM2Vec text conditioning (via `brolm`), and `ArdyMotionGenerator`,
which rolls arbitrary-length sequences out window-by-window with CFG and
detokenizes them to explicit 414-dim motion features.

### terrain-diffusion: infinite procedural worlds

[xandergos/terrain-diffusion](https://huggingface.co/xandergos/terrain-diffusion-30m)
(arXiv 2512.08309), a learned replacement for Perlin noise: infinite,
deterministic, randomly-accessible terrain with elevation *and* climate.
Headers live under `brodiffusion/terrain/`. Three EDM2 magnitude-preserving
UNets (`mp_unet.h`) run as a lazily-materialized, tile-cached DAG
(`infinite_tensor.h`) so any region is a pure function of `(seed, position)`:
a region generates identically whether or not its neighbours ever existed.

| Stage | Cell size | Output |
|---|---|---|
| coarse | 7.7 km | 6ch elevation + climate, conditioned on a synthetic Perlin climate map |
| latent | `native_resolution * 8` m | 5ch latents, two TrigFlow steps |
| decoder | `native_resolution` m (30 m default) | elevation Laplacian residual |

`WorldPipeline::elevation(i1, j1, i2, j2)` returns elevation in metres at native
resolution, reconstructed from the decoder's high-pass band and the latent map's
low-frequency band.

## Weights & Converters

Model weights are not bundled (`weights/` is gitignored).
`scripts/download-weights.sh` (macOS/Linux, plain `curl`) or
`scripts/download-weights.ps1` (Windows, `hf` CLI) fetch checkpoints into
`weights/<model>/` as diffusers-format directories loadable via `--model`:

```bash
scripts/download-weights.sh sd15                # SD1.5 components
scripts/download-weights.sh lcm-dreamshaper     # LCM-distilled Dreamshaper-7
scripts/download-weights.sh clip-vit-l-14       # OpenAI CLIP ViT-L/14
scripts/download-weights.sh flux-schnell        # Flux.1-schnell (sharded; ~34 GB)
scripts/download-weights.sh t5-xxl              # just the T5-XXL text encoder (~9.5 GB)
scripts/download-weights.sh controlnet-canny    # SD1.5 ControlNet (also -depth / -openpose)
scripts/download-weights.sh sana-600m           # Sana 0.6B, 1024px
scripts/download-weights.sh sana-1.6b           # Sana 1.6B, 1024px
scripts/download-weights.sh sana-sprint-0.6b    # Sana-Sprint (2-step, guidance-distilled)
scripts/download-weights.sh sana-sprint-1.6b
scripts/download-weights.sh pixart-sigma        # PixArt-Sigma-XL-2-1024-MS
scripts/download-weights.sh krea-2-raw          # Krea 2 (real CFG, 28 steps)
scripts/download-weights.sh krea-2-turbo        # Krea 2 Turbo (distilled, no CFG, 8 steps)
scripts/download-weights.sh krea-2-loras        # Krea 2 style LoRAs
```

`scripts/download-weights.ps1` (Windows) supports the core subset (`sd15`,
`lcm-dreamshaper`, `clip-vit-l-14`, `flux-schnell`, `t5-xxl`,
`controlnet-canny`, `controlnet-depth`, `controlnet-openpose`):

```powershell
pwsh scripts/download-weights.ps1 -Model sd15
pwsh scripts/download-weights.ps1 -Model lcm-dreamshaper
pwsh scripts/download-weights.ps1 -Model clip-vit-l-14
```

For **Qwen-Image 2.1**, place the Hugging Face `Qwen/Qwen-Image-2.1` diffusers
directory at `weights/qwen-image-2.1/` (`processor/`, `text_encoder/`,
`transformer/`, `vae/`).

For rate-limited repos, export `HF_TOKEN=hf_...` before running the `.sh`
script.

### 3D, Motion & Terrain Weights

- **TripoSplat** (the image-encoder half is fetched by `brovisionml`):

  ```bash
  scripts/download-triposplat.sh all        # vae + dit + decoder (~1.6 GB)
  scripts/download-triposplat.sh vae        # Flux.2 VAE only         (~336 MB)
  scripts/download-triposplat.sh dit        # flow-matching DiT       (~741 MB)
  scripts/download-triposplat.sh decoder    # OctreeGaussian decoder  (~576 MB)
  ```

- **ARDY:** downloads into `weights/ardy-g152/` (FSQ tokenizer + denoiser +
  normalisation stats, ~774 MB); the text frontend also needs an LLM2Vec encoder
  loaded through `brolm`:

  ```bash
  scripts/download-ardy.sh [--out-dir DIR] [--force]
  ```

- **terrain-diffusion:** downloads into `weights/terrain-diffusion-30m/`
  (~1.14 GB fp32; 30 m/cell for playable worlds, `--90m` for more expansive
  maps):

  ```bash
  scripts/download-terrain-diffusion.sh [--90m] [--out-dir DIR]
  bronze run scripts/convert-terrain-diffusion.js -- [--src DIR] [--dst DIR]
  ```

  `--src` defaults to `weights/terrain-diffusion-30m` and `--dst` to
  `<src>-bro`, so with no arguments the two commands chain. The conversion is
  required, not a repack: EDM2's `MPConv` force-normalizes every weight at
  inference time, so the converter pre-folds that normalisation and gain into
  flat `{coarse,base,decoder}.safetensors` alongside a resolved `config.json`.
  It also needs `synthetic_map_stats.json`, which holds the quantile tables
  matching synthetic climate fields onto Earth's real marginals (built offline
  from ETOPO + WorldClim rasters).

## CLI Reference

Point `--model` at a downloaded diffusers directory; each family supplies its
own reference defaults for resolution, steps, and guidance (e.g. Sana and
PixArt-Sigma default to native 1024px; Krea 2 Turbo defaults to 8 steps with no
CFG):

```bash
brodiffusion --version

brodiffusion txt2img --model <dir> --prompt "a cat astronaut" --out cat.png \
                     [--negative <text>] [--steps N] [--cfg F] \
                     [--width N] [--height N] [--seed N] \
                     [--image <png>]... [--output-resolution N] [--no-jit]
```

SD1.5 also accepts explicit per-component files instead of `--model`, plus
`img2img`, `inpaint`, `make-mask`, `t5`, and `bench`:

```bash
brodiffusion txt2img --text  <text_encoder.safetensors> \
                     --unet  <unet.safetensors> \
                     --vae   <vae.safetensors> \
                     --vocab <vocab.json> --merges <merges.txt> \
                     --prompt "a cat astronaut" --out cat.png \
                     [--negative <text>] [--steps N] [--cfg F] \
                     [--width N] [--height N] [--seed N] \
                     [--scheduler ddim|lcm] [--noise internal|torch] \
                     [--latent-in <f32>] [--latent-out <f32>] \
                     [--lora <path>[:<scale>]]... [--lcm-lora <path>] \
                     [--quantize-unet] \
                     [--control <weights> --control-image <png> \
                      [--control-scale F] [--control-window S:E]]...

brodiffusion img2img  --init <png> [--strength F] [--vae-sample] ...   # SD1.5 and Flux
brodiffusion inpaint  --init <png> --mask <png> [--strength F] ...     # SD1.5 only
brodiffusion make-mask --out <png> [--width N] [--height N]            # center-square mask
brodiffusion t5       --weights <st> --tokenizer <json> --prompt <text> \
                      [--max-length N] [--quantize]                    # T5-XXL encoder check

brodiffusion bench    --text <st> --unet <st> --vae <st> \
                      --vocab <vocab.json> --merges <merges.txt> \
                      [--steps N] [--iters N] [--warmup N] \
                      [--scheduler ddim|lcm] [--lora <path>[:<scale>]]...
```

Additional component, terrain, and ARDY subcommands on the `brodiffusion` CLI:

- **Single-component forward/parity drivers:** `pixart-fwd`, `krea2-vae-fwd`,
  `krea2-text-fwd`, `krea2-fwd`, `qi21-vae-fwd`, `qi21-text-fwd`, `qi21-fwd`.
- **Terrain drivers:** `terrain-unet-fwd`, `terrain-laplacian`,
  `terrain-coarse`, `terrain-sample`, `terrain-rng`, `terrain-synth`,
  `terrain-itensor`.
- **ARDY motion drivers:** `ardy-motionrep-fwd`, `ardy-fsq-detok`,
  `ardy-backbone-fwd`, `ardy-denoiser-fwd`, `ardy-sample`, `ardy-generate`,
  `ardy-detok-motion`, `ardy-text-feat`.

Standalone benchmark/diagnostic executables built alongside the CLI (when
`BRODIFFUSION_CLI=ON`):

- `dit_race` (`tools/dit_race.cpp`): DiT-only nondeterminism harness (no
  T5/VAE) for `compute-sanitizer` race checks.
- `bench_krea2_kernels` (`tools/bench_krea2_kernels.cpp`): Krea 2 kernel-shape
  microbenchmark (GEMM / flash-attention attribution).
- `bench_terrain` (`tools/bench_terrain.cpp`): per-UNet microbenchmark and
  end-to-end `WorldPipeline` timing harness.

### Notable Flags & Output

- `--image <png>` (repeatable) and `--output-resolution N`: Qwen-Image 2.1
  condition/reference image inputs (canvas aspect derives from the last image at
  `--output-resolution`, default `1024`, when `--width`/`--height` are omitted).
- `--no-jit`: global flag accepted by every subcommand; disables trace-JIT
  fusion sites and runs eager op sequences instead.

- `--lora <path>[:<scale>]`: merges a LoRA into the loaded weights before
  generation (repeatable, scale defaults to `1.0`, may be negative). Both
  kohya-ss/A1111 and diffusers/PEFT key conventions are auto-detected.
  `--lcm-lora <path>` is sugar for running an LCM-LoRA on a vanilla SD1.5 U-Net.
- `--control <weights> --control-image <png>`: registers a ControlNet (SD1.5
  only, stackable); `--control-window S:E` restricts one to a fraction of the
  schedule (default `0:1`).
- `img2img` / `inpaint`: re-use the `txt2img` flags; `--init` encodes a source
  image with the VAE encoder and noises it per `--strength`; `inpaint` adds a
  binary `--mask` (white = inpaint, black = keep).
- `--noise torch`: reproduces a PyTorch reference run's starting latent for a
  given `--seed`; `--latent-in` / `--latent-out` load or dump raw FP32 latents
  for cross-implementation diffing.
- `--quantize-unet`: INT8 weight quantization is GPU-only and ignored on the
  CPU backend.
- `--out`: writes an RGB **PNG** via `broimage`. The library itself stays
  codec-agnostic: `Pipeline::generate()` returns an RGB host buffer
  (`3 * H * W` FP32, NCHW, in `[-1, 1]`) for consumers to encode as needed.

## Architecture, Build, and Layout

`brodiffusion` compiles as pure C++20 without `nvcc`, Objective-C++, or
`glslc`: SD1.5's fused ops route through `brotensor`'s fused GPU ops
(`src/fused.cpp`), and TripoSplat's domain kernels
(`src/triposplat/flow_rope_mir.cpp`, `src/triposplat/splat_pack_mir.cpp`) lower
from single-source Brass MIR to PTX, MSL, or SPIR-V via `brotensor::interop`.

`brotensor` always builds its CPU backend; GPU backends are additive (CUDA and
Metal are mutually exclusive; Vulkan sits beside either and is the AMD GPU
backend). The device is chosen at runtime (FP32 on CPU, FP16/BF16 on CUDA,
Metal, or Vulkan) with no rebuild required.

### CMake Options

| Option | Default | Effect |
|---|---|---|
| `BROTENSOR_WITH_CUDA` | `OFF` | Build `brotensor` with the CUDA GPU backend |
| `BROTENSOR_WITH_METAL` | `OFF` | Build `brotensor` with the Metal GPU backend |
| `BROTENSOR_WITH_VULKAN` | `OFF` | Build `brotensor` with the Vulkan GPU backend (needs Vulkan headers/loader) |
| `BRODIFFUSION_CLI` | on when top-level | Build `brodiffusion` CLI plus `dit_race`, `bench_krea2_kernels`, and `bench_terrain` |
| `BRODIFFUSION_KREA2_CAPI` | on when top-level | Build `krea2_capi`, a flat C API shared library over Krea 2 components for research bindings |
| `BRODIFFUSION_QWENIMAGE21_CAPI` | on when top-level | Build `qwenimage21_capi`, the research C API shared library for Qwen-Image 2.1 |
| `BRODIFFUSION_ENABLE_API` | `ON` | Build `brodiffusion_api`, the `bronze` JavaScript binding `bro` links (needs `bronze` + `brass`) |
| `BRODIFFUSION_TESTS` | `ON` | Build the test suite (runs when `brodiffusion` is the top-level project) |
| `BRODIFFUSION_COVERAGE` | `OFF` | Enable `-O0 -g --coverage` instrumentation (GCC/Clang) |
| `BRODIFFUSION_INSTALL` | `OFF` | Generate `install` / `find_package` targets |

### Dependency Resolution & Workspace Layout

Each ecosystem dependency is declared via `bro_dependency()` in
`CMakeLists.txt` (`cmake/bro_deps.cmake`) and resolves in ecosystem order:

1. An existing target (a superbuild such as `bro` added it) wins.
2. A working tree beside this repo, `../<name>` (override with
   `-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`):

   ```text
   projects/
   ├── bromath/          # header-only math
   ├── brotensor/        # tensor + compute, CPU + GPU
   ├── broimage/         # image decode/encode + host preproc
   ├── brolm/            # tokenizers + text encoders
   ├── brovisionml/      # DINOv3 / BiRefNet image encoders
   ├── bronze/           # JavaScript runtime the api binds
   ├── brass/            # bronze's code generator
   └── brodiffusion/     # this repo
   ```

3. The head of its `main` branch (or the commit the top-level project's
   `cmake/bro_lock.cmake` names), fetched at configure.

The configure log reports where each dependency came from.
[bronze](https://github.com/wlejon/bronze) and
[brass](https://github.com/wlejon/brass) compile inside this build tree because
`brodiffusion_api` binds across `bronze`'s C++ embed boundary and must compile
against the same `bronze` as the program that loads it; pass
`-DBRODIFFUSION_ENABLE_API=OFF` to skip the binding.

### JavaScript API

`src/api/` builds `brodiffusion_api`, the `bronze` binding `bro` installs as
`bro.diffusion` (pipelines, step-wise `PipelineState`, LoRA, ControlNet, VAE,
Krea 2 / Qwen-Image hooks, terrain) and `bro.triposplat`. See `bro`'s
[diffusion-api.js](https://github.com/wlejon/bro/blob/main/docs/diffusion-api.js),
[diffusion-control-api.js](https://github.com/wlejon/bro/blob/main/docs/diffusion-control-api.js),
[triposplat-api.js](https://github.com/wlejon/bro/blob/main/docs/triposplat-api.js),
and
[terrain-api.js](https://github.com/wlejon/bro/blob/main/docs/terrain-api.js).

### Platforms & CI

Windows (MSVC), Linux (GCC, Clang), and macOS (Apple Silicon) build and run the
CPU backend in CI, plus `gcovr` coverage. Tests needing downloaded weights or a
GPU skip when absent, so the suite passes on a CPU-only checkout. GPU backends
(CUDA on Windows/Linux, Metal on macOS, Vulkan on Windows/Linux for AMD and
NVIDIA) are verified on hardware.
