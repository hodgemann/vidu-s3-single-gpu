[English](README.md) | [中文](README_ZH.md)

# Vidu S3 Avatar Mini on one RTX 4090 or RTX 5090

Run the 19.2B Avatar Mini backbone and optional 12.9B Avatar Refiner on a single GPU. The **24 GB RTX 4090** supports rowwise FP8 and runs the official BF16 Mini weights with CPU offload. The **32 GB RTX 5090** also supports native NVFP4. [RTX 4090 FP8](#offline-inference-on-one-rtx-4090) · [BF16 Mini with CPU offload](#offline-bf16-backbone-with-cpu-offload) · [RTX 5090 NVFP4](#official-example-rtx-5090-benchmark)

The runner encodes text and audio on CPU, encodes the reference images on GPU, then releases each GPU stage before starting the next. It builds the upstream WVAE on the selected device with `parallel=False`, so a plain Python process can run inference without `torchrun` or an NCCL process group. [Upstream Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) · [WVAE issue draft](docs/UPSTREAM_WVAE_ISSUE.md)

**Code only · MIT.** Download weights directly from their publishers. The Vidu territorial and commercial terms and Google's Gemma terms apply to the respective models. [Code license](LICENSE) · [Model terms below](#license-and-model-terms)

- **Native NVFP4 on Blackwell SM120.** PyTorch `torch.nn.functional.scaled_mm` consumes packed E2M1 weights and activations. A fused Triton activation kernel packs nibbles with inline PTX `cvt.rn.satfinite.e2m1x2.f32` and writes E4M3 block scales in `SWIZZLE_32_4_4` order. Rowwise FP8 is selectable independently for either model. [PyTorch scaled_mm](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_mm.html)
- **No additional quantized weight download.** Convert the published grouped INT8 weights once. A pickle-free safetensors cache and JSON sidecar restore the converted model directly on the target device (`9.7 GiB` Mini backbone, `5.2 GiB` Refiner). Measured warm loads on RTX 5090 hit **`2.46 s`** (Mini, OS-cached) and **`0.69–0.75 s`** (Refiner) with `convert_ms = 0`.
- **Encoder-only T5Gemma.** The downloader reads the official weight index, keeps shards containing encoder tensors and skips five decoder-only shards, saving **20.66 GiB**. It verifies each selected file against its published checksum before exposing it to the runner.
- **Two paths to 2× output.** Use the official latent Refiner and high-resolution feedback, or benchmark a pixel-space upscaler on the Mini output. The included benchmark supports `realesr-animevideov3`, `RealESRGAN_x2plus` and bicubic.

Prefer a browser interface for Avatar Mini? [Vidu S3 Studio](https://github.com/hodgemann/vidu-s3-studio) lets you queue takes, edit caption timelines, and add timed image references.

## Quick start

Set up from this repository on Linux x86-64 with a CUDA 13-compatible driver and either `uv` or `conda` on `PATH`. The upstream GPU wheels target CPython 3.14 and PyTorch `2.11.0+cu130`. Allow host RAM for CPU conditioning and conversion, and local disk for the upstream files, converted weights and temporary files during cache replacement. [Upstream requirements](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/requirements.txt) · [GPU compute capabilities](https://developer.nvidia.com/cuda/gpus)

Steps 1 and 2 set up both GPUs. Steps 3 and 4 run NVFP4 on the RTX 5090. For the RTX 4090, continue after step 2 with one of these commands. [FP8](#offline-inference-on-one-rtx-4090) · [BF16 with CPU offload](#offline-bf16-backbone-with-cpu-offload)

1. **Set up the workspace.** The script installs the upstream environment and this package in editable mode.

   ```bash
   export VIDU_S3_ROOT="${VIDU_S3_ROOT:-$PWD/vidu-s3-workspace}"
   bash scripts/setup_env.sh
   PY="$VIDU_S3_ROOT/venv/bin/python"
   CACHE="$VIDU_S3_ROOT/quant_cache"
   ```

2. **Download Avatar Mini and its conditioners.** For the Hugging Face default, accept Google's model terms and authenticate with a read token using `hf auth login` from the workspace environment or `HF_TOKEN`. Enable read access to public gated repositories when using a fine-grained token. For the mainland China mirror, select `--source modelscope`. Mirrors carry the same model terms. Add `--dry-run` to list files and sizes. Omit `--skip-refiner` to fetch the Refiner as well. [Google T5Gemma access](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)

   ```bash
   "$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" --skip-refiner
   ```

3. **Run the official example and write the cache.** An empty cache gives a cold run. The default image, audio and prompt come from the upstream checkout.

   ```bash
   "$PY" scripts/run_avatar_mini.py --resolution 384 --duration 30 --seed 0 \
     --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
     --out-dir "$VIDU_S3_ROOT/outputs/cold"
   ```

4. **Repeat with the same cache.** The warm run writes its own MP4 and `benchmark.json`. Inspect `stages.backbone.cache_hit` and `stages.backbone.convert_ms` (expected `true` and `0`).

   ```bash
   "$PY" scripts/run_avatar_mini.py --resolution 384 --duration 30 --seed 0 \
     --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
     --out-dir "$VIDU_S3_ROOT/outputs/warm"
   ```

## Offline inference on one RTX 4090

After setup, use the INT8 checkpoints from the quick start as the source for rowwise FP8 conversion. The smaller attention window reduces the number of previous latent frames available to the backbone and can change motion across longer sequences.

```bash
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration 4.5 \
  --quant-backend fp8 --kv-cache-max-frames 10 --skip-refiner \
  --quant-cache-dir "$CACHE" --out-dir "$VIDU_S3_ROOT/outputs/fp8-384"
```

End-to-end measurements from 2026-12-08 on a 24 GiB RTX 4090 with PyTorch `2.11.0+cu130`, using the upstream portrait, audio and prompts. Each run renders 4.5 seconds of body chunks with seed `0` and the default Euler schedule. The runner verified 109 frames at 24 fps and a stereo 48 kHz audio track in each MP4. Peak VRAM is PyTorch's allocated memory during the backbone stage. The p50 and p95 exclude prefill and the first body chunk.

| Backbone and resolution preset | KV cache (latent frames) | LightVAE output | Peak allocated VRAM | Chunk p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| FP8 at 384 | 10 | 288×512 | 18.45 GiB | 0.96 / 0.97 s |
| FP8 at 512 | 10 | 384×688 | 20.96 GiB | 1.72 / 1.73 s |
| BF16 at 384 with CPU offload | 19 | 288×512 | 7.28 GiB | 15.27 / 15.35 s |

Both FP8 runs used a warm quantization cache. CPU conditioning took 274–276 seconds per run. With the default 19-frame attention window and synthetic conditioning, the last three chunks at 384 took 46–82 seconds. The 512 trial was stopped after a single body chunk took 272 seconds.

## Offline BF16 backbone with CPU offload

Use the published BF16 export to run the backbone at its original weight precision. Keep the conditioners from the quick start and fetch the BF16 transformer separately. The BF16 backbone is about 35.8 GiB on disk. The published Avatar Refiner uses the INT8 export. [Vidu-S3 model repository](https://huggingface.co/GensPI/Vidu-S3)

```bash
"$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" \
  --precision bf16 --transformers-only --skip-refiner
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration 9 \
  --quant-backend bf16 --bf16-offload --skip-refiner \
  --out-dir "$VIDU_S3_ROOT/outputs/bf16-384"
```

With `--bf16-offload`, the runner retains the embeddings, norms and output layers on the GPU. It uses a separate CUDA stream to prefetch one block's linear weights ahead of compute. Each conditioning and denoising pass streams the linear weights over PCIe. Use eager execution with block offload. If the BF16 export is stored elsewhere, pass its checkpoint directory with `--backbone-dir`.

To use the Avatar Refiner with a BF16 backbone, download the default INT8 refiner and omit `--skip-refiner` when running inference. The RTX 4090 run produced a 576×1024 MP4 with the INT8 refiner, which reached 12.76 GiB peak allocated VRAM in its own stage. If you have a local BF16 refiner export, use `--refiner-quant-backend bf16 --refiner-dir PATH`.

## Official-example RTX 5090 benchmark

All runs below use the upstream bundled example (`assets/avatar_example_image.png`, `assets/avatar_example_audio.wav`, `assets/avatar_example_prompt.json`) at **9.0 seconds** (217 frames @ 24 fps, 18 body chunks), seed `0`, default Euler schedule (`0, 0.75, 0.953125, 1`), eager backbone, on one **NVIDIA GeForce RTX 5090 (32 GB)** with PyTorch `2.11.0+cu130` and upstream revision `8bbc0e7fa769`. At 24 fps, each 12-frame body chunk has a **500 ms** real-time budget.

![Official-example 4-way visual comparison on RTX 5090](assets/comparison_grid.jpg)

> Full 9-second 4-way side-by-side comparison video (with synchronized audio): [`assets/official_comparison_4way.mp4`](assets/official_comparison_4way.mp4)

### Latency & VRAM (12-frame body chunk, real-time line = 500 ms)

| Configuration | Output | Backbone p50 / p95 (Alloc VRAM) | Second Stage p50 / p95 (Alloc VRAM) | Real-Time Feasibility |
| --- | :---: | :---: | :---: | :--- |
| **INT8 Baseline** (`res=512`, INT8 Mini + INT8 Refiner) | `768×1376` | `704.2 / 1346.9 ms` (`25.39 GiB`) | Refiner `928.2 / 935.4` + VAE `261.3` + FB `47.3` = `1268.1 / 1275.0 ms` (`14.97 GiB`) | Offline only on 1× 5090 |
| **NVFP4 Full Quality** (`res=512`, NVFP4 Mini + NVFP4 Refiner) | `768×1376` | **`564.1 / 590.4 ms`** (**`19.63 GiB`**) | Refiner **`723.9 / 730.5`** + VAE `261.3` + FB `47.3` = **`1068.2 / 1074.7 ms`** (**`10.59 GiB`**) | **−5.76 GiB** Mini / **−4.38 GiB** Refiner VRAM, **2.28×** lower Mini p95 |
| **NVFP4 384 + Official Refiner** (2× 5090 pipeline budget) | `576×1024` | **`300.5 / 312.8 ms`** (**`15.44 GiB`**) | Refiner **`357.5 / 367.1`** + VAE `144.3` + FB `28.4` = `533.2 / 550.3 ms` (**`8.38 GiB`**) | **Fits 2× 5090 RT**: GPU 0 Mini+VAE `444.8 ms` p50 (`457.3` p95) < 500 ms; GPU 1 Refiner+FB `385.9 ms` p50 (`395.6` p95) < 500 ms *(per-stage single-GPU timings; inter-GPU queue handoff not yet measured on a 2-GPU host)* |
| **NVFP4 384 + `animevideov3` 2×** (1× 5090 real-time) | `576×1024` | Mini+VAE: **`334.6 / 346.8 ms`** (`15.44 GiB`) | `animevideov3` FP16 2×: **`23.49 / 23.52 ms`** (`507 MiB`, `89.5 fps`) | **Meets 500 ms on 1× RTX 5090** (~`358.1 ms` p50 / ~`370.3 ms` p95 compute) |

### Local NVFP4 Safetensors Cache (Cold Conversion vs Warm Reload)

| Model | Cache Size | Cold Load + Convert | One-Time Cache Write | Warm Cache Load (`cache_hit=true`, `convert_ms=0`) |
| --- | :---: | :---: | :---: | :---: |
| **Avatar Mini Backbone** (`nvfp4`) | `9.7 GiB` | `0.30 s` + `55.77 s` | `53.69 s` | **`2.46 s`** (OS page-cached) / `38.51 s` (cold cloud block-disk read) |
| **Avatar Refiner** (`nvfp4`) | `5.2 GiB` | `1.69 s` + `47.18 s` | `28.50 s` | **`0.69 – 0.75 s`** |

All **32/32 unit tests** (28 CPU tests + 4 native SM120 CUDA kernel/cache/graph tests) pass on RTX 5090. `benchmark.json` records the upstream revision, framework versions, schedules, both backends and per-stage timings. `stages.backbone` and `stages.full` (Refiner) contain `cache_hit`, `cache_saved`, `cache_path`, `load_ms`, `convert_ms` and `cache_save_ms`. The runner reports matched serial chunk timings separately from whole-file rendering and muxing. A graph-enabled run counts only post-capture replays in its steady backbone sample.

## Deployment recipes

### One RTX 5090 · 384 · lightweight 2× streaming target

Use the Mini + LightVAE output from step 4. Time the FP16 upscaler on the same frames. AnimeVideo-v3 runs its native 4× trunk followed by area downsampling to 2×. `x2plus` is a native 2× model. Both fetch their original release weights on first use under `$VIDU_S3_ROOT/models/upscalers`, configurable with `--weights-dir`. Bicubic needs no weights. [Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases)

```bash
"$PY" scripts/upscale_2x_benchmark.py \
  --input "$VIDU_S3_ROOT/outputs/warm/avatar_mini_no_refiner.mp4" \
  --output "$VIDU_S3_ROOT/outputs/warm/anime_2x.mp4" \
  --model animevideov3 --fp16 --batch-size 12 \
  --report "$VIDU_S3_ROOT/outputs/warm/anime_2x.json"
```

For streaming integration, run the upscaler after LightVAE on each decoded chunk. Compare the combined backbone, decode, upscale and transfer times with 500 ms. The file benchmark reports model time per chunk and whole-file throughput separately.

### Two RTX 5090s · Mini + official NVFP4 Refiner · streaming target

Fetch the Refiner with `"$PY" scripts/download_avatar_mini.py`. In a streaming host, initialize one serial inference worker per GPU. Each loader accepts an explicit device and the same local cache directory.

```python
from scripts.run_avatar_mini import make_vae
from vidu_s3_nvfp4.models import BACKBONE, DEFAULT_WORKSPACE, REFINER
from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone, load_or_convert_refiner

models = DEFAULT_WORKSPACE / "models"
options = dict(backend="nvfp4", cache_dir=DEFAULT_WORKSPACE / "quant_cache", save_cache=True)
mini, mini_info = load_or_convert_backbone(models / BACKBONE, device="cuda:0", **options)
preview_vae = make_vae(models, device="cuda:0", light=True)
refiner, refiner_info = load_or_convert_refiner(models / REFINER, device="cuda:1", **options)
feedback_vae = make_vae(models, device="cuda:1", light=True, feedback=True)
```

| Worker | Per-chunk work |
| --- | --- |
| GPU 0 | Keep Mini and the preview LightVAE resident. Prefill the source image, then generate three low-resolution latent frames per body chunk. Queue the latent window and aligned DAC conditioning for GPU 1. |
| GPU 1 | Keep the NVFP4 Refiner and feedback-capable LightVAE resident. Join the head and first body window on the first call. Start with the high-resolution source reference, decode each refined window and encode its final frame as the next reference. |

Preserve per-session window order and `latent_start`. In the runner's DAC layout, body window `i` uses 25 entries starting at `8 + 25*i`. Use a bounded queue so GPU 0 can generate the next chunk while GPU 1 refines the previous one. Measure the interval between completed output chunks including inter-device transfers. This is an integration recipe for a streaming host. The command-line runner benchmarks staged single-GPU execution.

### One RTX 5090 · 512 · high-quality offline rendering

Fetch the Refiner, then run both models in NVFP4. The runner releases Mini before loading the Refiner and feedback VAE. `--no-also-no-refiner` selects only the refined MP4.

```bash
"$PY" scripts/download_avatar_mini.py
"$PY" scripts/run_avatar_mini.py --resolution 512 --duration 30 --seed 0 \
  --quant-backend nvfp4 --refiner-quant-backend nvfp4 --quant-cache-dir "$CACHE" \
  --no-also-no-refiner --out-dir "$VIDU_S3_ROOT/outputs/refined"
```

## Cache and inference details

- **Identity.** Separate files cover each model kind, task, backend, source fingerprint, Euler schedule and constructor options such as `i0_renoise_t`, `sink_frame_num`, `kv_cache_max_frames` and `sink_clean`. Each pair uses the stem `<kind>_<task>_<backend>_<key>` with a 16-hex-digit SHA-256 prefix. The source fingerprint covers config, optional export manifest and the index bytes (or monolithic safetensors header and size). Keep the official files and their index together. After manually changing source payloads under identical descriptors, force a rebuild with `--no-load-quant-cache`.
- **Restore.** A hit runs the upstream constructor on a meta skeleton with its weight read, fold and device move deferred. Safetensors loads directly onto the target device. Packed FP4 and E4M3 use lossless byte views on disk. The sidecar restores tied tensors and the non-persistent AdaLN modulation and final scale buffers that a normal state dict omits. Cold writes use atomic replacement. The loader checks the manifest and rechecks the payload digest if its local file identity changes.
- **Controls.** `--quant-cache-dir` enables reads and writes for NVFP4 and FP8. `--no-save-quant-cache` makes a miss transient. INT8 uses the upstream loader. `--check-only` verifies local inputs, indexes and shard headers on CPU in the upstream environment. `--reference-timeline` takes a JSON list with ascending `start` times in body seconds and up to three image paths per entry, relative to the timeline file.
- **CUDA graphs.** `--cuda-graph` opts into capture of the backbone's full-KV-cache Euler loop. Static KV inputs and the graph pool occupy VRAM. Reference layout changes can trigger recapture on a 32 GB card. Keep the default eager path for the baseline and record captures, replays and reserved memory when comparing.
- **Precision.** Upstream INT8 uses grouped integer weights and activation scales. Upstream W4A8 unpacks signed 4-bit integer weights for INT8 dot products. NVFP4 uses E2M1 values and an E4M3 scale per 16 elements in a hardware-specific layout. Conversion from the Mini/Refiner INT8 export changes rounding, memory traffic and which Blackwell instructions execute. Measure output quality and latency for the selected backend. [Upstream quantized layers](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/engine/transformer/modules/quantized.py)

For CPU verification, install the `test` extra in a separate Python ≥3.11 environment and set `VIDU_ROOT` to the upstream source checkout. Run `python -m unittest discover -s tests -v`. Native CUDA tests also need SM120 and the upstream attention wheels.

## License and model terms

This repository distributes integration code only under the **MIT License**. Model weights, converted caches and example media are obtained or generated locally. The example files belong to the upstream checkout. [MIT License](LICENSE)

Download Vidu weights directly from GensPI. The **Vidu S3 Community Model License Agreement** requires separate written authorization for use in the EU, UK, US or Republic of Korea. If annual gross revenue from covered products or services across the licensee and its affiliates exceeds **USD 1 million**, the licensee must notify the licensor and obtain separate written authorization before continuing commercial use. The agreement defines the revenue calculation and other conditions. [GensPI/Vidu-S3 weights](https://huggingface.co/GensPI/Vidu-S3) · [Vidu model license](https://huggingface.co/GensPI/Vidu-S3/blob/main/LICENSE)

Download the T5Gemma encoder from Google's model repository under the **Gemma Terms of Use**. The Wan VAE, wav2vec conditioner and optional Real-ESRGAN weights retain their respective upstream terms. [Google T5Gemma weights](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
