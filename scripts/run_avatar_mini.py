#!/usr/bin/env python3
"""Run and benchmark the staged Vidu S3 Avatar Mini pipeline on logical cuda:0."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
import gc
import importlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vidu_s3_nvfp4.models import (
    BACKBONE, BACKBONE_BF16, DAC, INDEX, LIGHT, REFINER, REFINER_BF16, SINGLE, TEXT, DEFAULT_WORKSPACE, WAN,
    WAV2VEC, WAV2VEC_FILES, atomic_json, check_shards, local_encoder_map,
    locked_root, tensor_header, weight_map,
)

FPS, RATE = 24, 48_000
MIB = 1024**2
DEVICE = "cuda:0"
DEFAULT_AVATAR_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)


def parse_timesteps(value):
    try:
        steps = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated Euler times") from exc
    if (len(steps) < 2 or steps[0] != 0 or steps[-1] != 1
            or not all(s < t for s, t in zip(steps, steps[1:]))):
        raise argparse.ArgumentTypeError("Euler times must strictly increase from 0 to 1")
    return steps


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vidu-root", type=Path, default=DEFAULT_WORKSPACE / "Vidu-S3")
    p.add_argument("--model-root", type=Path, default=DEFAULT_WORKSPACE / "models")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_WORKSPACE / "outputs")
    p.add_argument("--image", type=Path, help="Default: assets/avatar_example_image.png")
    p.add_argument("--audio", type=Path, help="Default: assets/avatar_example_audio.wav")
    p.add_argument("--reference-timeline", type=Path, default=None, help="Avatar reference image changes as a JSON file")
    captions = p.add_mutually_exclusive_group()
    captions.add_argument("--prompt", help="A single literal caption")
    captions.add_argument("--prompt-file", type=Path, help="Caption text or Avatar timeline JSON")
    p.add_argument("--duration", type=float, default=4., help="Body seconds, in half-second increments")
    p.add_argument("--resolution", type=int, choices=(384, 512, 768), default=512)
    p.add_argument("--seed", type=int, default=0)
    backends = ("int8", "fp8", "nvfp4", "bf16")
    p.add_argument("--quant-backend", choices=backends, default="int8",
                   help="Backbone linear format (default: int8). FP8 and NVFP4 use the INT8 export.")
    p.add_argument("--refiner-quant-backend", choices=backends, default="int8",
                   help="Refiner linear format (default: int8). FP8 and NVFP4 use the INT8 export.")
    p.add_argument("--backbone-dir", type=Path, help="Override the local backbone checkpoint directory")
    p.add_argument("--refiner-dir", type=Path, help="Override the local refiner checkpoint directory")
    p.add_argument("--bf16-offload", action="store_true",
                   help="Keep BF16 transformer blocks on CPU and prefetch each block for CUDA inference")
    p.add_argument("--quant-cache-dir", type=Path, metavar="PATH",
                   help="Load and save local NVFP4/FP8 safetensors in this directory")
    p.add_argument("--save-quant-cache", action=argparse.BooleanOptionalAction, default=None,
                   help="Write converted weights on a miss (enabled with --quant-cache-dir)")
    p.add_argument("--load-quant-cache", action=argparse.BooleanOptionalAction, default=None,
                   help="Use a matching quantized cache (enabled with --quant-cache-dir)")
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False,
                   help="Capture the full-cache avatar denoising loop (default: disabled)")
    p.add_argument("--kv-cache-max-frames", type=int, metavar="FRAMES",
                   help="Total latent frames retained by the backbone attention cache (upstream default: 19)")
    p.add_argument("--timesteps", type=parse_timesteps, metavar="T0,T1,...",
                   help="Backbone Euler schedule (upstream default: 0,0.75,0.953125,1)")
    p.add_argument("--also-no-refiner", action=argparse.BooleanOptionalAction, default=True,
                   help="Also write the backbone-only LightVAE output (default: enabled)")
    p.add_argument("--skip-refiner", action="store_true", help="Only write the backbone-only output")
    p.add_argument("--check-only", action="store_true", help="Check imports, inputs and local weights on CPU")
    args = p.parse_args(argv)
    if args.quant_cache_dir is not None:
        args.quant_cache_dir = args.quant_cache_dir.expanduser().resolve()
    if args.load_quant_cache is None:
        args.load_quant_cache = args.quant_cache_dir is not None
    if args.save_quant_cache is None:
        args.save_quant_cache = args.quant_cache_dir is not None
    if (args.load_quant_cache or args.save_quant_cache) and args.quant_cache_dir is None:
        p.error("--load-quant-cache and --save-quant-cache require --quant-cache-dir")
    if args.bf16_offload:
        if args.quant_backend != "bf16" and (args.skip_refiner or args.refiner_quant_backend != "bf16"):
            p.error("--bf16-offload requires an enabled stage with the bf16 backend")
        if args.cuda_graph and args.quant_backend == "bf16":
            p.error("--cuda-graph cannot capture the offloaded BF16 backbone")
    if args.kv_cache_max_frames is not None and (args.kv_cache_max_frames < 7 or (args.kv_cache_max_frames - 4) % 3):
        p.error("--kv-cache-max-frames must retain the four sink frames plus at least one three-frame chunk (7, 10, 13, ...)")
    if not math.isfinite(args.duration) or args.duration < 1 or not (2 * args.duration).is_integer():
        p.error("--duration must be finite, at least 1 second, in exact 0.5 s increments")
    if not -(2**63) <= args.seed < 2**64:
        p.error("--seed is outside the torch.Generator seed range")
    args.vidu_root = args.vidu_root.expanduser().resolve()
    assets = args.vidu_root / "assets"
    args.image = (args.image or assets / "avatar_example_image.png").expanduser().resolve()
    args.audio = (args.audio or assets / "avatar_example_audio.wav").expanduser().resolve()
    if args.prompt is None:
        args.prompt_file = (args.prompt_file or assets / "avatar_example_prompt.json").expanduser().resolve()
    elif not args.prompt.strip():
        p.error("--prompt must contain text")
    args.model_root = args.model_root.expanduser().resolve()
    backbone = BACKBONE_BF16 if args.quant_backend == "bf16" else BACKBONE
    refiner = REFINER_BF16 if args.refiner_quant_backend == "bf16" else REFINER
    args.backbone_dir = (args.backbone_dir or args.model_root / backbone).expanduser().resolve()
    args.refiner_dir = (args.refiner_dir or args.model_root / refiner).expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()
    return args


def check_text_weights(directory):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from engine.text_encoder.t5gemma import _EncoderOnlyModel

    serialized = local_encoder_map(directory)
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    config.is_encoder_decoder = False
    # Compare real parameter names without allocating 9B weights or running inference.
    with torch.device("meta"):
        expected = set(_EncoderOnlyModel(config).state_dict())
    present = {key.removeprefix("model.") for key in serialized}
    if expected != present:
        raise ValueError(f"T5Gemma encoder mismatch: missing {sorted(expected - present)[:5]}, "
                         f"unexpected {sorted(present - expected)[:5]}")
    AutoTokenizer.from_pretrained(directory, local_files_only=True)
    return config.encoder.hidden_size


def check_models(root, skip_refiner, *, backbone_dir=None, refiner_dir=None,
                 backbone_backend="int8", refiner_backend="int8", check_transformer_shards=True):
    from engine.apps.checkpoint_manifest import read_export_manifest

    paths = [root / WAN, root / LIGHT, root / DAC / "config.json", root / DAC / SINGLE,
             *(root / WAV2VEC / name for name in WAV2VEC_FILES), root / TEXT / "config.json"]
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty model file {path}")
    with (root / WAN).open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs"):
            raise ValueError(f"Expected VAE weights at {root / WAN}, found a Git LFS pointer")
    for path in (root / LIGHT, root / DAC / SINGLE, root / WAV2VEC / SINGLE):
        tensor_header(path)
    for path in (root / DAC / "config.json", root / WAV2VEC / "config.json",
                 root / WAV2VEC / "preprocessor_config.json"):
        json.loads(path.read_text())
    text_dim = check_text_weights(root / TEXT)
    backbone = BACKBONE_BF16 if backbone_backend == "bf16" else BACKBONE
    exports = [(backbone_dir or root / backbone, "mini", backbone_backend)]
    if not skip_refiner:
        refiner = REFINER_BF16 if refiner_backend == "bf16" else REFINER
        exports.append((refiner_dir or root / refiner, "refiner", refiner_backend))
    for directory, kind, backend in exports:
        manifest = read_export_manifest(directory, "avatar", kind)
        # The published Mini export labels this "gemm_backend", the Refiner "precision".
        precision = "bf16" if backend == "bf16" else "int8"
        if manifest.get("gemm_backend", manifest.get("precision")) != precision:
            raise ValueError(f"Expected a {precision.upper()} export in {directory}")
        config = json.loads((directory / "config.json").read_text())
        if config["video_channels"] != 48 or config["dac_channels"] != 64:
            raise ValueError(f"Unexpected Avatar channel configuration in {directory}")
        if kind == "mini" and (config["speech_channels"] != 768 or config["text_dim"] != text_dim):
            raise ValueError(f"Mini checkpoint conditioning dimensions disagree with the CPU encoders in {root}")
        # Cold loads validate every tensor in the upstream loader. A normal
        # warm run only needs the export descriptors, even during preflight.
        if not check_transformer_shards:
            continue
        index = directory / INDEX
        if index.is_file():
            check_shards(directory, weight_map(json.loads(index.read_text())))
        else:
            tensor_header(directory / SINGLE)


def inputs(args):
    import soundfile as sf
    from engine.apps.media import frames_for_duration, resolve_resolution
    from engine.timeline import load_avatar_reference_timeline, parse_prompt_timeline
    from imageio_ffmpeg import get_ffmpeg_exe

    get_ffmpeg_exe()
    low_hw = resolve_resolution(str(args.resolution), args.image)
    info = sf.info(args.audio)
    samples = round(args.duration * RATE)
    if round(info.frames * RATE / info.samplerate) < samples:
        raise ValueError(f"{args.audio} only covers {info.frames / info.samplerate:.4f} seconds")
    if args.prompt_file is None:
        raw = [{"start": 0, "end": args.duration, "prompt": args.prompt}]
    else:
        raw = args.prompt_file.read_text(encoding="utf-8")
    timeline = parse_prompt_timeline(raw, duration=args.duration)
    reference_timeline = ()
    if args.reference_timeline is not None:
        reference_timeline = load_avatar_reference_timeline(args.reference_timeline, args.duration)
    schedule = []
    segment = 0
    for chunk in range(1 + round(args.duration * 2)):
        at = max(0, chunk - 1) * 0.5
        while segment + 1 < len(timeline) and timeline[segment + 1].start <= at:
            segment += 1
        caption = timeline[segment]
        if not caption.start <= at < caption.end or not caption.prompt.strip():
            raise ValueError(f"Missing caption at body time {at}s")
        schedule.append(segment)
    return {"low_hw": low_hw, "high_hw": tuple(v * 2 for v in low_hw),
            "expected_frames": frames_for_duration(args.duration), "samples": samples,
            "schedule": schedule, "timeline": timeline, "avatar_reference_timeline": reference_timeline}


def preflight(args):
    if not (args.vidu_root / "engine/apps/validate_transformers.py").is_file():
        raise FileNotFoundError(f"Missing Vidu-S3 source under {args.vidu_root}")
    sys.path.insert(0, str(args.vidu_root))
    sys.dont_write_bytecode = True
    errors = []
    for path in (args.image, args.audio, args.prompt_file, args.reference_timeline):
        if path is not None and not path.is_file():
            errors.append(f"Missing input file {path}")
    for package in ("av", "soundfile", "imageio_ffmpeg", "engine.text_encoder", "engine.audio_vae",
                    "engine.wav2vec", "engine.video_vae.wvae.wvae_processor", "engine.transformer"):
        try:
            importlib.import_module(package)
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"import {package}: {exc}")
    try:
        data = inputs(args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        errors.append(f"media: {exc}")
    try:
        check_models(args.model_root, args.skip_refiner, backbone_dir=args.backbone_dir, refiner_dir=args.refiner_dir,
                     backbone_backend=args.quant_backend, refiner_backend=args.refiner_quant_backend,
                     check_transformer_shards=args.check_only)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        errors.append(f"checkpoints: {exc}")
    if errors:
        raise ValueError("Preflight failed:\n  " + "\n  ".join(errors))
    return data


def elapsed_ms(start):
    return (time.perf_counter() - start) * 1000


def peak():
    import torch
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(0) / MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / MIB}


def collect_peak(stage):
    current = peak()
    for key, val in current.items():
        stage[key] = max(stage.get(key, 0), val)
    return current


@contextmanager
def stage(report, name, gpu=False):
    import torch
    record = report["stages"][name] = {"device": DEVICE if gpu else "cpu"}
    print(f"Starting {name}", flush=True)
    if gpu:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
    start = time.perf_counter()
    try:
        yield record
    except Exception:
        report["failed_stage"] = name
        raise
    finally:
        if gpu:
            torch.cuda.synchronize(0)
            collect_peak(record)
            gc.collect()
            torch.cuda.empty_cache()
        record["wall_ms"] = elapsed_ms(start)


@contextmanager
def chunk(stage_record, index, **fields):
    import torch
    torch.cuda.synchronize(0)
    collect_peak(stage_record)  # Includes model load and work between chunk measurements.
    torch.cuda.reset_peak_memory_stats(0)
    row = {"index": index, **fields}
    stage_record.setdefault("chunks", []).append(row)
    start = time.perf_counter()
    try:
        yield row
    finally:
        torch.cuda.synchronize(0)
        row["total_ms"] = elapsed_ms(start)
        row.update(collect_peak(stage_record))
        print(json.dumps(row), flush=True)


@contextmanager
def timed(record, key, gpu=False):
    import torch
    if gpu:
        torch.cuda.synchronize(0)
    start = time.perf_counter()
    yield
    if gpu:
        torch.cuda.synchronize(0)
    record[key] = elapsed_ms(start)


@contextmanager
def releasing(model):
    try:
        yield model
    finally:
        model.release()


def check_shape(name, tensor, expected):
    if tuple(tensor.shape) != tuple(expected):
        raise ValueError(f"{name}: got {tuple(tensor.shape)}, expected {tuple(expected)}")


def prepare_cpu(args, data, record):
    import torch
    from engine.apps.media import _build_avatar_audio, load_audio, load_avatar_reference, load_image
    from engine.audio_vae import DacAudioVAE
    from engine.text_encoder import T5GemmaTextEncoder
    from engine.wav2vec import Wav2Vec2Encoder

    root = args.model_root
    data["pixels"] = load_image(args.image, *data["low_hw"])
    if not args.skip_refiner:
        data["hr_pixels"] = load_image(args.image, *data["high_hw"])
    reference_paths = dict.fromkeys(path for change in data["avatar_reference_timeline"] for path in change.images)
    data["reference_pixels"] = {path: load_avatar_reference(path, str(args.resolution)) for path in reference_paths}
    # load_audio resamples and duplicates mono. Upstream _fit_audio takes the
    # first two channels for multichannel sources. Apply it to mux audio too.
    audio = load_audio(args.audio, RATE)[:, :2, :data["samples"]].contiguous()
    check_shape("driving audio", audio, (1, 2, data["samples"]))
    data["audio"] = audio
    with timed(record, "text_load_encode_release_ms"):
        with releasing(T5GemmaTextEncoder(str(root / TEXT), device="cpu", dtype="bf16",
                                          pipeline_parallel=False, tensor_parallel=False)) as text:
            captions = {}
            for i in dict.fromkeys(data["schedule"]):
                hidden, mask = text.encode(data["timeline"][i].prompt, return_attention_mask=True)
                tokens = int(mask[0].sum())
                captions[i] = (hidden[:, :tokens].contiguous(), mask[:, :tokens].contiguous())
            data["captions"] = captions
        del text
        gc.collect()
    with timed(record, "audio_load_encode_release_ms"):
        with releasing(DacAudioVAE(str(root / DAC), device="cpu", dtype="fp32")) as dac, releasing(
            Wav2Vec2Encoder(str(root / WAV2VEC), device="cpu", dtype="bf16")
        ) as speech:
            features = _build_avatar_audio(audio, args.duration, dac, speech, torch.device("cpu"))
        del dac, speech
        gc.collect()
    check_shape("audio features", features, (1, 832, 8 + 25 * round(2 * args.duration)))
    if features.dtype != torch.float32 or not torch.isfinite(features).all():
        raise ValueError("Invalid DAC/wav2vec conditioning")
    data["audio_ref"], data["speech_cond"] = features.split((64, 768), dim=1)


def make_vae(root, *, light=False, feedback=False, device=DEVICE):
    import torch
    from engine.video_vae.wvae.wvae_processor import WVAEProcessor

    options = dict(encoder_only=not light, parallel=False, dtype="bf16")
    if light:
        options.update(use_light_decoder=True, studentPath=str(root / LIGHT),
                       pruning_rate=0.75, use_ema=True, decoder_only=not feedback)
    processor = WVAEProcessor(str(root / WAN), **options)
    # initialize() unconditionally joins NCCL and evaluates dist.get_rank() even
    # with parallel=False. Only its final model-building step is needed here.
    target = torch.device(device)
    processor.device = str(target)
    processor.model = processor._build_model(processor.dtype, target, parallel=False)
    return processor


def encode_reference(vae, image, name):
    latent = vae.encode_single_image(image.to(vae.device)).transpose(1, 2).cpu()
    h, w = image.shape[-2:]
    check_shape(name, latent, (1, 48, 1, h // 16, w // 16))
    if not latent.isfinite().all():
        raise ValueError(f"{name} contains non-finite values")
    return latent


def encode_references(args, data):
    with releasing(make_vae(args.model_root)) as vae:
        for pixels, name in (("pixels", "source_latent"), ("hr_pixels", "hr_reference")):
            if pixels in data:
                data[name] = encode_reference(vae, data.pop(pixels), name)
        data["reference_latents"] = {
            path: encode_reference(vae, image, path) for path, image in data.pop("reference_pixels").items()
        }


def cache_options(args):
    return dict(cache_dir=args.quant_cache_dir, load_cache=args.load_quant_cache, save_cache=args.save_quant_cache)


def generate_backbone(args, data, record, *, report=None):
    import torch
    from engine.transformer import ViduS3AvatarBackboneRequest
    from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone

    if report is None:
        report = record
    low = []
    h, w = data["low_hw"]
    history = {} if args.kv_cache_max_frames is None else {"kv_cache_max_frames": args.kv_cache_max_frames}
    model, info = load_or_convert_backbone(args.backbone_dir, backend=args.quant_backend, device=DEVICE,
                                          timesteps=args.timesteps, offload=args.bf16_offload and args.quant_backend == "bf16",
                                          **history, **cache_options(args))
    with releasing(model):
        record.update(info)
        report["timesteps"] = list(model.timesteps)
        report["backbone_convert_ms"] = info["convert_ms"]
        peak_during_load = collect_peak(record)
        report["backbone_conversion_peak_vram"] = peak_during_load if info["convert_ms"] else None
        report["backbone_steady_peak_vram"] = None
        torch.cuda.reset_peak_memory_stats(0)
        runner = None
        if getattr(args, "cuda_graph", False):
            from vidu_s3_nvfp4.cuda_graph import enable_avatar_cuda_graph
            runner = enable_avatar_cuda_graph(model)
        report["cuda_graph_stats"] = runner.stats if runner else {"captures": 0, "replays": 0}
        capacity = model.sink_chunks + model.window_chunks if hasattr(model, "window_chunks") else None
        previous = None
        reference_changes = iter(data["avatar_reference_timeline"])
        next_reference = next(reference_changes, None)
        request = ViduS3AvatarBackboneRequest(
            audio_ref=data["audio_ref"], speech_cond=data["speech_cond"], resolution=(h, w),
            duration=args.duration, seed=args.seed, cache_references=True,
        )
        for index, segment in enumerate(data["schedule"]):
            mode = "decode" if index else "prefill"
            hidden, mask = data["captions"][segment] if previous != segment else (None, None)
            request = replace(request, prompt=hidden, prompt_mask=mask, mode=mode,
                              cond_video_latent=None if index else data["source_latent"])
            prompt_time = max(0, index - 1) * 0.5
            reference_change = None
            while next_reference is not None and next_reference.start <= prompt_time:
                reference_change = next_reference
                next_reference = next(reference_changes, None)
            if reference_change is not None:
                references = tuple(data["reference_latents"][path] for path in reference_change.images)
                request = replace(request, references=references)
                change = {"chunk": index, "body_seconds": prompt_time, "start": reference_change.start,
                          "images": [str(path) for path in reference_change.images]}
                report.setdefault("reference_changes", []).append(change)
                print(json.dumps({"reference_change": change}), flush=True)
            with chunk(record, index, mode=mode, segment=segment) as row:
                counts = report["cuda_graph_stats"].copy()
                with timed(row, "backbone_ms", gpu=True):
                    latent = model.infer(request).video_latent
                if runner:
                    if runner.stats["captures"] > counts["captures"]:
                        row["cuda_graph_event"] = "capture"
                    elif runner.stats["replays"] > counts["replays"]:
                        row["cuda_graph_event"] = "replay"
                    else:
                        row["cuda_graph_event"] = "eager"
                check_shape("backbone", latent, (1, 48, 3 if index else 1, h // 16, w // 16))
                with timed(row, "offload_ms", gpu=True):
                    low.append(latent.cpu())
            if capacity is not None and index >= capacity and row.get("cuda_graph_event") != "capture":
                previous_peak = report["backbone_steady_peak_vram"] or {}
                report["backbone_steady_peak_vram"] = {
                    key: max(row[key], previous_peak.get(key, 0)) for key in ("peak_allocated_mib", "peak_reserved_mib")
                }
            if not low[-1].isfinite().all():
                raise ValueError(f"Non-finite backbone latent at chunk {index}")
            del latent
            previous = segment
    return low


def decode_chunk(vae, latent, hw, first, row, feedback=False):
    with timed(row, "vae_decode_ms", gpu=True):
        # Wan's streaming API takes [Cz,Tz,h,w] and keeps its causal cache.
        frames = vae.streaming_decode_chunk(latent[0])
    count = 1 + 4 * (latent.shape[2] - 1) if first else 4 * latent.shape[2]
    check_shape("decoded video", frames, (count, 3, *hw))
    reference = None
    if feedback:
        with timed(row, "feedback_encode_ms", gpu=True):
            reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
        check_shape("feedback", reference, (1, 48, 1, hw[0] // 16, hw[1] // 16))
    row["frames"] = count
    with timed(row, "offload_ms", gpu=True):
        host = frames.cpu()
    return host, reference


def spool(stream, frames):
    from engine.apps.media import frames_from_video
    if not frames.isfinite().all():
        raise ValueError("Non-finite pixels from LightVAE")
    # Convert one bounded CPU chunk at a time, after stopping the GPU timers.
    frames_from_video(frames.permute(1, 0, 2, 3)).tofile(stream)


def decode_low(args, data, low, raw, record):
    with timed(record, "load_ms", gpu=True):
        vae = make_vae(args.model_root, light=True)
    with releasing(vae), raw.open("wb") as stream:
        try:
            for i, latent in enumerate(low):
                with chunk(record, i, latent_frames=latent.shape[2]) as row:
                    frames, _ = decode_chunk(vae, latent, data["low_hw"], i == 0, row)
                spool(stream, frames)
                del frames
        finally:
            vae.streaming_decode_finish()


def decode_refined(args, data, low, raw, record):
    import torch
    from engine.transformer import ViduS3AvatarRefinerRequest
    from vidu_s3_nvfp4.quant_backends import load_or_convert_refiner

    with timed(record, "vae_load_ms", gpu=True):
        vae = make_vae(args.model_root, light=True, feedback=True)
    with releasing(vae), raw.open("wb") as stream:
        model, info = load_or_convert_refiner(args.refiner_dir, backend=args.refiner_quant_backend, device=DEVICE,
                                              offload=args.bf16_offload and args.refiner_quant_backend == "bf16",
                                              **cache_options(args))
        record.update(info, refiner_load_ms=info["load_ms"], refiner_convert_ms=info["convert_ms"])
        collect_peak(record)
        torch.cuda.reset_peak_memory_stats(0)
        with releasing(model):
            reference, start = data["hr_reference"], 0
            windows = [torch.cat(low[:2], dim=2), *low[2:]]
            try:
                for i, window in enumerate(windows):
                    pos = 8 + i * 25
                    request = ViduS3AvatarRefinerRequest(
                        video_latent=window, audio_ref=data["audio_ref"][..., pos:pos + 25],
                        reference_latent=reference, latent_start=start, seed=args.seed,
                    )
                    with chunk(record, i, latent_start=start, latent_frames=window.shape[2],
                               audio_start=pos, feedback_encode_ms=None) as row:
                        with timed(row, "refiner_ms", gpu=True):
                            refined = model.infer(request).video_latent
                        h, w = data["high_hw"]
                        check_shape("refiner", refined, (1, 48, window.shape[2], h // 16, w // 16))
                        frames, reference = decode_chunk(vae, refined, (h, w), i == 0, row,
                                                         feedback=i + 1 < len(windows))
                        del refined
                    spool(stream, frames)
                    del frames, request
                    start += window.shape[2]
            finally:
                vae.streaming_decode_finish()


def write_audio(path, audio, expected_frames):
    import soundfile as sf
    import torch
    lead = RATE // FPS
    # validate_transformers.save_result uses frames[1:] for quality metrics only.
    # Both MP4s retain the causal head, accompanied by exactly one silent frame.
    padded = torch.nn.functional.pad(audio, (lead, 0))
    check_shape("mux audio", padded, (1, 2, expected_frames * lead))
    sf.write(path, padded[0].T.numpy(), RATE, subtype="PCM_16")


def probe_video(path, hw, expected):
    import av
    with av.open(str(path)) as container:
        video, = container.streams.video
        audio, = container.streams.audio
        duration = Fraction(expected, FPS)
        if (video.height, video.width) != hw or video.average_rate != FPS:
            raise ValueError(f"Wrong MP4 frame size or rate at {path}")
        if audio.codec_context.sample_rate != RATE or audio.codec_context.channels != 2:
            raise ValueError(f"Wrong MP4 audio format at {path}")
        for track in (video, audio):
            if track.start_time != 0 or track.duration is None or track.duration * track.time_base != duration:
                raise ValueError(f"{track.type} track timeline does not span [0, {duration}]")
        count = 0
        for frame in container.decode(video):
            if frame.pts is None or frame.pts * frame.time_base != Fraction(count, FPS):
                raise ValueError(f"Unexpected video timestamp at frame {count}")
            count += 1
        if count != expected:
            raise ValueError(f"Decoded {count} MP4 frames, expected {expected}")
    return {"path": str(path), "width": hw[1], "height": hw[0], "frames": count, "fps": FPS,
            "sample_rate": RATE, "channels": 2, "audio_samples_per_channel": expected * RATE // FPS,
            "audio_lead_samples": RATE // FPS, "duration_seconds": float(duration)}


def mux(raw, wav, target, hw, expected):
    from engine.runtime.encoder import watermark_filter
    from imageio_ffmpeg import get_ffmpeg_exe
    h, w = hw
    if raw.stat().st_size != expected * h * w * 3:
        raise ValueError(f"Decoded RGB length disagrees with {expected} frames at {w}x{h}")
    temp = raw.parent / target.name
    subprocess.run([
        get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-video_size", f"{w}x{h}", "-framerate", str(FPS), "-i", str(raw), "-i", str(wav),
        "-map", "0:v:0", "-map", "1:a:0", "-vf", watermark_filter(w), "-c:v", "libx264",
        "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", f"{expected / FPS:.12f}",
        "-movie_timescale", str(RATE), "-movflags", "+faststart", str(temp),
    ], check=True)
    info = probe_video(temp, hw, expected)
    temp.replace(target)
    info["path"] = str(target)
    return info


def stats(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    position = 0.95 * (len(values) - 1)
    floor = math.floor(position)
    p95 = values[floor] + (position - floor) * (values[math.ceil(position)] - values[floor])
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values), "p95": p95}


def summarize(report):
    stages = report["stages"]
    back = stages["backbone"]["chunks"]
    graph = report.get("cuda_graph", False)
    steady = [r for r in back if r.get("cuda_graph_event") == "replay"] if graph else back[2:]
    summary = {"body_chunk_ms": 500, "prefill_ms": back[0]["backbone_ms"],
               "backbone_steady_ms": stats(r["backbone_ms"] for r in steady),
               "backbone_steady_selection": ("Full-cache graph replays after capture." if graph else
                                             "Body chunks after the first clean-sink decode."),
               "serial_timing": "Matched backbone + output chunk wall times, including tensor transfers.",
               "offline_timing": "Sum of the common stages and this output path, including CPU preprocessing, "
                                 "model loads, pixel spooling, MP4 encoding and timestamp verification. "
                                 "The preflight and optional sibling output are excluded."}
    for name in report["outputs"]:
        rows = stages[name]["chunks"]
        if name == "full":
            # First-window and regular-window CUDA graphs each capture once. Last
            # window omits the feedback encode that a continuing stream would need.
            paired = [(back[i + 1], rows[i]) for i in range(2, len(rows) - 1)]
            components = ("refiner_ms", "vae_decode_ms", "feedback_encode_ms", "total_ms")
            selection = "Body windows after both graph captures, before the terminal window without feedback."
        else:
            paired = list(zip(back[2:], rows[2:], strict=True))
            components = ("vae_decode_ms", "total_ms")
            selection = "Body chunks after the head and the first body decode."
        if graph:
            paired = [(b, r) for b, r in paired if b["cuda_graph_event"] == "replay"]
            selection += " Includes only backbone replays after capture."
        serial = stats(b["total_ms"] + r["total_ms"] for b, r in paired)
        wall = sum(stages[s]["wall_ms"] for s in ("cpu", "reference_vae", "backbone", name, f"mux_{name}"))
        budget = 1000 * report["duration_body_seconds"]
        verdict = "insufficient_steady_chunks" if not paired else (
            "meets_500ms_at_p95" if serial["p95"] <= 500 else "exceeds_500ms_at_p95")
        summary[name] = {
            "steady_selection": selection,
            "steady_ms": {key: stats(r[key] for _, r in paired) for key in components},
            "serial_steady_ms": serial, "serial_compute_verdict": verdict,
            "offline_wall_ms": wall, "offline_realtime_factor": wall / budget,
            "offline_within_body_duration": wall <= budget,
        }
    return summary


def run(args, data, report, work):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Avatar inference requires a CUDA device")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    report["environment"] = {
        "python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda, "device": DEVICE, "gpu": props.name,
        "sm": list(torch.cuda.get_device_capability(0)), "total_vram_mib": props.total_memory / MIB,
        "cpu_threads": torch.get_num_threads(),
        "libraries": {lib: version(lib) for lib in ("triton", "sageattention", "flash-attn", "transformers", "av")},
    }
    revision = subprocess.run(["git", "-C", str(args.vidu_root), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
    report["vidu_revision"] = revision.stdout.strip() if revision.returncode == 0 else None
    wav, raw = work / "driving.wav", work / "frames.rgb"
    with torch.inference_mode():
        with stage(report, "cpu") as record:
            prepare_cpu(args, data, record)
            write_audio(wav, data["audio"], data["expected_frames"])
        with stage(report, "reference_vae", gpu=True):
            encode_references(args, data)
        with stage(report, "backbone", gpu=True) as record:
            low = generate_backbone(args, data, record, report=report)
        variants = []
        if args.also_no_refiner or args.skip_refiner:
            variants.append(("no_refiner", decode_low, data["low_hw"]))
        if not args.skip_refiner:
            variants.append(("full", decode_refined, data["high_hw"]))
        for name, decode, hw in variants:
            with stage(report, name, gpu=True) as record:
                decode(args, data, low, raw, record)
            with stage(report, f"mux_{name}"):
                target = args.out_dir / f"avatar_mini_{name}.mp4"
                report["outputs"][name] = mux(raw, wav, target, hw, data["expected_frames"])
            report["summary"] = summarize(report)


def main():
    args = arguments()
    cache = DEFAULT_WORKSPACE / "cache"
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    for key, name in (("HF_HOME", "huggingface"), ("TRITON_CACHE_DIR", "triton"),
                      ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("CUDA_CACHE_PATH", "cuda")):
        os.environ.setdefault(key, str(cache / name))
    os.environ["HF_HUB_OFFLINE"] = "1"
    data = preflight(args)
    settings = {"vidu_root": str(args.vidu_root), "model_root": str(args.model_root),
                "backbone_dir": str(args.backbone_dir), "refiner_dir": str(args.refiner_dir),
                "image": str(args.image), "audio": str(args.audio),
                "reference_timeline": str(args.reference_timeline) if args.reference_timeline is not None else None,
                "prompt_file": str(args.prompt_file) if args.prompt_file else None, "prompt": args.prompt,
                "duration_body_seconds": args.duration, "resolution": args.resolution, "seed": args.seed,
                "low_hw": data["low_hw"], "high_hw": data["high_hw"], "expected_frames": data["expected_frames"],
                "backbone_chunks": len(data["schedule"]), "also_no_refiner": args.also_no_refiner,
                "skip_refiner": args.skip_refiner, "quant_backend": args.quant_backend, "cuda_graph": args.cuda_graph,
                "refiner_quant_backend": args.refiner_quant_backend, "bf16_offload": args.bf16_offload,
                "kv_cache_max_frames": args.kv_cache_max_frames,
                "quant_cache_dir": str(args.quant_cache_dir) if args.quant_cache_dir else None,
                "load_quant_cache": args.load_quant_cache, "save_quant_cache": args.save_quant_cache,
                "timesteps": list(args.timesteps or DEFAULT_AVATAR_TIMESTEPS)}
    if args.check_only:
        print(json.dumps({"status": "preflight_passed", **settings}, indent=2))
        return
    with locked_root(args.out_dir), tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".avatar-") as work:
        report = {"schema_version": 1, "status": "running", "settings": settings, **settings, "stages": {}, "outputs": {},
                  "backbone_convert_ms": 0.0 if args.quant_backend in ("int8", "bf16") else None,
                  "backbone_conversion_peak_vram": None, "backbone_steady_peak_vram": None,
                  "cuda_graph_stats": {"captures": 0, "replays": 0}}
        start = time.perf_counter()
        try:
            run(args, data, report, Path(work))
            report["status"] = "passed"
        except Exception as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            import torch
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                report["failed_path_verdict"] = "GPU out of memory before the path completed"
            raise
        finally:
            report["wall_ms"] = elapsed_ms(start)
            atomic_json(args.out_dir / "benchmark.json", report)
        print(json.dumps(report["summary"], indent=2))
        print(f"Results in {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
