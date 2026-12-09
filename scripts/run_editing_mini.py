#!/usr/bin/env python3
"""Run Vidu S3 Editing Mini and its optional refiner in stages on one GPU."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import math
from pathlib import Path
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_avatar_mini as avatar
from vidu_s3_nvfp4.models import EDITING_BACKBONE, EDITING_REFINER

DEFAULT_TIMESTEPS = (0., .75, 1.)
BODY_FRAMES = 4


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    avatar.add_common_arguments(p)
    avatar.add_output_arguments(p)
    p.add_argument("--video", type=Path, help="Default: assets/editing_example_source.mp4")
    p.add_argument("--reference-image", dest="reference_images", type=Path, action="append",
                   help="Optional subject or background image, in order (up to two)")
    p.add_argument("--no-default-references", action="store_true", help="Omit the bundled example references")
    length = p.add_mutually_exclusive_group()
    length.add_argument("--duration", type=float, help="Source seconds at 24 fps (default: 4)")
    length.add_argument("--frames", type=int, help="Exact source frame count on the upstream 1+4N grid (minimum 9)")
    p.add_argument("--single-frame-conv2d", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    avatar.resolve_common_arguments(p, args, "editing_example_prompt.txt")
    if args.frames is None:
        args.duration = 4. if args.duration is None else args.duration
        if not math.isfinite(args.duration) or args.duration <= 0:
            p.error("--duration must be finite and positive")
    elif args.frames < 9 or (args.frames - 1) % 4:
        p.error("--frames must be at least 9 and on a 1+4N grid")
    assets = args.vidu_root / "assets"
    example = assets / "editing_example_source.mp4"
    args.video = (args.video or example).expanduser().resolve()
    refs = args.reference_images or []
    if not refs and not args.no_default_references and args.video == example.resolve():
        refs = [assets / "editing_example_subject.webp", assets / "editing_example_background.png"]
    if len(refs) > 2:
        p.error("Editing accepts at most two --reference-image options")
    args.reference_images = [path.expanduser().resolve() for path in refs]
    return args


def padded_frame_count(expected):
    if expected < 1:
        raise ValueError("The source must contain at least one frame")
    count = max(9, expected)
    return count + (1 - count) % 4


def inputs(args):
    import torch
    from engine.apps.media import load_editing_reference
    from engine.apps.validate_transformers import load_editing_video
    from engine.timeline import parse_prompt_timeline

    # The upstream reader resamples to 24 fps and calls editing_resolution on
    # the first source frame before antialiased bilinear resizing.
    limit = args.frames if args.frames is not None else max(1, round(args.duration * avatar.FPS))
    pixels = load_editing_video(args.video, str(args.resolution), limit)
    expected, h, w = pixels.shape[-3:]
    if args.frames is not None and expected != args.frames:
        raise ValueError(f"Editing source has {expected} frames at 24 fps, expected {args.frames}")
    count = padded_frame_count(expected)
    if count > expected:
        tail = pixels[:, :, -1:].expand(-1, -1, count - expected, -1, -1)
        pixels = torch.cat((pixels, tail), dim=2)
    duration = expected / avatar.FPS
    if args.prompt_file is None:
        prompt = args.prompt
    else:
        text = args.prompt_file.read_text(encoding="utf-8")
        if len(parse_prompt_timeline(text)) != 1:
            raise ValueError("Editing requires one static prompt")
        segment, = parse_prompt_timeline(text, duration=duration)
        if segment.start != 0:
            raise ValueError("Editing prompt must cover the first frame")
        prompt = segment.prompt
    if not prompt.strip():
        raise ValueError("Editing prompt is empty")
    return {
        "pixels": pixels, "expected_frames": expected, "inference_frames": count, "prompt": prompt,
        "low_hw": (h, w), "high_hw": (2 * h, 2 * w),
        "reference_pixels": [load_editing_reference(path, str(args.resolution)) for path in args.reference_images],
    }


def encode_source(args, data):
    with avatar.releasing(avatar.make_vae(args.model_root, single_frame_conv2d=args.single_frame_conv2d)) as vae:
        source = vae.encode_only(data.pop("pixels")).transpose(1, 2).cpu()
        h, w = data["low_hw"]
        avatar.check_shape("editing source", source, (1, 48, 1 + (data["inference_frames"] - 1) // 4, h // 16, w // 16))
        if not source.isfinite().all():
            raise ValueError("Non-finite Editing source latents")
        data["source_latent"] = source
        data["reference_latents"] = tuple(avatar.encode_reference(vae, image, "editing reference")
                                         for image in data.pop("reference_pixels"))


def generate_backbone(args, data, record):
    from engine.transformer import ViduS3EditingBackboneRequest
    from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone

    model, info = load_or_convert_backbone(
        args.model_root / EDITING_BACKBONE, task="editing", backend=args.quant_backend, device=avatar.DEVICE,
        timesteps=args.timesteps, **avatar.cache_options(args),
    )
    results = []
    with avatar.releasing(model):
        record.update(avatar.cache_file_info(info), timesteps=list(model.timesteps))
        source = data.pop("source_latent")
        hidden, mask = data.pop("caption")
        request = ViduS3EditingBackboneRequest(
            source_latent=source, reference_latents=data.pop("reference_latents") or (source[:, :, :1],),
            prompt=hidden, prompt_mask=mask, seed=args.seed, video_latent_size=tuple(source.shape[-2:]), mode="prefill",
        )
        for index in range(source.shape[2]):
            with avatar.chunk(record, index, mode=request.mode) as row:
                previous = model.editing_graph
                with avatar.timed(row, "backbone_ms", gpu=True):
                    latent = model.infer(request).video_latent
                row["editing_graph_event"] = ("eager" if model.editing_graph is None else
                                              "replay" if model.editing_graph is previous else "capture")
                avatar.check_shape("editing backbone", latent, (1, 48, 1, *source.shape[-2:]))
                with avatar.timed(row, "offload_ms", gpu=True):
                    results.append(latent.cpu())
            if not results[-1].isfinite().all():
                raise ValueError(f"Non-finite Editing backbone latent at chunk {index}")
            request = replace(request, mode="decode")
    return results


def decode(args, data, low, raw, record, *, full):
    from engine.transformer import ViduS3EditingRefinerRequest
    from vidu_s3_nvfp4.quant_backends import load_or_convert_refiner

    hw = data["high_hw"] if full else data["low_hw"]
    with ExitStack() as stage:
        vae = stage.enter_context(avatar.releasing(avatar.make_vae(
            args.model_root, light=True, feedback=full, single_frame_conv2d=args.single_frame_conv2d,
        )))
        if full:
            model, info = load_or_convert_refiner(
                args.model_root / EDITING_REFINER, task="editing", backend=args.refiner_quant_backend,
                device=avatar.DEVICE, **avatar.cache_options(args),
            )
            stage.enter_context(avatar.releasing(model))
            record.update(avatar.cache_file_info(info))
        stage.callback(vae.streaming_decode_finish)
        stream = stage.enter_context(raw.open("wb"))
        reference, remaining = None, data["expected_frames"]
        previous_frame, delta_sum = None, 0.
        for index, latent in enumerate(low):
            with avatar.chunk(record, index, latent_frames=1, feedback_encode_ms=None) as row:
                if full:
                    request = ViduS3EditingRefinerRequest(
                        video_latent=latent, reference_latent=reference, latent_start=index, seed=args.seed,
                    )
                    with avatar.timed(row, "refiner_ms", gpu=True):
                        latent = model.infer(request).video_latent
                    avatar.check_shape("editing refiner", latent, (1, 48, 1, hw[0] // 16, hw[1] // 16))
                frames, reference = avatar.decode_chunk(vae, latent, hw, index == 0, row,
                                                        feedback=full and index + 1 < len(low))
            count = min(remaining, len(frames))
            row["output_frames"] = count
            if count:
                kept = frames[:count].float()
                avatar.spool(stream, kept)
                if data["expected_frames"] == 1 and kept.amin() == kept.amax():
                    raise ValueError("Generated frame is constant")
                if previous_frame is not None:
                    delta_sum += (kept[0] - previous_frame).abs().sum().item()
                delta_sum += (kept[1:] - kept[:-1]).abs().sum().item()
                previous_frame = kept[-1]
            remaining -= count
        if remaining:
            raise ValueError(f"Editing decoder finished {remaining} frames short")
        transitions = data["expected_frames"] - 1
        if transitions and delta_sum == 0:
            raise ValueError("Generated frames have no temporal variation")
        record["generated_frame_mean_abs_delta"] = delta_sum / (transitions * 3 * hw[0] * hw[1]) if transitions else None


def summarize(report, name):
    stages = report["stages"]
    backbone = stages["backbone"]["chunks"]
    rows = stages[name]["chunks"]
    # Match body chunks across the two serial stages. Exclude KV fill and
    # capture, any trimmed tail and the final refiner call that omits feedback.
    steady = []
    for i, (b, row) in enumerate(zip(backbone, rows, strict=True)):
        row["serial_ms"] = b["total_ms"] + row["total_ms"]
        if (b["editing_graph_event"] == "replay" and row["output_frames"] == BODY_FRAMES
                and (name != "full" or i + 1 < len(rows))):
            steady.append(i)
    serial = [rows[i]["serial_ms"] for i in steady]
    gpu_stages = [stages[key] for key in ("source_vae", "backbone", name)]
    wall = (report["preflight_ms"] + stages["text"]["wall_ms"] + sum(s["wall_ms"] for s in gpu_stages)
            + stages[f"mux_{name}"]["wall_ms"])
    summary = {
        "steady_chunk_indices": steady, "body_frames": BODY_FRAMES, "budget_ms": 1000 * BODY_FRAMES / avatar.FPS,
        "steady_ms": avatar.percentiles(serial),
        "effective_fps": 1000 * BODY_FRAMES * len(serial) / sum(serial) if serial else None,
        "offline_wall_ms": wall, "offline_fps": 1000 * report["expected_frames"] / wall,
        "backbone_ms": avatar.percentiles(backbone[i]["backbone_ms"] for i in steady),
    }
    for key in ("peak_allocated_mib", "peak_reserved_mib"):
        summary[key] = max(s[key] for s in gpu_stages)
    components = ("vae_decode_ms", "refiner_ms", "feedback_encode_ms") if name == "full" else ("vae_decode_ms",)
    for key in components:
        summary[key] = avatar.percentiles(rows[i][key] for i in steady)
    return summary


def run(args, data, report, work):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Editing inference requires one CUDA device")
    torch.cuda.set_device(0)
    report["environment"] = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                             "device": avatar.DEVICE, "gpu": torch.cuda.get_device_name(0)}
    report["vidu_revision"] = avatar.upstream_revision(args.vidu_root)
    raw = work / "frames.rgb"
    with torch.inference_mode():
        with avatar.stage(report, "text"):
            data["caption"] = avatar.encode_captions(args.model_root, {0: data["prompt"]}, "cpu")[0]
        with avatar.stage(report, "source_vae", gpu=True):
            encode_source(args, data)
        with avatar.stage(report, "backbone", gpu=True) as record:
            low = generate_backbone(args, data, record)
        variants = []
        if args.also_no_refiner or args.skip_refiner:
            variants.append("no_refiner")
        if not args.skip_refiner:
            variants.append("full")
        for name in variants:
            full = name == "full"
            with avatar.stage(report, name, gpu=True) as record:
                decode(args, data, low, raw, record, full=full)
            with avatar.stage(report, f"mux_{name}"):
                target = args.out_dir / f"editing_mini_{name}.mp4"
                hw = data["high_hw"] if full else data["low_hw"]
                report["outputs"][name] = avatar.mux(raw, None, target, hw, data["expected_frames"])
                report["outputs"][name]["path"] = target.name
            report.setdefault("summary", {})[name] = summarize(report, name)


def main():
    args = arguments()
    avatar.configure_environment()
    start = time.perf_counter()
    data = avatar.preflight(args, task="editing", read_inputs=inputs)
    settings = {key: getattr(args, key) for key in (
        "duration", "frames", "resolution", "seed", "quant_backend", "refiner_quant_backend", "load_quant_cache",
        "save_quant_cache", "single_frame_conv2d", "also_no_refiner", "skip_refiner",
    )}
    settings.update({key: data[key] for key in ("expected_frames", "inference_frames", "low_hw", "high_hw")})
    settings.update(timesteps=list(args.timesteps or DEFAULT_TIMESTEPS), video=args.video.name, prompt=args.prompt,
                    prompt_file=args.prompt_file.name if args.prompt_file else None,
                    reference_images=[p.name for p in args.reference_images])
    avatar.benchmark(args, data, settings, run, prefix=".editing-", initial={"preflight_ms": avatar.elapsed_ms(start)})


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
