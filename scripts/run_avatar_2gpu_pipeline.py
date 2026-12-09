#!/usr/bin/env python3
"""Stream Avatar Mini on one GPU and its refiner, LightVAE and feedback on another."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_avatar_mini as avatar
from vidu_s3_nvfp4.models import BACKBONE, REFINER


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    avatar.add_avatar_arguments(p)
    p.set_defaults(duration=9., resolution=384, quant_backend="nvfp4", refiner_quant_backend="nvfp4", skip_refiner=False)
    p.add_argument("--backbone-device", default="cuda:0")
    p.add_argument("--refiner-device", default="cuda:1")
    p.add_argument("--text-device", choices=("cpu", "cuda:0", "cuda:1"), default="cuda:1")
    p.add_argument("--single-frame-conv2d", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-vae", choices=("none", "default", "reduce-overhead"), default="none",
                   help="Compile LightVAE decoder ('default' recommended for 2-GPU real-time; 'reduce-overhead' is unsafe with multi-threaded CUDA streams)")
    p.add_argument("--queue-size", type=int, default=2, help="Maximum pending windows in each handoff queue")
    args = p.parse_args(argv)
    if args.queue_size < 1:
        p.error("--queue-size must be positive")
    return avatar.resolve_avatar_arguments(p, args)


def pipeline_devices(args):
    import torch

    count = torch.cuda.device_count()
    devices = []
    for name in (args.backbone_device, args.refiner_device):
        device = torch.device(name)
        if device.type != "cuda" or not count:
            raise ValueError("The Avatar pipeline requires two distinct visible CUDA devices")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if device.index >= count:
            raise ValueError(f"{device} is unavailable with {count} visible CUDA devices")
        devices.append(device)
    if devices[0] == devices[1]:
        raise ValueError("Backbone and refiner require distinct CUDA devices")
    text = torch.device(args.text_device)
    if text.type == "cuda" and text.index >= count:
        raise ValueError(f"Text device {text} is unavailable")
    return tuple(devices)


def run_workers(produce, consume, write_frames, queue_size):
    """Run ordered, bounded handoffs. A failed stage wakes both of its peers."""
    if queue_size < 1:
        raise ValueError("queue_size must be positive")
    windows, pixels = queue.Queue(queue_size), queue.Queue(queue_size)
    stopped, failures = threading.Event(), queue.SimpleQueue()

    class Stopped(Exception):
        pass

    def put(channel, value):
        while not stopped.is_set():
            try:
                channel.put(value, timeout=.05)
                return
            except queue.Full:
                continue
        raise Stopped

    def get(channel):
        while not stopped.is_set():
            try:
                return channel.get(timeout=.05)
            except queue.Empty:
                continue
        raise Stopped

    def backbone():
        produce(lambda packet: put(windows, packet))
        put(windows, None)

    def refiner():
        consume(lambda: get(windows), lambda frames: put(pixels, frames))
        put(pixels, None)

    def spool():
        while (frames := get(pixels)) is not None:
            write_frames(frames)

    def guarded(worker):
        try:
            worker()
        except Stopped:
            pass
        except BaseException as exc:
            failures.put(exc)
            stopped.set()

    with ThreadPoolExecutor(3, thread_name_prefix="avatar") as pool:
        try:
            workers = [pool.submit(guarded, worker) for worker in (backbone, refiner, spool)]
            for worker in workers:
                worker.result()
        finally:
            stopped.set()
    if not failures.empty():
        raise failures.get()


def summarize(backbone, windows):
    # An interval belongs to its ending window, including the first selected interval.
    indices = list(range(2, len(windows) - 1))
    intervals = [windows[i]["completed_ms"] - windows[i - 1]["completed_ms"] for i in indices]
    cadence = avatar.percentiles(intervals)
    summary = {
        "steady_window_selection": indices, "body_frames": 12, "budget_ms": 500.,
        "backbone_steady_ms": avatar.percentiles(backbone[i + 1]["backbone_ms"] for i in indices),
        "output_interval_ms": cadence,
        "sustained_fps": 12000. * len(intervals) / sum(intervals) if intervals else None,
        "time_to_first_chunk_ms": windows[0]["completed_ms"],
        "meets_500ms_at_p95": cadence["p95"] <= 500. if intervals else None,
    }
    for key in ("refiner_ms", "vae_decode_ms", "feedback_encode_ms", "gpu1_compute_ms",
                "queue_wait_ms", "offload_ms", "gpu1_total_ms"):
        summary[key] = avatar.percentiles(windows[i][key] for i in indices)
    return summary


def stream_avatar(args, data, report, backbone, refiner, vae, graph, devices, raw):
    import torch
    from engine.transformer import ViduS3AvatarRefinerRequest

    bb_dev, ref_dev = devices
    bb_stream, ref_stream = (torch.cuda.Stream(device=d) for d in devices)
    # PyTorch's cross-device copy also orders work on the destination's current
    # stream. Give the producer its own destination stream, separate from inference.
    copy_dest = torch.cuda.Stream(device=ref_dev)

    def transfer(latent):
        with torch.cuda.stream(copy_dest):
            copied = latent.to(ref_dev, non_blocking=True)
        return copied, bb_stream.record_event()

    ref_audio = data["audio_ref"].to(ref_dev)
    initial_reference = data["hr_reference"].to(ref_dev)
    with torch.cuda.stream(bb_stream):
        probe, ready = transfer(torch.zeros(1, device=bb_dev))
    ref_stream.wait_event(ready)
    for device in devices:
        torch.cuda.synchronize(device)
    del probe, ready

    # Upstream uses process-wide CUDA graph capture. Quiesce the peer only
    # for capture candidates. Ordinary chunks on different GPUs take disjoint
    # locks. Never hold either lock across a blocking Python queue operation.
    locks = (threading.Lock(), threading.Lock())

    @contextmanager
    def gpu_work(worker, capture):
        with ExitStack() as section:
            required = locks if capture else (locks[worker],)
            for lock in required:
                section.enter_context(lock)
            if capture:
                for device in devices:
                    torch.cuda.synchronize(device)
            yield

    def mark(stream):
        return stream.record_event(torch.cuda.Event(enable_timing=True))

    chunks = report["backbone_chunks"] = []
    windows = report["windows"] = []
    backbone_events = []
    window_count = len(data["schedule"]) - 1
    h, w = data["low_hw"]

    def produce(send):
        torch.cuda.set_device(bb_dev)
        with torch.inference_mode(), torch.cuda.stream(bb_stream):
            head = previous_refs = None
            requests = avatar.avatar_requests(args, data, report, portable_paths=True)
            for index, (segment, request) in enumerate(requests):
                capture = (graph is not None and index >= backbone.sink_chunks + backbone.window_chunks
                           and (graph.entry is None or request.prompt is not None or request.references is not previous_refs))
                with gpu_work(0, capture):
                    captures = graph.stats["captures"] if graph else 0
                    replays = graph.stats["replays"] if graph else 0
                    start = mark(bb_stream)
                    latent = backbone.infer(request).video_latent
                    backbone_events.append((start, mark(bb_stream)))
                    avatar.check_shape("backbone", latent, (1, 48, 3 if index else 1, h // 16, w // 16))
                    row = {"index": index, "mode": request.mode, "segment": segment, "latent_frames": latent.shape[2]}
                    if graph:
                        row["cuda_graph_event"] = ("capture" if graph.stats["captures"] > captures else
                                                   "replay" if graph.stats["replays"] > replays else "eager")
                    chunks.append(row)
                    previous_refs = request.references
                    if index == 0:
                        head = latent
                        continue
                    if index == 1:
                        latent = torch.cat((head, latent), dim=2)
                        head = None
                    copied, ready = transfer(latent)
                send((index - 1, copied, ready, time.perf_counter()))

    def consume(receive, send_frames):
        torch.cuda.set_device(ref_dev)
        with torch.inference_mode(), torch.cuda.stream(ref_stream):
            reference, latent_start = initial_reference, 0
            while True:
                wait_start = time.perf_counter()
                packet = receive()
                if packet is None:
                    break
                index, window, ready, enqueued = packet
                with gpu_work(1, index < 2):
                    ref_stream.wait_event(ready)
                    window.record_stream(ref_stream)
                    # wait_event only submits a dependency. Observe its completion
                    # before charging any GPU time to the refiner.
                    ready.synchronize()
                    available = time.perf_counter()
                    pos = 8 + 25 * index
                    request = ViduS3AvatarRefinerRequest(
                        video_latent=window, audio_ref=ref_audio[..., pos:pos + 25], reference_latent=reference,
                        latent_start=latent_start, seed=args.seed,
                    )
                    start = mark(ref_stream)
                    refined = refiner.infer(request).video_latent
                    after_refiner = mark(ref_stream)
                    size = window.shape[2]
                    avatar.check_shape("refiner", refined, (1, 48, size, h // 8, w // 8))
                    frames = vae.streaming_decode_chunk(refined[0])
                    after_decode = mark(ref_stream)
                    count = 4 * size - (3 if index == 0 else 0)
                    avatar.check_shape("decoded video", frames, (count, 3, *data["high_hw"]))
                    feedback = index + 1 < window_count
                    if feedback:
                        reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
                        avatar.check_shape("feedback", reference, (1, 48, 1, h // 8, w // 8))
                    after_feedback = mark(ref_stream) if feedback else after_decode
                    finite = torch.isfinite(frames).all()
                    packed = ((frames.detach().float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
                    packed = packed.permute(0, 2, 3, 1).contiguous()
                    host = torch.empty_like(packed, device="cpu", pin_memory=packed.is_cuda)
                    host.copy_(packed, non_blocking=True)
                    finite_host = finite.to("cpu", non_blocking=True)
                    done = mark(ref_stream)
                    done.synchronize()
                    if not bool(finite_host.item()):
                        raise ValueError("Non-finite pixels from LightVAE")
                    complete = time.perf_counter()
                    completed_ms = (complete - pipeline_start) * 1000
                    windows.append({
                        "index": index, "latent_start": latent_start, "latent_frames": size, "frames": count,
                        "queue_wait_ms": (available - wait_start) * 1000,
                        "enqueue_to_ready_ms": (available - enqueued) * 1000,
                        "refiner_ms": start.elapsed_time(after_refiner), "vae_decode_ms": after_refiner.elapsed_time(after_decode),
                        "feedback_encode_ms": after_decode.elapsed_time(after_feedback) if feedback else None,
                        "gpu1_compute_ms": start.elapsed_time(after_feedback), "offload_ms": after_feedback.elapsed_time(done),
                        "gpu1_total_ms": (complete - wait_start) * 1000, "completed_ms": completed_ms,
                        "output_interval_ms": completed_ms - windows[-1]["completed_ms"] if windows else None,
                    })
                    latent_start += size
                    del frames, packed, finite, finite_host, refined, request, window, packet
                send_frames(host)

    with raw.open("wb") as stream:
        pipeline_start = time.perf_counter()
        try:
            run_workers(produce, consume, lambda frames: avatar.spool(stream, frames), args.queue_size)
        finally:
            # A cancelled worker can leave copies or kernels in flight on its
            # private stream. Drain them before releasing the models on main.
            failure = sys.exception()
            for device in devices:
                try:
                    torch.cuda.synchronize(device)
                except RuntimeError as exc:
                    if failure is None:
                        raise
                    failure.add_note(f"Draining {device} also failed: {exc}")
    for row, (start, end) in zip(chunks, backbone_events, strict=True):
        row["backbone_ms"] = start.elapsed_time(end)
    if len(windows) != window_count:
        raise ValueError(f"Expected {window_count} completed windows, got {len(windows)}")
    report["summary"] = summarize(chunks, windows)


def run(args, data, report, work):
    import torch
    from vidu_s3_nvfp4.cuda_graph import enable_avatar_cuda_graph
    from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone, load_or_convert_refiner

    devices = pipeline_devices(args)
    bb_dev, ref_dev = devices
    for device in devices:
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    report["environment"] = {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                             "gpus": {str(d): torch.cuda.get_device_name(d) for d in devices}}
    report["vidu_revision"] = avatar.upstream_revision(args.vidu_root)
    wav, raw = work / "driving.wav", work / "frames.rgb"
    with torch.inference_mode(), ExitStack() as stages:
        previous_benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = args.cudnn_benchmark
        stages.callback(setattr, torch.backends.cudnn, "benchmark", previous_benchmark)
        avatar.prepare_cpu(args, data, report["stages"].setdefault("conditioning", {}), text_device=args.text_device)
        avatar.write_audio(wav, data["audio"], data["expected_frames"])
        stages.enter_context(torch.cuda.device(bb_dev))
        avatar.encode_references(args, data, device=bb_dev, single_frame_conv2d=args.single_frame_conv2d)
        backbone, info = load_or_convert_backbone(
            args.model_root / BACKBONE, backend=args.quant_backend, device=bb_dev, timesteps=args.timesteps,
            **avatar.cache_options(args),
        )
        stages.enter_context(avatar.releasing(backbone))
        report["stages"]["backbone"] = avatar.cache_file_info(info)
        graph = enable_avatar_cuda_graph(backbone) if args.cuda_graph else None
        report["timesteps"] = list(backbone.timesteps)
        if graph:
            report["cuda_graph_stats"] = graph.stats
        stages.enter_context(torch.cuda.device(ref_dev))
        refiner, info = load_or_convert_refiner(
            args.model_root / REFINER, backend=args.refiner_quant_backend, device=ref_dev, **avatar.cache_options(args),
        )
        stages.enter_context(avatar.releasing(refiner))
        report["stages"]["refiner"] = avatar.cache_file_info(info)
        vae = stages.enter_context(avatar.releasing(avatar.make_vae(
            args.model_root, light=True, feedback=True, device=ref_dev, single_frame_conv2d=args.single_frame_conv2d,
        )))
        if args.compile_vae != "none":
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            vae.model.model.decoder = torch.compile(vae.model.model.decoder, mode=args.compile_vae)
        stages.callback(vae.streaming_decode_finish)
        setup_peaks = {d: avatar.peak(d) for d in devices}
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        stream_avatar(args, data, report, backbone, refiner, vae, graph, devices, raw)
        pipeline_peaks, lifetime_peaks = {}, {}
        for role, d in zip(("backbone_device", "refiner_device"), devices, strict=True):
            peak = avatar.peak(d)
            pipeline_peaks[role] = {"device": str(d), **peak}
            lifetime_peaks[role] = {"device": str(d), **{k: max(v, setup_peaks[d][k]) for k, v in peak.items()}}
        report["summary"].update(peak_vram=lifetime_peaks, pipeline_peak_vram=pipeline_peaks)
    target = args.out_dir / "avatar_mini_2gpu_full.mp4"
    report["outputs"]["full"] = avatar.mux(raw, wav, target, data["high_hw"], data["expected_frames"])
    report["outputs"]["full"]["path"] = target.name


def main():
    args = arguments()
    avatar.configure_environment()
    data = avatar.preflight(args)
    settings = {key: getattr(args, key) for key in (
        "duration", "resolution", "seed", "backbone_device", "refiner_device", "text_device", "quant_backend",
        "refiner_quant_backend", "load_quant_cache", "save_quant_cache", "cuda_graph", "single_frame_conv2d",
        "cudnn_benchmark", "compile_vae", "queue_size",
    )}
    settings.update(image=args.image.name, audio=args.audio.name, prompt=args.prompt,
                    prompt_file=args.prompt_file.name if args.prompt_file else None,
                    reference_timeline=args.reference_timeline.name if args.reference_timeline else None,
                    expected_frames=data["expected_frames"], low_hw=data["low_hw"], high_hw=data["high_hw"],
                    timesteps=list(args.timesteps or avatar.DEFAULT_AVATAR_TIMESTEPS))
    avatar.benchmark(args, data, settings, run, filename="benchmark_2gpu.json", prefix=".avatar-2gpu-")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
