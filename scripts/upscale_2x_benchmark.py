#!/usr/bin/env python3
r"""Upscale a video to exactly 2x and benchmark the upscaler in 12-frame Vidu chunks.

python upscale_2x_benchmark.py --input no_refiner.mp4 --output anime_2x.mp4 \
    --model animevideov3 --fp16 --batch-size 12 --report anime_2x.json

The first chunk warms the model and is encoded once. Steady-state latencies use
complete subsequent chunks (at least 24 input frames). Per-frame times are
amortized. The timer covers model inference and the AnimeVideo area downsample.
Pipeline wall time also covers decoding, transfers, encoding, and audio muxing.
"""

import argparse
import json
import math
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import av
import numpy as np
import torch
from av.video.reformatter import ColorRange, Colorspace, VideoReformatter
from torch import nn
from torch.nn import functional as F


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vidu_s3_nvfp4.models import DEFAULT_WORKSPACE


CHUNK = 12
WEIGHTS_DIR = DEFAULT_WORKSPACE / "models/upscalers"
RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download"
# SHA-256 of the original release assets. torch.hub checks the temporary
# download before publishing it in the cache and uses urllib's proxy settings.
WEIGHTS = {
    "animevideov3": (
        f"{RELEASE}/v0.2.5.0/realesr-animevideov3.pth",
        "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
    ),
    "x2plus": (
        f"{RELEASE}/v0.2.1/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
    ),
}


class SRVGGNetCompact(nn.Module):
    """Native 4x AnimeVideo-v3 trunk with 16 middle convolutions."""

    def __init__(self):
        super().__init__()
        layers = []
        for channels in [3] + [64] * 16:
            layers.extend((nn.Conv2d(channels, 64, 3, padding=1), nn.PReLU(64)))
        layers.append(nn.Conv2d(64, 3 * 4**2, 3, padding=1))
        self.body = nn.Sequential(*layers)
        self.upsampler = nn.PixelShuffle(4)

    def forward(self, x):
        residual = self.upsampler(self.body(x))
        return residual + F.interpolate(x, scale_factor=4, mode="nearest")


class ResidualDenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            channels = 64 + 32 * i
            self.add_module(f"conv{i + 1}", nn.Conv2d(channels, 64 if i == 4 else 32, 3, padding=1))

    def forward(self, x):
        dense = x
        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            growth = F.leaky_relu(conv(dense), 0.2, inplace=True)
            dense = torch.cat((dense, growth), dim=1)
        return x + 0.2 * self.conv5(dense)


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1 = ResidualDenseBlock()
        self.rdb2 = ResidualDenseBlock()
        self.rdb3 = ResidualDenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDBNet(nn.Module):
    """Native RealESRGAN_x2plus with a 12-channel unshuffled input."""

    def __init__(self):
        super().__init__()
        self.conv_first = nn.Conv2d(12, 64, 3, padding=1)
        self.body = nn.Sequential(*(RRDB() for _ in range(23)))
        self.conv_body = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_up1 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_up2 = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_hr = nn.Conv2d(64, 64, 3, padding=1)
        self.conv_last = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        features = self.conv_first(F.pixel_unshuffle(x, 2))
        features = features + self.conv_body(self.body(features))
        for conv in (self.conv_up1, self.conv_up2):
            features = F.interpolate(features, scale_factor=2, mode="nearest")
            features = F.leaky_relu(conv(features), 0.2, inplace=True)
        output = self.conv_last(F.leaky_relu(self.conv_hr(features), 0.2, inplace=True))
        return output[:, :, : 2 * h, : 2 * w]


class Bicubic2x(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False, antialias=True)


def load_upscaler(name, weights_dir):
    if name == "bicubic":
        return Bicubic2x()
    url, digest = WEIGHTS[name]
    path = weights_dir / url.rsplit("/", 1)[1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} to {path.parent}", file=sys.stderr)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest, progress=False)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    network = SRVGGNetCompact() if name == "animevideov3" else RRDBNet()
    key = "params_ema" if "params_ema" in checkpoint else "params"
    network.load_state_dict(checkpoint[key], strict=True)
    if name == "animevideov3":
        return nn.Sequential(network, nn.Upsample(scale_factor=0.5, mode="area"))
    return network


@contextmanager
def staged_path(path):
    """Replace a destination only after its writer has closed successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        temporary = Path(f.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def audio_tracks(source, dest):
    tracks = {}
    for stream in source.streams.audio:
        codec = stream.codec_context
        copy = codec.name in dest.supported_codecs
        if copy:
            target = dest.add_stream_from_template(stream)
        else:
            rates = av.Codec("aac", "w").audio_rates
            rate = min(rates, key=lambda r: abs(r - codec.sample_rate))
            target = dest.add_stream("aac", rate=rate)
            # Some containers describe only the channel count. AAC needs
            # named positions, e.g. FFmpeg's "1c" selects the mono layout.
            layout = codec.layout
            target.layout = f"{codec.channels}c" if layout.name.endswith(" channels") else layout
            target.bit_rate = min(512_000, 96_000 * codec.channels)
        target.metadata.update(stream.metadata)
        target.disposition = stream.disposition
        tracks[stream.index] = target, copy
    return tracks


def decoded_chunks(source, video, dest, tracks):
    """Stream audio to the muxer while collecting bounded batches of video."""
    frames = []
    for packet in source.demux(video, *source.streams.audio):
        if packet.stream.index == video.index:
            for frame in packet.decode():  # Includes delayed frames from the flush packet.
                frames.append(frame)
                if len(frames) == CHUNK:
                    yield frames
                    frames = []
        else:
            target, copy = tracks[packet.stream.index]
            if copy:
                if packet.size:  # Skip only the demuxer's empty flush packet.
                    packet.stream = target
                    dest.mux(packet)
            else:
                for frame in packet.decode():
                    dest.mux(target.encode(frame))
    if frames:
        yield frames
    for target, copy in tracks.values():
        if not copy:
            dest.mux(target.encode(None))


def upscale_chunk(model, frames, device, dtype, batch_size):
    rgb = np.stack([f.to_ndarray(format="rgb24") for f in frames])
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device=device, dtype=dtype).div_(255)
    batches = x.split(batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter_ns()
    outputs = [model(batch) for batch in batches]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6

    images = []
    for output in outputs:
        pixels = output.clamp_(0, 1).mul_(255).round_().to(torch.uint8)
        images.extend(pixels.permute(0, 2, 3, 1).contiguous().cpu().numpy())
    return images, elapsed_ms


def summary(values):
    if values.size == 0:
        return dict.fromkeys(("mean", "median", "p95"))
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


@torch.inference_mode()
def convert(args, model, device, dtype):
    chunk_ms = []
    count = 0
    warmup_frames = 0
    peak_allocated = peak_reserved = None
    start = time.perf_counter()
    with av.open(str(args.input)) as source, staged_path(args.output) as temporary:
        if not source.streams.video:
            raise ValueError(f"No video stream in {args.input}")
        video = source.streams.video[0]
        fps = video.average_rate or video.guessed_rate
        if not fps or fps <= 0 or not video.time_base:
            raise ValueError("The input must provide a video frame rate and time base")
        width, height = video.width, video.height
        # The MP4 movie clock also governs edit lists, including AAC priming
        # and offsets between tracks. Keep fractional-frame and audio precision.
        clocks = [s.time_base.denominator for s in (video, *source.streams.audio)]
        movie_clock = math.lcm(*clocks)
        if movie_clock > 2**31 - 1:
            movie_clock = video.time_base.denominator
        options = {"movflags": "+faststart", "movie_timescale": str(movie_clock)}
        with av.open(str(temporary), "w", format="mp4", options=options) as dest:
            out = dest.add_stream("libx264", rate=fps, options={"crf": "18", "preset": "fast"})
            out.width, out.height, out.pix_fmt = 2 * width, 2 * height, "yuv420p"
            out.time_base = out.codec_context.time_base = video.time_base
            out.codec_context.flags |= av.codec.context.Flags.frame_duration
            # Encode and tag the same YUV matrix so playback colors stay
            # consistent when the upscaled dimensions cross the SD/HD boundary.
            out.codec_context.colorspace = Colorspace.ITU709
            out.codec_context.color_range = ColorRange.MPEG
            out.codec_context.color_primaries = video.codec_context.color_primaries
            out.codec_context.color_trc = video.codec_context.color_trc
            reformatter = VideoReformatter()
            if video.sample_aspect_ratio:
                out.codec_context.sample_aspect_ratio = video.sample_aspect_ratio
            tracks = audio_tracks(source, dest)
            audio_modes = ["copy" if copy else "aac" for _, copy in tracks.values()]
            for frames in decoded_chunks(source, video, dest, tracks):
                if count == CHUNK and device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                images, ms = upscale_chunk(model, frames, device, dtype, args.batch_size)
                if count == 0:
                    warmup_frames = len(frames)
                elif len(frames) == CHUNK:
                    chunk_ms.append(ms)
                    if device.type == "cuda":
                        peak_allocated = torch.cuda.max_memory_allocated(device) / 2**20
                        peak_reserved = torch.cuda.max_memory_reserved(device) / 2**20
                for frame, rgb in zip(frames, images, strict=True):
                    if frame.pts is None or (frame.width, frame.height) != (width, height):
                        raise ValueError("Expected timestamped video frames at a constant resolution")
                    encoded = reformatter.reformat(
                        av.VideoFrame.from_ndarray(rgb, format="rgb24"), format="yuv420p",
                        dst_colorspace=Colorspace.ITU709, dst_color_range=ColorRange.MPEG,
                    )
                    encoded.pts = frame.pts
                    encoded.time_base = frame.time_base
                    encoded.duration = frame.duration
                    dest.mux(out.encode(encoded))
                count += len(frames)
            if not count:
                raise ValueError("The video contains no decodable frames")
            dest.mux(out.encode(None))

    measured = np.asarray(chunk_ms, dtype=np.float64)
    wall = time.perf_counter() - start
    return {
        "model": args.model,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "dtype": str(dtype).removeprefix("torch."),
        "compile": args.compile,
        "batch_size": args.batch_size,
        "max_batch_size_per_chunk": min(args.batch_size, CHUNK),
        "input_resolution": {"width": width, "height": height},
        "output_resolution": {"width": width * 2, "height": height * 2},
        "fps": float(fps),
        "fps_rational": f"{fps.numerator}/{fps.denominator}",
        "frame_count": count,
        "audio_modes": audio_modes,
        "warmup_frames": warmup_frames,
        "steady_chunks": len(chunk_ms),
        "steady_frames": CHUNK * len(chunk_ms),
        "tail_frames": count - warmup_frames - CHUNK * len(chunk_ms),
        "timing_scope": "Model on device, including 4x-to-2x reduction. Per-frame times are amortized.",
        "per_frame_ms": summary(measured / CHUNK),
        "per_12frame_chunk_ms": summary(measured),
        "vidu_chunk_budget_ms": 500,
        "chunks_within_budget": int(np.count_nonzero(measured <= 500)),
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "pipeline_wall_seconds": wall,
        "pipeline_fps": count / wall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=(*WEIGHTS, "bicubic"), required=True)
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                        help="Use FP16 on CUDA (default). CPU uses FP32.")
    parser.add_argument("--batch-size", type=int, default=CHUNK,
                        help="Maximum frames per model call inside each 12-frame timing window (default 12).")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile for the upscaler.")
    parser.add_argument("--report", type=Path, help="Also write the JSON report to this path.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    paths = [p.resolve() for p in (args.input, args.output, args.report) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("--input, --output, and --report require distinct paths")
    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.fp16 and device.type == "cuda" else torch.float32
    model = load_upscaler(args.model, args.weights_dir.expanduser()).eval()
    model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
    if args.compile:
        model = torch.compile(model)
    report = json.dumps(convert(args, model, device, dtype), indent=2, allow_nan=False)
    if args.report:
        with staged_path(args.report) as temporary:
            temporary.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
