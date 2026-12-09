"""CPU pipeline, benchmark and shardless Editing cache regression tests."""

from contextlib import ExitStack, contextmanager, nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
import importlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

import test_quant_backends as quant_tests
from test_cuda_graph import ROOT, _scoped_stub_modules, upstream
from scripts import download_avatar_mini as download, run_avatar_mini as avatar
from scripts import run_avatar_2gpu_pipeline as pipeline, run_editing_mini as editing
from vidu_s3_nvfp4 import models, quant_backends as quant

HAS_UPSTREAM = (ROOT / "engine/transformer").is_dir()


class CliTests(unittest.TestCase):
    def test_editing_download_plan_respects_both_switches(self):
        self.assertFalse(download.arguments([]).include_editing)
        self.assertTrue(download.arguments(["--include-editing"]).include_editing)
        files = {str(path): Mock() for path in (models.LIGHT, models.DAC / "config.json", models.DAC / models.SINGLE)}
        for directory in (models.BACKBONE, models.REFINER, models.EDITING_BACKBONE, models.EDITING_REFINER):
            names = ["config.json", "export_manifest.json", models.SINGLE]
            if directory == models.EDITING_BACKBONE:
                names = names[:2] + ["w1.safetensors", "w2.safetensors", models.INDEX]
            files.update({str(directory / n): Mock() for n in names})
        files[str(models.EDITING_BACKBONE / models.INDEX)].json.return_value = {
            "weight_map": {"a": "w1.safetensors", "b": "w2.safetensors"},
        }
        for include in (False, True):
            for skip in (False, True):
                selected, _ = download.plan_files("GensPI/Vidu-S3", files, include_editing=include, skip_refiner=skip)
                expected = {Path(p) for p in files if (include or not p.startswith(("editing-mini/", "refiner/editing/")))
                            and (not skip or not p.startswith("refiner/"))}
                self.assertEqual(set(selected), expected)

    def test_pipeline_cli_and_device_selection(self):
        args = pipeline.arguments([])
        self.assertEqual((args.backbone_device, args.refiner_device, args.text_device), ("cuda:0", "cuda:1", "cuda:1"))
        self.assertEqual((args.duration, args.resolution, args.queue_size, args.seed), (9., 384, 2, 0))
        self.assertEqual((args.quant_backend, args.refiner_quant_backend, args.compile_vae), ("nvfp4", "nvfp4", "none"))
        self.assertTrue(args.single_frame_conv2d and args.cudnn_benchmark)
        self.assertFalse(args.cuda_graph or args.load_quant_cache)
        flags = ["--backbone-device", "cuda:2", "--refiner-device", "cuda:3", "--text-device", "cpu",
                 "--compile-vae", "reduce-overhead", "--cuda-graph", "--no-single-frame-conv2d",
                 "--no-cudnn-benchmark", "--quant-cache-dir", "cache", "--no-save-quant-cache", "--queue-size", "1"]
        args = pipeline.arguments(flags)
        self.assertTrue(args.cuda_graph and args.load_quant_cache)
        self.assertFalse(args.single_frame_conv2d or args.cudnn_benchmark or args.save_quant_cache)
        with patch.object(torch.cuda, "device_count", return_value=4):
            self.assertEqual(tuple(map(str, pipeline.pipeline_devices(args))), ("cuda:2", "cuda:3"))
            for name in ("cuda:2", "cpu", "cuda:4"):
                args.refiner_device = name
                with self.assertRaises(ValueError):
                    pipeline.pipeline_devices(args)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pipeline.arguments(["--queue-size", "0"])

    def test_editing_cli_inputs_schedules_and_lengths(self):
        args = editing.arguments([])
        self.assertEqual((args.duration, args.frames, args.resolution, args.seed), (4., None, 512, 0))
        self.assertEqual((args.quant_backend, args.refiner_quant_backend, args.timesteps), ("int8", "int8", None))
        self.assertTrue(args.single_frame_conv2d and args.also_no_refiner)
        self.assertEqual(args.prompt_file.name, "editing_example_prompt.txt")
        refs = ["editing_example_subject.webp", "editing_example_background.png"]
        self.assertEqual([p.name for p in editing.arguments(["--video", str(args.video)]).reference_images], refs)
        for flags in (["--no-default-references"], ["--video", "clip.mp4"]):
            self.assertEqual(editing.arguments(flags).reference_images, [])
        args = editing.arguments(["--frames", "17", "--reference-image", "first", "--reference-image", "second",
                                  "--timesteps", "0,.5,1", "--quant-backend", "fp8", "--skip-refiner",
                                  "--quant-cache-dir", "cache", "--no-load-quant-cache"])
        self.assertEqual([p.name for p in args.reference_images], ["first", "second"])
        self.assertEqual((args.frames, args.duration, args.timesteps), (17, None, (0., .5, 1.)))
        self.assertTrue(args.skip_refiner and args.save_quant_cache)
        self.assertFalse(args.load_quant_cache)
        for flags in (["--frames", "8"], ["--duration", "nan"], ["--frames", "9", "--duration", "1"],
                      ["--reference-image", "a"] * 3, ["--save-quant-cache"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                editing.arguments(flags)

    def test_padding_on_causal_grid(self):
        for expected, padded in ((1, 9), (8, 9), (9, 9), (10, 13), (96, 97), (97, 97), (98, 101)):
            self.assertEqual(editing.padded_frame_count(expected), padded)
        with self.assertRaises(ValueError):
            editing.padded_frame_count(0)

    @unittest.skipUnless(HAS_UPSTREAM, "set VIDU_ROOT to an upstream checkout")
    def test_editing_preflight_checks_only_editing_dependencies(self):
        from safetensors.torch import save_file
        with (tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", [str(ROOT), *sys.path]),
              patch.object(avatar, "check_text_weights", return_value=32)):
            root = Path(tmp)
            for path in (models.WAN, models.LIGHT, models.TEXT / "config.json"):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(b"{}")
            save_file({"w": torch.ones(1)}, str(root / models.LIGHT))
            for path, kind in ((models.EDITING_BACKBONE, "mini"), (models.EDITING_REFINER, "refiner")):
                directory = root / path
                directory.mkdir(parents=True)
                (directory / "config.json").write_text('{"video_channels":48,"text_dim":32}')
                (directory / "export_manifest.json").write_text(json.dumps(dict(task="editing", kind=kind, precision="int8")))
                (directory / models.INDEX).write_text('{"weight_map":{"w":"part.safetensors"}}')
            avatar.check_models(root, False, task="editing", check_transformer_shards=False)
            with self.assertRaises(FileNotFoundError):
                avatar.check_models(root, False, task="editing")
            for path in (models.EDITING_BACKBONE, models.EDITING_REFINER):
                save_file({"w": torch.ones(1)}, str(root / path / "part.safetensors"))
            avatar.check_models(root, False, task="editing")

    def test_check_only_never_enters_cuda_pipeline(self):
        data = dict(expected_frames=25, inference_frames=25, low_hw=(16, 16), high_hw=(32, 32))
        with tempfile.TemporaryDirectory() as tmp:
            for module in (pipeline, editing):
                out = Path(tmp) / "out"
                args = module.arguments(["--check-only", "--out-dir", str(out)])
                log = io.StringIO()
                with (patch.object(module, "arguments", return_value=args), patch.object(avatar, "preflight", return_value=data),
                      patch.object(avatar, "configure_environment"), patch.object(module, "run") as run, redirect_stdout(log)):
                    module.main()
                run.assert_not_called()
                self.assertEqual(json.loads(log.getvalue())["status"], "preflight_passed")
                self.assertFalse(out.exists())


def exercise_worker_failures():
    # A subprocess timeout also catches regressions that strand an executor thread at exit.
    for source in ("backbone", "refiner", "spool"):
        failure = RuntimeError(source)

        def produce(send):
            if source == "backbone":
                raise failure
            for i in range(100):
                send(i)

        def consume(receive, send):
            while (item := receive()) is not None:
                if source == "refiner":
                    raise failure
                send(item)

        def write(frames):
            raise failure

        try:
            pipeline.run_workers(produce, consume, write, 1)
        except RuntimeError as exc:
            if exc is not failure:
                raise
        else:
            raise AssertionError(f"lost {source} failure")


class PipelineTests(unittest.TestCase):
    def test_pipeline_placement_lightvae_flags_and_memory_report(self):
        args = pipeline.arguments(["--compile-vae", "reduce-overhead", "--cudnn-benchmark", "--cuda-graph",
                                   "--backbone-device", "cuda:2", "--refiner-device", "cuda:3", "--text-device", "cpu"])
        bb_dev, ref_dev = map(torch.device, ("cuda:2", "cuda:3"))
        data = dict(audio=Mock(), high_hw=(32, 32), expected_frames=25)
        report = {"stages": {}, "outputs": {}}
        bb, ref, vae = Mock(timesteps=avatar.DEFAULT_AVATAR_TIMESTEPS), Mock(), Mock()
        decoder, compiled = vae.model.model.decoder, Mock()
        original_benchmark = torch.backends.cudnn.benchmark
        def stream(args, data, report, backbone, refiner, processor, graph, devices, raw):
            self.assertEqual((backbone, refiner, processor), (bb, ref, vae))
            self.assertIs(processor.model.model.decoder, compiled)
            self.assertTrue(torch.backends.cudnn.benchmark)
            report["summary"] = {}

        with (tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "stream_avatar", stream),
              patch.multiple(torch.cuda, device_count=lambda: 4, device=lambda d: nullcontext(),
                             get_device_name=str, reset_peak_memory_stats=Mock(),
                             max_memory_allocated=lambda d: d.index * avatar.MIB,
                             max_memory_reserved=lambda d: (d.index + 5) * avatar.MIB),
              patch.object(avatar, "prepare_cpu") as prep, patch.object(avatar, "encode_references") as encode,
              patch.object(avatar, "write_audio"), patch.object(avatar, "mux", return_value={}),
              patch.object(avatar, "make_vae", return_value=vae) as make,
              patch("vidu_s3_nvfp4.cuda_graph.enable_avatar_cuda_graph") as graph,
              patch.object(quant, "load_or_convert_backbone", return_value=(bb, {})) as load_bb,
              patch.object(quant, "load_or_convert_refiner", return_value=(ref, {})) as load_ref,
              patch.object(torch, "compile", return_value=compiled) as compile_decoder):
            pipeline.run(args, data, report, Path(tmp))
        self.assertEqual(torch.backends.cudnn.benchmark, original_benchmark)
        self.assertEqual(prep.call_args.kwargs["text_device"], "cpu")
        encode.assert_called_once_with(args, data, device=bb_dev, single_frame_conv2d=True)
        self.assertEqual((load_bb.call_args.kwargs["device"], load_ref.call_args.kwargs["device"]), (bb_dev, ref_dev))
        make.assert_called_once_with(args.model_root, light=True, feedback=True, device=ref_dev, single_frame_conv2d=True)
        compile_decoder.assert_called_once_with(decoder, mode="reduce-overhead")
        graph.assert_called_once_with(bb)
        for model in (bb, ref, vae):
            model.release.assert_called_once()
        vae.streaming_decode_finish.assert_called_once()
        for scope in ("peak_vram", "pipeline_peak_vram"):
            peaks = report["summary"][scope]
            self.assertEqual(peaks["backbone_device"]["peak_allocated_mib"], 2)
            self.assertEqual(peaks["refiner_device"]["peak_reserved_mib"], 8)

    def test_worker_errors_cancel_full_and_empty_queues(self):
        command = ("import sys; sys.path.insert(0, 'tests'); "
                   "from test_2gpu_and_editing import exercise_worker_failures; exercise_worker_failures()")
        subprocess.run([sys.executable, "-B", "-c", command], cwd=Path(__file__).resolve().parents[1],
                       check=True, capture_output=True, timeout=20)

    def test_cadence_uses_completed_timestamps_and_short_runs_have_no_verdict(self):
        chunks = [{"backbone_ms": 10. * i} for i in range(7)]
        rows = [dict(completed_ms=ms, refiner_ms=20, vae_decode_ms=10, feedback_encode_ms=5, gpu1_compute_ms=35,
                     queue_wait_ms=2, offload_ms=1, gpu1_total_ms=38) for ms in (90, 800, 1100, 1600, 2000, 3000)]
        result = pipeline.summarize(chunks, rows)
        self.assertEqual(result["steady_window_selection"], [2, 3, 4])
        self.assertEqual(result["output_interval_ms"], {"n": 3, "p50": 400., "p95": 490.})
        self.assertEqual(result["backbone_steady_ms"]["p50"], 40.)
        self.assertEqual(result["sustained_fps"], 30.)
        self.assertEqual(result["time_to_first_chunk_ms"], 90.)
        self.assertTrue(result["meets_500ms_at_p95"])
        rows[4]["completed_ms"] += 700
        self.assertFalse(pipeline.summarize(chunks, rows)["meets_500ms_at_p95"])
        short = pipeline.summarize(chunks[:4], rows[:3])
        for value in (short["sustained_fps"], short["output_interval_ms"]["p95"], short["meets_500ms_at_p95"]):
            self.assertIsNone(value)


@contextmanager
def request_types():
    with upstream(cpu=True):
        package = sys.modules["engine.transformer"]
        base = importlib.import_module("engine.transformer.base")
        with ExitStack() as ctx:
            for name in ("ViduS3AvatarBackboneRequest", "ViduS3AvatarRefinerRequest",
                         "ViduS3EditingBackboneRequest", "ViduS3EditingRefinerRequest"):
                ctx.enter_context(patch.object(package, name, getattr(base, name), create=True))
            yield


class HostEvent:
    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return (other.recorded - self.recorded) * 1000


class HostStream:
    def __init__(self, device):
        self.device = device

    def record_event(self, event=None):
        event = event or HostEvent()
        event.recorded = time.perf_counter()
        return event

    def wait_event(self, event):
        assert event.recorded <= time.perf_counter()


class TinyVAE:
    device = "cpu"

    def __init__(self):
        self.first = True
        self.feedback = []

    def encode_only(self, pixels):
        return pixels[:, :1, ::4, ::16, ::16].expand(-1, 48, -1, -1, -1).transpose(1, 2)

    def encode_single_image(self, image):
        if image.ndim == 4:
            image = image.unsqueeze(2)
        result = self.encode_only(image)
        self.feedback.append(result.transpose(1, 2))
        return result

    def streaming_decode_chunk(self, z):
        frames = F.interpolate(z[:3].transpose(0, 1), scale_factor=16, mode="nearest").repeat_interleave(4, dim=0)
        first, self.first = self.first, False
        return frames[3:] if first else frames

    def streaming_decode_finish(self):
        self.first = True

    def release(self):
        pass


def write_test_rgb(stream, frames):
    if frames.dtype == torch.uint8:
        stream.write(frames.numpy().tobytes())
        return
    pixels = frames.permute(0, 2, 3, 1).clamp(-1, 1).add(1).mul(127.5).round().byte()
    stream.write(pixels.numpy().tobytes())


@unittest.skipUnless(HAS_UPSTREAM, "set VIDU_ROOT to an upstream checkout")
class StreamingTests(unittest.TestCase):
    def exercise_pipeline(self, *, cuda):
        args = pipeline.arguments(["--duration", "3", "--queue-size", "1"])
        devices = tuple(map(torch.device, ("cuda:0", "cuda:1") if cuda else ("cpu", "cpu")))
        data = dict(audio_ref=torch.arange(158).expand(1, 64, -1), speech_cond=torch.zeros(1, 768, 158),
                    low_hw=(16, 16), high_hw=(32, 32), schedule=[0] * 7, avatar_reference_timeline=(),
                    source_latent=torch.zeros(1, 48, 1, 1, 1), hr_reference=torch.ones(1, 48, 1, 2, 2),
                    captions={0: (torch.ones(1, 2, 3), torch.ones(1, 2))})
        report, vae = {}, TinyVAE()
        rendezvous = threading.Barrier(2, timeout=5)
        starts, thread_ids = [], {}
        def backbone(request):
            self.assertTrue(torch.is_inference_mode_enabled())
            index = bb.infer.call_count - 1
            thread_ids["backbone"] = threading.get_ident()
            if index == 5:
                rendezvous.wait()  # Refiner must concurrently be inside steady window 2.
            self.assertEqual(request.mode, "prefill" if index == 0 else "decode")
            return SimpleNamespace(video_latent=torch.full((1, 48, 3 if index else 1, 1, 1), index / 8, device=devices[0]))

        def refiner(request):
            self.assertTrue(torch.is_inference_mode_enabled())
            index = len(starts)
            thread_ids["refiner"] = threading.get_ident()
            if index == 2:
                rendezvous.wait()
            starts.append(request.latent_start)
            self.assertEqual(request.video_latent.device, devices[1])
            expected = [0., .125, .125, .125] if index == 0 else [(index + 1) / 8] * 3
            self.assertEqual(request.video_latent[0, 0, :, 0, 0].tolist(), expected)
            ref = vae.feedback[-1] if index else data["hr_reference"]
            torch.testing.assert_close(request.reference_latent.cpu(), ref.cpu())
            self.assertEqual(request.audio_ref[0, 0].tolist(), list(range(8 + index * 25, 33 + index * 25)))
            return SimpleNamespace(video_latent=request.video_latent.expand(-1, -1, -1, 2, 2))

        def spool(stream, frames):
            thread_ids["spool"] = threading.get_ident()
            write_test_rgb(stream, frames)

        bb, ref = Mock(), Mock()
        bb.infer.side_effect, ref.infer.side_effect = backbone, refiner
        with tempfile.TemporaryDirectory() as tmp, request_types(), ExitStack() as ctx:
            if not cuda:
                ctx.enter_context(patch.multiple(torch.cuda, Stream=HostStream, stream=nullcontext,
                                                Event=lambda **kw: HostEvent(), synchronize=Mock(), set_device=Mock()))
                ctx.enter_context(patch.object(torch.Tensor, "record_stream"))
            ctx.enter_context(patch.object(avatar, "spool", spool))
            raw = Path(tmp) / "frames.rgb"
            pipeline.stream_avatar(args, data, report, bb, ref, vae, None, devices, raw)
            self.assertEqual(raw.stat().st_size, 73 * 3 * 32 * 32)
        self.assertEqual(len(set(thread_ids.values())), 3)
        self.assertEqual(starts, [0, 4, 7, 10, 13, 16])
        self.assertEqual(len(vae.feedback), 5)
        self.assertEqual([r["frames"] for r in report["windows"]], [13, 12, 12, 12, 12, 12])
        self.assertIsNone(report["windows"][-1]["feedback_encode_ms"])
        self.assertEqual(report["summary"]["output_interval_ms"]["n"], 3)
        self.assertGreater(report["summary"]["sustained_fps"], 0)

    def test_overlapped_avatar_pipeline_on_cpu(self):
        self.exercise_pipeline(cuda=False)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
    def test_native_cross_device_handoff(self):
        self.exercise_pipeline(cuda=True)

    def test_editing_runner_prefill_feedback_trim_and_report(self):
        video = torch.linspace(-1, 1, 20).reshape(1, 1, 20, 1, 1).expand(1, 3, -1, 16, 16)
        reference_pixels = torch.full((1, 3, 1, 16, 16), .25)
        reader = Mock(return_value=video)
        input_modules = {"engine.apps.validate_transformers": SimpleNamespace(load_editing_video=reader),
                         "engine.apps.media": SimpleNamespace(load_editing_reference=lambda p, r: reference_pixels)}
        for explicit_refs in (False, True):
            with self.subTest(refs=explicit_refs), tempfile.TemporaryDirectory() as tmp, request_types(), ExitStack() as ctx:
                refs = ["--reference-image", "subject.png"] if explicit_refs else ["--no-default-references"]
                args = editing.arguments(["--out-dir", tmp, "--video", "clip.mp4", "--duration", "1",
                                          "--prompt", "edit", "--quant-cache-dir", tmp, "--quant-backend", "nvfp4",
                                          "--refiner-quant-backend", "fp8", *refs])
                ctx.enter_context(patch.dict(sys.modules, input_modules))
                data = editing.inputs(args)
                reader.assert_called_with(args.video, "512", 24)
                self.assertEqual((data["expected_frames"], data["inference_frames"]), (20, 21))
                torch.testing.assert_close(data["pixels"][:, :, -1], video[:, :, -1])
                bb = Mock(timesteps=editing.DEFAULT_TIMESTEPS, editing_graph=None)
                ref, source_vae, low_vae, full_vae = Mock(), TinyVAE(), TinyVAE(), TinyVAE()
                def backbone(request):
                    i = bb.infer.call_count - 1
                    self.assertEqual(request.mode, "prefill" if i == 0 else "decode")
                    self.assertEqual(request.video_latent_size, (1, 1))
                    expected = source_vae.feedback[0] if explicit_refs else request.source_latent[:, :, :1]
                    torch.testing.assert_close(request.reference_latents[0], expected)
                    if i == 2:
                        bb.editing_graph = object()
                    return SimpleNamespace(video_latent=request.source_latent[:, :, i:i + 1])

                def refiner(request):
                    i = ref.infer.call_count - 1
                    self.assertEqual((request.latent_start, request.video_latent.shape[2]), (i, 1))
                    if i == 0:
                        self.assertIsNone(request.reference_latent)
                    else:
                        torch.testing.assert_close(request.reference_latent, full_vae.feedback[-1])
                    return SimpleNamespace(video_latent=request.video_latent.expand(-1, -1, -1, 2, 2))

                def check_rgb(raw, wav, target, hw, count):
                    self.assertIsNone(wav)
                    self.assertEqual(raw.stat().st_size, count * 3 * hw[0] * hw[1])
                    return {"path": target.name, "frames": count}

                bb.infer.side_effect, ref.infer.side_effect = backbone, refiner
                ctx.enter_context(patch.object(editing, "arguments", return_value=args))
                ctx.enter_context(patch.object(avatar, "preflight", return_value=data))
                ctx.enter_context(patch.object(avatar, "configure_environment"))
                ctx.enter_context(patch.object(avatar, "encode_captions", return_value={0: (torch.ones(1, 2, 3), None)}))
                factory = ctx.enter_context(patch.object(avatar, "make_vae", side_effect=[source_vae, low_vae, full_vae]))
                load_bb = ctx.enter_context(patch.object(quant, "load_or_convert_backbone", return_value=(bb, {})))
                load_ref = ctx.enter_context(patch.object(quant, "load_or_convert_refiner", return_value=(ref, {})))
                ctx.enter_context(patch.multiple(torch.cuda, is_available=lambda: True, get_device_name=lambda d: "test",
                                                set_device=Mock(), synchronize=Mock(), reset_peak_memory_stats=Mock(),
                                                empty_cache=Mock(), max_memory_allocated=lambda d: 2**20,
                                                max_memory_reserved=lambda d: 2**21))
                ctx.enter_context(patch.object(avatar, "spool", write_test_rgb))
                ctx.enter_context(patch.object(avatar, "mux", check_rgb))
                with redirect_stdout(io.StringIO()):
                    editing.main()
                for loader, path, backend in ((load_bb, models.EDITING_BACKBONE, "nvfp4"),
                                              (load_ref, models.EDITING_REFINER, "fp8")):
                    self.assertEqual(loader.call_args.args, (args.model_root / path,))
                    self.assertEqual(loader.call_args.kwargs["task"], "editing")
                    self.assertEqual(loader.call_args.kwargs["backend"], backend)
                    self.assertTrue(loader.call_args.kwargs["load_cache"] and loader.call_args.kwargs["save_cache"])
                self.assertTrue(all(c.kwargs["single_frame_conv2d"] for c in factory.call_args_list))
                self.assertTrue(factory.call_args.kwargs["feedback"])
                self.assertEqual(len(full_vae.feedback), 5)
                report = json.loads((Path(tmp) / "benchmark.json").read_bytes())
                self.assertEqual(report["status"], "passed")
                for name in ("no_refiner", "full"):
                    self.assertEqual(report["outputs"][name], {"path": f"editing_mini_{name}.mp4", "frames": 20})
                    summary = report["summary"][name]
                    self.assertEqual(summary["steady_chunk_indices"], [3, 4])
                    self.assertEqual((summary["peak_allocated_mib"], summary["peak_reserved_mib"]), (1, 2))
                    self.assertAlmostEqual(summary["budget_ms"], 1000 * 4 / 24)
                    self.assertGreater(summary["effective_fps"], 0)
                    self.assertEqual(report["stages"][name]["chunks"][-1]["output_frames"], 3)


@unittest.skipUnless(HAS_UPSTREAM, "set VIDU_ROOT to an upstream checkout")
class EditingCacheTests(quant_tests.UpstreamLoaderFixture, unittest.TestCase):
    @torch.inference_mode()
    def check_backbone_inference(self, cold, warm):
        # Exercise the actual converted forward methods and upstream Editing
        # prefill/decode on CPU. Only the hardware kernels use tensor oracles.
        def fp8_rows(x):
            scale = (x.float().abs().amax(1, keepdim=True) / 448).clamp_min(1e-12)
            return (x.float() / scale).to(torch.float8_e4m3fn), scale

        def scaled_mm(a, b, *, scale_a, scale_b, output_dtype, **kwargs):
            if a.dtype == torch.float4_e2m1fn_x2:
                a = quant_tests.unpack(a, scale_a, 1.)
                b = quant_tests.unpack(b.T, scale_b, 1.).T
            else:
                a, b = a.float() * scale_a, b.float() * scale_b
            return (a @ b).to(output_dtype)

        source = torch.randn(1, 16, 3, 2, 2)
        req = self.backbone_module.ViduS3EditingBackboneRequest(
            source, torch.randn(1, 4, 32), reference_latents=(source[:, :, :1],), mode="prefill",
        )
        with (patch.object(quant, "quantize_nvfp4_swizzled", quant.nvfp4_quantize_ref),
              patch.object(quant, "quantize_fp8_rowwise", fp8_rows), patch.object(F, "scaled_mm", scaled_mm)):
            for _ in range(source.shape[2]):
                expected = cold.infer(req).video_latent
                self.assertTrue(expected.isfinite().all())
                torch.testing.assert_close(warm.infer(req).video_latent, expected, atol=0, rtol=0)
                req = replace(req, mode="decode")

    def check_kind(self, kind):
        for backend in ("nvfp4", "fp8"):
            with (self.subTest(backend=backend), patch.object(torch, "load", side_effect=AssertionError("pickle read")),
                  patch.object(torch, "save", side_effect=AssertionError("pickle write"))):
                (self.root / "export_manifest.json").unlink(missing_ok=True)
                cold, warm = self.exercise(kind, backend, task="editing")
                for model in (cold, warm):
                    self.assertIsNone(getattr(model, "a_embed", None))
                    self.assertIsNone(getattr(model.vidu_blocks[0], "a_adamod", None))
                    self.assertFalse(hasattr(model.vidu_blocks[0], "a_modulation"))
                    cls = quant.Nvfp4Linear if backend == "nvfp4" else quant.Fp8RowwiseLinear
                    self.assertIsInstance(model.vidu_blocks[0].self_attention.x_qkv, cls)
                    if kind == "backbone":
                        self.assertEqual(model.timesteps, editing.DEFAULT_TIMESTEPS)
                if kind == "backbone":
                    self.check_backbone_inference(cold, warm)

    def test_editing_backbone_cold_and_shardless_warm(self):
        self.check_kind("backbone")

    def test_editing_refiner_cold_and_shardless_warm(self):
        self.check_kind("refiner")


@unittest.skipUnless(HAS_UPSTREAM and quant_tests.SM120, "requires RTX 5090 / SM120 and the upstream checkout")
class NativeEditingTests(quant_tests.UpstreamLoaderFixture, unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(_scoped_stub_modules({}))
        self.dense = self.enterContext(upstream(cpu=False))

    @torch.inference_mode()
    def test_native_editing_graph_capture_and_replay_both_backends(self):
        self.export(self.dense, self.dense.ViduS3DenseBackbone, task="editing")
        for backend in ("fp8", "nvfp4"):
            with self.subTest(backend=backend):
                model, _ = quant.load_or_convert_backbone(self.root, device="cuda:0", task="editing",
                                                         backend=backend, kv_cache_max_frames=2)
                with avatar.releasing(model):
                    source = torch.randn(1, 16, 4, 4, 4)
                    req = self.dense.ViduS3EditingBackboneRequest(source, torch.randn(1, 8, 32),
                                                                  reference_latents=(source[:, :, :1],), mode="prefill")
                    for i in range(4):
                        result = model.infer(req).video_latent
                        self.assertTrue(result.isfinite().all())
                        if i == 2:
                            captured = model.editing_graph
                            self.assertIsNotNone(captured)
                        req = replace(req, mode="decode")
                    self.assertIs(model.editing_graph, captured)


if __name__ == "__main__":
    unittest.main()
