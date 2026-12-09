"""Exercise the public CLI and local checkpoint layout without downloading a model."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

from safetensors.torch import save_file
import torch

from scripts import download_avatar_mini as download
from scripts import run_avatar_mini as runner
from vidu_s3_nvfp4 import models


class CliTests(unittest.TestCase):
    def test_cache_and_refiner_options(self):
        defaults = runner.arguments([])
        self.assertIsNone(defaults.quant_cache_dir)
        self.assertFalse(defaults.load_quant_cache)
        self.assertFalse(defaults.save_quant_cache)
        auto = runner.arguments(["--quant-cache-dir", "quant_cache"])
        self.assertEqual(auto.quant_cache_dir, Path("quant_cache").resolve())
        self.assertTrue(auto.load_quant_cache and auto.save_quant_cache)
        opts = runner.arguments(["--quant-cache-dir", "quant_cache", "--save-quant-cache", "--no-load-quant-cache",
                                 "--refiner-quant-backend", "nvfp4", "--skip-refiner", "--cuda-graph", "--check-only",
                                 "--reference-timeline", "refs.json", "--no-also-no-refiner"])
        self.assertEqual(opts.refiner_quant_backend, "nvfp4")
        self.assertFalse(opts.also_no_refiner)
        self.assertTrue(opts.skip_refiner and opts.cuda_graph and opts.check_only)
        self.assertEqual(opts.reference_timeline, Path("refs.json"))
        self.assertEqual(runner.cache_options(opts), dict(cache_dir=auto.quant_cache_dir, save_cache=True, load_cache=False))
        read = runner.arguments(["--quant-cache-dir", "quant_cache", "--no-save-quant-cache", "--load-quant-cache"])
        self.assertTrue(read.load_quant_cache)
        self.assertFalse(read.save_quant_cache)

    def test_report_settings_include_both_backends_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = runner.arguments(["--out-dir", tmp, "--quant-cache-dir", tmp, "--refiner-quant-backend", "fp8",
                                     "--quant-backend", "nvfp4"])
            data = dict(low_hw=(16, 16), high_hw=(32, 32), expected_frames=25, schedule=[0, 0, 0])
            def finish(args, data, report, work):
                report["summary"] = {}
            with (patch.object(runner, "arguments", return_value=args), patch.dict(os.environ, {}),
                  patch.object(runner, "preflight", return_value=data), patch.object(runner, "run", finish),
                  redirect_stdout(io.StringIO())):
                runner.main()
            settings = json.loads((Path(tmp) / "benchmark.json").read_bytes())["settings"]
            self.assertEqual((settings["quant_backend"], settings["refiner_quant_backend"]), ("nvfp4", "fp8"))
            self.assertEqual(settings["quant_cache_dir"], str(Path(tmp).resolve()))
            self.assertTrue(settings["load_quant_cache"] and settings["save_quant_cache"])

    def test_bf16_checkpoint_paths_and_cuda_graph_validation(self):
        args = runner.arguments(["--model-root", "models", "--quant-backend", "bf16", "--bf16-offload",
                                 "--refiner-dir", "custom-refiner", "--kv-cache-max-frames", "10"])
        self.assertEqual(args.backbone_dir, Path("models", models.BACKBONE_BF16).resolve())
        self.assertEqual(args.refiner_dir, Path("custom-refiner").resolve())
        self.assertEqual(args.refiner_quant_backend, "int8")
        self.assertEqual(args.kv_cache_max_frames, 10)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.arguments(["--quant-backend", "bf16", "--bf16-offload", "--cuda-graph"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.arguments(["--kv-cache-max-frames", "8"])

    def test_bf16_backbone_only_download(self):
        directory = models.BACKBONE_BF16
        files = {str(directory / name): Mock() for name in ("config.json", "export_manifest.json", models.SINGLE)}
        selected, encoder = download.plan_files("GensPI/Vidu-S3", files, precision="bf16",
                                               skip_refiner=True, transformers_only=True)
        self.assertEqual(set(selected), {Path(name) for name in files})
        self.assertIsNone(encoder)

    def test_download_workspace_sources_and_refiner_selection(self):
        self.assertEqual(download.arguments([]).source, "hf")
        opts = download.arguments(["--root", "workspace", "--source", "modelscope", "--skip-refiner", "--dry-run"])
        self.assertEqual(opts.model_root, Path("workspace/models").resolve())
        self.assertTrue(opts.skip_refiner and opts.dry_run)
        self.assertEqual(opts.source, "modelscope")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            download.arguments(["--source", "unknown"])
        files = {}
        for module in (models.BACKBONE, models.REFINER):
            for name in ("config.json", "export_manifest.json", models.SINGLE):
                files[str(module / name)] = Mock()
        for path in (models.LIGHT, models.DAC / "config.json", models.DAC / models.SINGLE):
            files[str(path)] = Mock()
        full, _ = download.plan_files("GensPI/Vidu-S3", files)
        slim, _ = download.plan_files("GensPI/Vidu-S3", files, skip_refiner=True)
        self.assertEqual(set(full) - set(slim), {p for p in full if p.is_relative_to(models.REFINER)})
        self.assertTrue(any(p.is_relative_to(models.BACKBONE) for p in slim))
        self.assertTrue(any(p.is_relative_to(models.REFINER) for p in full))

    def test_dry_run_uses_selected_source_for_all_models_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source in ("hf", "modelscope"):
                args = download.arguments(["--source", source, "--root", tmp, "--dry-run", "--skip-refiner"])
                with (patch.object(download, "arguments", return_value=args), patch.object(download, "inventory") as inv,
                      patch.object(download, "plan_files", return_value=({}, None)) as plan, redirect_stdout(io.StringIO())):
                    download.main()
                self.assertEqual(inv.call_count, 4)
                self.assertTrue(all(c.args[0] == source for c in inv.call_args_list))
                self.assertTrue(all(c.kwargs["skip_refiner"] for c in plan.call_args_list))
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_gated_hub_credentials_are_origin_scoped(self):
        handler = download.HubAuthorization()
        with patch.dict(os.environ, {"HF_TOKEN": "test-token"}):
            hub = handler.https_request(Request("https://huggingface.co/google/model"))
            self.assertEqual(hub.unredirected_hdrs.get("Authorization"), "Bearer test-token")
            self.assertNotIn("Authorization", hub.headers)
            cdn = handler.https_request(Request("https://example.org/file"))
            self.assertFalse(cdn.has_header("Authorization"))

    def test_t5_index_is_published_after_parallel_shards(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            directory = root / models.TEXT
            directory.mkdir(parents=True)
            index = directory / models.INDEX
            weights = {"model.encoder.one": "one.safetensors", "model.encoder.two": "two.safetensors"}
            selected = {models.TEXT / name: Mock(size=16) for name in weights.values()}
            barrier = Barrier(2, timeout=5)

            def fetch(remote, target):
                barrier.wait()
                self.assertFalse(index.exists())
                save_file({key: torch.ones(4) for key, name in weights.items() if name == target.name}, str(target))

            with patch.object(download, "download", side_effect=fetch):
                download.materialize(root, selected, weights, dry_run=False)
            self.assertEqual(json.loads(index.read_text())["weight_map"], weights)

    def test_standalone_scripts_show_help_outside_the_checkout(self):
        scripts = Path(runner.__file__).parent
        with tempfile.TemporaryDirectory() as tmp:
            for script in ("download_avatar_mini.py", "run_avatar_mini.py"):
                result = subprocess.run([sys.executable, "-I", "-B", str(scripts / script), "--help"],
                                        cwd=tmp, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--skip-refiner", result.stdout)


class ModelLayoutTests(unittest.TestCase):
    def test_single_device_vae_builds_feedback_on_selected_gpu_without_nccl(self):
        factory = Mock()
        module = SimpleNamespace(WVAEProcessor=factory)
        root = Path("models")
        with (patch.dict(sys.modules, {"engine.video_vae.wvae.wvae_processor": module}),
              patch.object(torch.distributed, "init_process_group", side_effect=AssertionError("unexpected NCCL"))):
            vae = runner.make_vae(root, light=True, feedback=True, device="cuda:1")
        self.assertFalse(factory.call_args.kwargs["parallel"])
        self.assertFalse(factory.call_args.kwargs["decoder_only"])
        self.assertEqual(factory.call_args.kwargs["studentPath"], str(root / models.LIGHT))
        self.assertEqual(vae.device, "cuda:1")
        vae._build_model.assert_called_once_with(vae.dtype, torch.device("cuda:1"), parallel=False)
        vae.initialize.assert_not_called()

    def test_workspace_environment_precedence(self):
        cmd = [sys.executable, "-B", "-c", "from vidu_s3_nvfp4.models import DEFAULT_WORKSPACE; print(DEFAULT_WORKSPACE)"]
        clean = {k: v for k, v in os.environ.items() if k not in ("TRIAL_ROOT", "VIDU_S3_ROOT")}
        for values, expected in (({}, "vidu-s3-workspace"), ({"TRIAL_ROOT": "legacy"}, "legacy"),
                                 ({"TRIAL_ROOT": "legacy", "VIDU_S3_ROOT": "current"}, "current")):
            result = subprocess.check_output(cmd, env=clean | values, text=True)
            self.assertEqual(result.strip(), expected)

    def test_encoder_only_shards_preserve_serialized_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder = torch.arange(4).float()
            shard = "model-00001-of-00002.safetensors"
            save_file({"model.encoder.layer": encoder, "model.decoder.layer": encoder.clone()}, str(root / shard))
            mapping = {"model.encoder.layer": shard, "model.decoder.layer": shard, "model.decoder.more": "unused.safetensors"}
            selected = models.encoder_map(models.weight_map({"weight_map": mapping}))
            self.assertEqual(selected, {"model.encoder.layer": shard})
            self.assertEqual(models.check_shards(root, selected, encoder=True), 16)
            models.atomic_json(root / models.INDEX, {"metadata": {"total_size": 16}, "weight_map": selected})
            self.assertEqual(models.local_encoder_map(root), selected)
            (root / models.SINGLE).touch()
            with self.assertRaisesRegex(ValueError, "shadows"):
                models.local_encoder_map(root)

    def test_rejects_invalid_index_or_truncated_header(self):
        for index in ({}, {"weight_map": {}}, {"weight_map": {"w": "../escape.safetensors"}}):
            with self.assertRaises(ValueError):
                models.weight_map(index)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / models.SINGLE
            save_file({"w": torch.ones(4)}, str(path))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                models.tensor_header(path)

    def test_normal_preflight_skips_int8_shards_and_check_only_opens_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in (models.WAN, models.LIGHT, models.DAC / "config.json", models.DAC / models.SINGLE,
                         *(models.WAV2VEC / name for name in models.WAV2VEC_FILES), models.TEXT / "config.json"):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(b"{}")
            directory = root / models.BACKBONE
            directory.mkdir(parents=True)
            (directory / "config.json").write_text(json.dumps(
                dict(video_channels=48, dac_channels=64, speech_channels=768, text_dim=4)))
            (directory / models.INDEX).write_text('{"weight_map":{"w":"int8.safetensors"}}')
            manifest = SimpleNamespace(read_export_manifest=lambda *args: {"gemm_backend": "int8"})
            with (patch.dict(sys.modules, {"engine.apps.checkpoint_manifest": manifest}),
                  patch.object(runner, "tensor_header") as header, patch.object(runner, "check_text_weights", return_value=4),
                  patch.object(runner, "check_shards") as check):
                runner.check_models(root, True, check_transformer_shards=False)
                check.assert_not_called()
                self.assertTrue(all(directory not in c.args[0].parents for c in header.call_args_list))
                runner.check_models(root, True, check_transformer_shards=True)
                check.assert_called_once_with(directory, {"w": "int8.safetensors"})


if __name__ == "__main__":
    unittest.main()
