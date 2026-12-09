"""Run with python -m unittest discover -s tests. CUDA tests require SM120."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

# Preload triton before any patch.dict(sys.modules) so C-extension submodules
# (triton._C.libtriton.*) are not evicted when a CPU test's patch exits.
try:
    import triton as _triton  # noqa: F401
except ImportError:
    pass

from vidu_s3_nvfp4 import quant_backends as fast
from vidu_s3_nvfp4.models import DEFAULT_WORKSPACE
from scripts import run_avatar_mini as runner


VIDU_ROOT = Path(os.environ.get("VIDU_ROOT", DEFAULT_WORKSPACE / "Vidu-S3"))
QUANT_MODULE = "engine.transformer.modules.quantized"
# Load the actual leaf class without importing engine.transformer's CUDA extensions on macOS.
spec = importlib.util.spec_from_file_location(QUANT_MODULE, VIDU_ROOT / "engine/transformer/modules/quantized.py")
if Path(spec.origin).is_file():
    quantized = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quantized)
else:
    # Standalone packing tests only need the published grouped INT8 tensor layout.
    from types import SimpleNamespace

    class Int8Linear(nn.Module):
        def __init__(self, k, n, *, group_size=64, bias=False, dtype=torch.bfloat16):
            super().__init__()
            self.register_buffer("weight", torch.empty(n, k, dtype=torch.int8))
            self.register_buffer("weight_scale", torch.empty(n, k // group_size, dtype=torch.float32))
            self.bias = nn.Parameter(torch.empty(n, dtype=dtype)) if bias else None

    quantized = SimpleNamespace(Int8Linear=Int8Linear)

SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


def unpack(quant, swizzled, global_scale):
    m, packed_k = quant.shape
    rows, blocks = swizzled.shape
    scales = swizzled.float().view(rows // 128, blocks // 4, 32, 4, 4)
    scales = scales.permute(0, 3, 2, 1, 4).reshape(rows, blocks)[:m, :packed_k // 8]
    data = quant.view(torch.uint8)
    code = torch.stack((data & 15, data >> 4), -1).reshape(m, packed_k // 8, 16).long()
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=data.device)
    signed = torch.where(code >= 8, -table[code & 7], table[code & 7])
    return (signed * scales.unsqueeze(-1)).reshape(m, 2 * packed_k) * global_scale


def relative_rmse(actual, reference):
    return ((actual.float() - reference.float()).norm() / reference.float().norm()).item()


def source_layer(n, k, group_size, bias):
    layer = quantized.Int8Linear(k, n, group_size=group_size, bias=bias, dtype=torch.bfloat16)
    rng = torch.Generator().manual_seed(n + k)
    layer.weight.random_(-128, 128, generator=rng)
    layer.weight[0].zero_()
    layer.weight_scale.uniform_(0, .02, generator=rng)
    if bias:
        layer.bias.detach().normal_(generator=rng)
    return layer


class QuantizationTests(unittest.TestCase):
    def test_cli_and_steady_sample_selection(self):
        with patch.object(sys, "argv", ["run_avatar_mini"]):
            defaults = runner.arguments()
        self.assertEqual((defaults.quant_backend, defaults.cuda_graph, defaults.timesteps), ("int8", False, None))
        with patch.object(sys, "argv", ["run_avatar_mini", "--quant-backend", "nvfp4", "--cuda-graph",
                                       "--timesteps", "0.0,0.75,1.0"]):
            options = runner.arguments()
        self.assertEqual((options.quant_backend, options.cuda_graph, options.timesteps), ("nvfp4", True, (0, .75, 1)))
        for invalid in ("0", "0,1,1", ".1,1", "0,nan,1", "0,,1", "0,.5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                runner.parse_timesteps(invalid)
        events = ("eager", "eager", "eager", "capture", "replay", "capture", "replay")
        rows = [dict(cuda_graph_event=e, backbone_ms=i, total_ms=i) for i, e in enumerate(events)]
        stages = {s: {"wall_ms": 1} for s in ("cpu", "reference_vae", "mux_no_refiner")}
        stages.update(backbone={"chunks": rows, "wall_ms": 1}, no_refiner={
            "chunks": [{"vae_decode_ms": 1, "total_ms": 1} for _ in rows], "wall_ms": 1})
        info = runner.summarize({"cuda_graph": True, "stages": stages, "outputs": ["no_refiner"],
                                "duration_body_seconds": 3.})
        self.assertEqual(info["backbone_steady_ms"], runner.stats([4, 6]))
        self.assertEqual(info["no_refiner"]["serial_steady_ms"], runner.stats([5, 7]))

    def test_nibbles_and_ties(self):
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        values = torch.cat((levels, -levels)).view(1, 16)
        expected = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
        self.assertEqual(fast._pack_e2m1(values).tolist(), [expected])
        mids = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 999.])
        self.assertEqual(fast._pack_e2m1(mids).tolist(), [0x20, 0x42, 0x64, 0x76])
        q, blocks, scale = fast.nvfp4_quantize_ref(values * 448)
        self.assertEqual(q.view(torch.uint8).tolist(), [expected])
        torch.testing.assert_close(unpack(q, blocks, scale), values * 448, rtol=0, atol=0)

    def test_zero_underflow_and_dynamic_range(self):
        x = torch.zeros(3, 48)
        x[0, 0] = 2688
        x[1, :16] = -1e-9  # All 16 values share an E4M3 scale which rounds to zero.
        x[2, 16:32] = torch.arange(16) * 1e-2
        q, b, g = fast.nvfp4_quantize_ref(x)
        self.assertEqual(g.shape, ())
        self.assertEqual(g.dtype, torch.float32)
        self.assertEqual(g.item(), 1.)
        self.assertEqual(q.shape, (3, 24))
        self.assertEqual(b.shape, (128, 4))
        self.assertTrue((q.view(torch.uint8)[1] == 0).all())
        restored = unpack(q, b, g)
        self.assertTrue(torch.isfinite(restored).all())
        self.assertLess(relative_rmse(restored[2], x[2]), .13)
        for m in (0, 17):
            q, b, g = fast.nvfp4_quantize_ref(torch.zeros(m, 16))
            self.assertTrue((q.view(torch.uint8) == 0).all())
            self.assertTrue((b.view(torch.uint8) == 0).all())
            self.assertAlmostEqual(g.item(), 1e-12, places=18)

    def test_swizzled_store_offsets_and_padding(self):
        # Run the actual JIT helper's arithmetic on CPU indices. Only the
        # import-time decorators are stubbed on hosts without the CUDA toolchain.
        triton = Mock()
        triton.jit.side_effect = lambda fn: fn
        path = Path(fast.__file__).with_name("_quant_triton.py")
        kernel_spec = importlib.util.spec_from_file_location("cpu_store_offsets", path)
        kernels = importlib.util.module_from_spec(kernel_spec)
        with patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}):
            kernel_spec.loader.exec_module(kernels)
        for m, kb in ((1, 1), (129, 9), (273, 17), (384, 20)):
            rows, cols = (m + 127) // 128 * 128, (kb + 3) // 4 * 4
            row = torch.arange(rows)[:, None]
            col = torch.arange(cols)[None, :]
            offset = kernels.swizzled_offset(row, col, cols)
            self.assertEqual(offset.unique().numel(), rows * cols)
            # Two bytes distinguish every input in these tiles, including repeated low bytes.
            ids = (row * cols + col + 1)[:m, :kb]
            for shift in (0, 8):
                labels = (ids >> shift).to(torch.uint8)
                padded = torch.zeros(rows, cols, dtype=torch.uint8)
                padded[:m, :kb] = labels
                stored = fast.swizzle_32_4_4(labels)
                self.assertTrue(torch.equal(stored.flatten()[offset], padded))

    def test_convert_grouped_int8(self):
        for n, k, group_size, bias in ((64, 128, 64, True), (256, 256, 128, False), (320, 128, 64, True)):
            for backend in ("fp8", "nvfp4"):
                with self.subTest(shape=(n, k), backend=backend):
                    layer = source_layer(n, k, group_size, bias)
                    expected = layer.weight.float() * layer.weight_scale.repeat_interleave(group_size, dim=1)
                    other = nn.Linear(3, 2)
                    model = nn.Sequential(nn.ModuleList([layer, layer]), other).eval()
                    model.device = torch.device("cpu")
                    self.assertIs(fast.convert_backbone_quant(model, "int8", model.device)[0][0], layer)
                    with patch.dict(sys.modules, {QUANT_MODULE: quantized}):
                        self.assertIs(fast.convert_backbone_quant(model, backend, model.device), model)
                    linear = model[0][0]
                    self.assertIs(linear, model[0][1])
                    self.assertIs(model[1], other)
                    self.assertFalse(linear.training)
                    if bias:
                        torch.testing.assert_close(linear.bias, layer.bias, rtol=0, atol=0)
                    else:
                        self.assertIsNone(linear.bias)
                    self.assertEqual(linear(torch.empty(2, 0, k, dtype=torch.bfloat16)).shape, (2, 0, n))
                    if backend == "fp8":
                        self.assertIsInstance(linear, fast.Fp8RowwiseLinear)
                        scale = (expected.abs().amax(1) / 448).clamp_min(1e-12)
                        torch.testing.assert_close(linear.weight_scale, scale[None], rtol=0, atol=0)
                        codes = (expected / scale[:, None]).to(torch.float8_e4m3fn).view(torch.uint8)
                        self.assertTrue(torch.equal(linear.weight_fp8.view(torch.uint8), codes))
                        self.assertLess(relative_rmse(linear.weight_fp8.float() * scale[:, None], expected), .035)
                    else:
                        self.assertIsInstance(linear, fast.Nvfp4Linear)
                        packed = linear.weight_fp4, linear.weight_scale, linear.weight_global_scale
                        reference = fast.nvfp4_quantize_ref(expected)
                        for actual, want in zip(packed[:2], reference[:2]):
                            self.assertTrue(torch.equal(actual.view(torch.uint8), want.view(torch.uint8)))
                        torch.testing.assert_close(packed[2], reference[2], rtol=0, atol=0)
                        self.assertLess(relative_rmse(unpack(*packed), expected), .12)

    def test_random_normal_gemm_error(self):
        for seed in (0, 11, 2026):
            rng = torch.Generator().manual_seed(seed)
            x, w = (torch.randn(256, 256, generator=rng).bfloat16() for _ in range(2))
            qx, qw = (unpack(*fast.nvfp4_quantize_ref(t)) for t in (x, w))
            # Relative RMS against BF16 GEMM. With both independent operands
            # quantized the specified E2M1 recipe measures ~0.134 on these seeds.
            self.assertLess(relative_rmse(qx @ qw.T, x @ w.T), .15)


@unittest.skipUnless(SM120, "requires RTX 5090 / SM120")
class NativeCudaTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cache_restores_directly_to_cuda_for_native_gemm(self):
        device = torch.device("cuda:0")
        x = torch.randn(2, 19, 256, device=device, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "native.safetensors"
            sidecar = weights.with_suffix(".meta.json")
            for cls in (fast.Nvfp4Linear, fast.Fp8RowwiseLinear):
                cold = cls.from_int8(source_layer(256, 256, 64, True), device)
                fast.save_quant_cache(cold, weights, sidecar, metadata={})
                with torch.device("meta"):
                    skeleton = quantized.Int8Linear(256, 256, bias=True, dtype=torch.bfloat16)
                warm = fast.restore_quant_cache_into_skeleton(skeleton, weights, json.loads(sidecar.read_bytes()), device)
                self.assertTrue(all(t.device == device for t in warm.buffers()))
                assert_identical(self, cold, warm)
                torch.testing.assert_close(cold(x), warm(x), atol=0, rtol=0)

    def test_fused_quantization_matches_oracle(self):
        for m, k in ((1, 16), (25, 48), (137, 144), (385, 256), (25, 10880)):
            x = torch.randn(m, k * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
            x[0, :16] = 0
            actual = fast.quantize_nvfp4_swizzled(x)
            expected = fast.nvfp4_quantize_ref(x)
            for a, b in zip(actual[:2], expected[:2]):
                self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (m, k))
            torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
            xq, scale = fast.quantize_fp8_rowwise(x)
            row_scale = (x.float().abs().amax(1, keepdim=True) / 448).clamp_min(1e-12)
            torch.testing.assert_close(scale, row_scale)
            want = (x.float() / row_scale).to(torch.float8_e4m3fn)
            self.assertTrue(torch.equal(xq.view(torch.uint8), want.view(torch.uint8)))

    def test_native_gemm_graph_and_bias(self):
        for cls in (fast.Fp8RowwiseLinear, fast.Nvfp4Linear):
            linear = cls.from_int8(source_layer(256, 256, 64, True), torch.device("cuda"))
            x = torch.randn(3, 47, 256, device="cuda", dtype=torch.bfloat16)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                linear(x)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                result = linear(x)
            for amplitude in (0., .03125, 17.):
                x.normal_().mul_(amplitude)
                graph.replay()
                torch.testing.assert_close(result, linear(x), rtol=0, atol=0)
                flat = x.flatten(0, 1)
                if cls is fast.Nvfp4Linear:
                    a = unpack(*fast.nvfp4_quantize_ref(flat))
                    b = unpack(linear.weight_fp4, linear.weight_scale, linear.weight_global_scale)
                else:
                    quant, scale = fast.quantize_fp8_rowwise(flat)
                    a = quant.float() * scale
                    b = linear.weight_fp8.float() * linear.weight_scale.T
                expected = ((a @ b.T).bfloat16() + linear.bias).view_as(result)
                self.assertLess(relative_rmse(result, expected), .012)


class FoldedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("meta")
        self.timestep_embed = nn.Linear(4, 4)
        self.block = nn.Module()
        for name in ("x_adamod", "c_adamod", "a_adamod"):
            setattr(self.block, name, nn.Linear(4, 4))
        self.final_layer = nn.Module()
        self.final_layer.adaln_modulation = nn.Linear(4, 4)
        self.block.proj = quantized.Int8Linear(64, 11, group_size=32, bias=True, dtype=torch.bfloat16)
        self.block.tied_proj = self.block.proj
        self.other = quantized.Int8Linear(64, 5, group_size=64, bias=False, dtype=torch.bfloat16)
        self.native = nn.Linear(4, 4)
        self.shared = self.native.weight
        self.register_buffer("shared_buffer", self.shared, persistent=False)
        self.register_buffer("transpose", self.shared.detach().T)
        self.register_buffer("row", self.shared.detach()[1])
        self.register_buffer("same_row", self.row)

    def fold(self):
        self.timestep_embed = None
        for i, branch in enumerate(("x", "c", "a")):
            setattr(self.block, branch + "_adamod", None)
            self.block.register_buffer(branch + "_modulation", torch.arange(16).reshape(4, 4).float() + i,
                                       persistent=False)
        self.final_layer.adaln_modulation = None
        self.final_layer.register_buffer("scale", torch.arange(4).bfloat16(), persistent=False)


def converted(backend):
    model = FoldedModel()
    model.fold()
    for layer in (model.block.proj, model.other):
        layer.weight.random_(-127, 128)
        layer.weight_scale.uniform_(.001, .02)
        if layer.bias is not None:
            layer.bias.detach().zero_()
    with patch.dict(sys.modules, {QUANT_MODULE: quantized}):
        return fast.convert_quantized_model(model.eval().requires_grad_(False), backend, torch.device("cpu"))


def restore(weights, meta):
    with torch.device("meta"):
        skeleton = FoldedModel()
    return fast.restore_quant_cache_into_skeleton(skeleton, weights, meta, torch.device("cpu"))


def assert_identical(case, a, b):
    for method in ("named_parameters", "named_buffers"):
        left = dict(getattr(a, method)(remove_duplicate=False))
        right = dict(getattr(b, method)(remove_duplicate=False))
        case.assertEqual(left.keys(), right.keys())
        for name, tensor in left.items():
            other = right[name]
            case.assertEqual((tensor.dtype, tensor.shape), (other.dtype, other.shape), name)
            case.assertFalse(other.is_meta, name)
            case.assertFalse(other.requires_grad, name)
            lhs, rhs = (t.detach().cpu().contiguous().reshape(-1).view(torch.uint8) for t in (tensor, other))
            case.assertTrue(torch.equal(lhs, rhs), name)
    case.assertEqual(set(a.state_dict()), set(b.state_dict()))


class DiskCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.weights = self.directory / "converted.safetensors"
        self.meta_path = self.directory / "converted.meta.json"

    def save(self, model, **metadata):
        fast.save_quant_cache(model, self.weights, self.meta_path, metadata=metadata)
        return json.loads(self.meta_path.read_bytes())

    def test_round_trip_exotic_dtypes_folded_buffers_and_aliases(self):
        from safetensors.torch import safe_open
        for backend in ("nvfp4", "fp8"):
            with self.subTest(backend=backend):
                original = converted(backend)
                meta = self.save(original, backend=backend)
                self.assertEqual(meta["format_version"], 1)
                self.assertEqual(meta["non_persistent_buffers"], [
                    "block.a_modulation", "block.c_modulation", "block.x_modulation", "final_layer.scale", "shared_buffer",
                ])
                self.assertEqual(meta["quantized_modules"]["block.proj"],
                                 dict(out_features=11, in_features=64, has_bias=True,
                                      **{"class": "Nvfp4Linear" if backend == "nvfp4" else "Fp8RowwiseLinear"}))
                self.assertFalse(meta["quantized_modules"]["other"]["has_bias"])
                with safe_open(str(self.weights), framework="pt") as payload:
                    self.assertTrue(set(meta["tensor_aliases"]).isdisjoint(payload.keys()))
                    for key in set(payload.keys()) & meta["dtype_overrides"].keys():
                        self.assertEqual(payload.get_tensor(key).dtype, torch.uint8)
                result = restore(self.weights, meta)
                assert_identical(self, original, result)
                self.assertIs(result.block.proj, result.block.tied_proj)
                self.assertIs(result.shared, result.native.weight)
                self.assertIs(result.shared, result.shared_buffer)
                self.assertIs(result.row, result.same_row)
                self.assertEqual(result.row.data_ptr(), result.shared[1].data_ptr())
                self.assertEqual(result.transpose.stride(), result.shared.T.stride())
                self.assertIsNone(result.timestep_embed)
                self.assertIsNone(result.block.x_adamod)
                self.assertIsNone(result.final_layer.adaln_modulation)
                self.assertEqual(result.device, torch.device("cpu"))
                self.assertFalse(any(m.training for m in result.modules()))

    def test_overlapping_views_with_no_covering_tensor_share_storage_after_restore(self):
        def layout():
            model = nn.Module()
            data = torch.arange(16, dtype=torch.float32)
            model.register_buffer("left", data[1:7])
            model.register_buffer("right", data[5:12])
            model.register_buffer("bytes", data.view(torch.uint8)[16:28], persistent=False)
            model.register_buffer("repeated", data[6:7].expand(3))
            return model

        original = layout()
        meta = self.save(original)
        with torch.device("meta"):
            skeleton = layout()
        result = fast.restore_quant_cache_into_skeleton(skeleton, self.weights, meta, torch.device("cpu"))
        assert_identical(self, original, result)
        self.assertEqual(len(meta["shared_storage"]), 1)
        result.right[1] = 42.
        self.assertEqual(result.left[-1].item(), 42.)
        self.assertEqual(result.repeated.tolist(), [42.] * 3)
        self.assertTrue(torch.equal(result.bytes[-4:], result.right[1:2].view(torch.uint8)))

    def test_atomic_replace_preserves_previous_pair_on_errors(self):
        model = converted("nvfp4")
        meta = self.save(model, task="avatar")
        before = self.weights.read_bytes(), self.meta_path.read_bytes()
        files = set(self.directory.iterdir())

        def partial_write(tensors, path, **kwargs):
            Path(path).write_bytes(b"incomplete")
            raise OSError("interrupted write")

        with patch("safetensors.torch.save_file", partial_write), self.assertRaises(OSError):
            self.save(model, task="editing")
        with patch.object(fast, "atomic_json", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.save(model, task="editing")
        self.assertEqual(set(self.directory.iterdir()), files)
        self.assertEqual((self.weights.read_bytes(), self.meta_path.read_bytes()), before)
        assert_identical(self, model, restore(self.weights, meta))

    def test_concurrent_publication_keeps_matching_pair(self):
        models = [converted("fp8"), converted("nvfp4")]
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(fast.save_quant_cache, model, self.weights, self.meta_path, metadata={"writer": i})
                       for i, model in enumerate(models)]
            for completed in futures:
                completed.result()
        meta = json.loads(self.meta_path.read_bytes())
        assert_identical(self, models[meta["writer"]], restore(self.weights, meta))

    def test_corruption_and_mismatched_sidecar_rejected(self):
        meta = self.save(converted("nvfp4"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            restore(self.weights, dict(meta, dtype_overrides={}))
        with self.weights.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            value = stream.read(1)[0]
            stream.seek(-1, os.SEEK_END)
            stream.write(bytes([value ^ 1]))
        # Advance mtime past coarse filesystem clock ticks (e.g. Linux ext4 jiffies).
        stat = self.weights.stat()
        os.utime(self.weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        with self.assertRaisesRegex(ValueError, "checksum"):
            restore(self.weights, meta)
        self.weights.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "checksum"):
            restore(self.weights, meta)

    def test_strictly_consumes_payload_and_requires_all_skeleton_slots(self):
        from safetensors.torch import load_file, safe_open, save_file
        meta = self.save(converted("fp8"))
        tensors = load_file(str(self.weights))
        with safe_open(str(self.weights), framework="pt") as f:
            header = f.metadata()
        bad = self.directory / "bad.safetensors"
        for change in ("missing", "unexpected", "shape", "dtype"):
            with self.subTest(change=change):
                values = tensors.copy()
                if change == "missing":
                    del values["final_layer.scale"]
                elif change == "unexpected":
                    values["extra"] = torch.zeros(1)
                elif change == "shape":
                    values["block.proj.weight_fp8"] = torch.zeros(11, 1, dtype=torch.uint8)
                else:
                    values["block.proj.weight_fp8"] = values["block.proj.weight_fp8"].float()
                save_file(values, str(bad), metadata=header)
                with self.assertRaises(ValueError):
                    restore(bad, dict(meta, file_stamp=fast._file_stamp(bad)))

    def test_fingerprint_and_key_are_deterministic(self):
        from safetensors.torch import save_file
        config = self.directory / "config.json"
        config.write_text("{}")
        single = self.directory / "model.safetensors"
        save_file({"w": torch.ones(3)}, str(single))
        fp = fast.checkpoint_fingerprint(self.directory)
        self.assertRegex(fp, r"^[0-9a-f]{64}$")
        save_file({"w": torch.zeros(3)}, str(single))
        self.assertEqual(fast.checkpoint_fingerprint(self.directory), fp)
        save_file({"w": torch.zeros(4)}, str(single))
        self.assertNotEqual(fast.checkpoint_fingerprint(self.directory), fp)
        (self.directory / "model.safetensors.index.json").write_text('{"weight_map":{}}')
        fp = fast.checkpoint_fingerprint(self.directory)
        single.unlink()
        self.assertEqual(fast.checkpoint_fingerprint(self.directory), fp)
        (self.directory / "export_manifest.json").write_text("{}")
        self.assertNotEqual(fast.checkpoint_fingerprint(self.directory), fp)
        args = dict(kind="backbone", task="avatar", backend="fp8", source_fingerprint=fp)
        key = fast.quant_cache_key(**args, timesteps=[0, 1], extra={"b": 2, "a": True})
        self.assertRegex(key, r"^[0-9a-f]{16}$")
        self.assertEqual(key, fast.quant_cache_key(**args, timesteps=(0., 1.), extra={"a": True, "b": 2}))
        self.assertNotEqual(key, fast.quant_cache_key(**args, timesteps=[0, .5, 1]))
        for k, v in (("kind", "refiner"), ("backend", "nvfp4"), ("task", "editing"), ("source_fingerprint", "other")):
            other = fast.quant_cache_key(**(args | {k: v}), timesteps=[0, 1], extra={"b": 2, "a": True})
            self.assertNotEqual(key, other)


class UpstreamLoaderFixture:
    def setUp(self):
        from test_cuda_graph import upstream
        from types import ModuleType

        ctx = self.enterContext
        self.root = Path(ctx(tempfile.TemporaryDirectory()))
        self.backbone_module = ctx(upstream(cpu=True))
        stubs = {}
        for name in ("refiner_affine", "refiner_swiglu"):
            module = ModuleType(f"engine.transformer.triton_ops.{name}")
            setattr(module, name, Mock(side_effect=AssertionError("unexpected GPU inference in a loader test")))
            stubs[module.__name__] = module
        ctx(patch.dict(sys.modules, stubs))
        self.refiner_module = importlib.import_module("engine.transformer.models.dense_refiner")

    def export(self, module, cls, task="avatar"):
        from safetensors.torch import save_file

        config = dict(hidden_size=128, num_attention_heads=2, num_layers=2, ffn_hidden_size=128, video_channels=16,
                      dac_channels=4, speech_channels=8, text_dim=32, caption_length=8, reference_embeddings=4,
                      rope_interpolate_factor=1.25, upscaler_channels=32, upscaler_blocks=1)
        if task == "editing":
            for name in ("dac_channels", "speech_channels", "reference_embeddings", "rope_interpolate_factor"):
                del config[name]
        (self.root / "config.json").write_text(json.dumps(config))
        shard = self.root / "part.safetensors"

        class Exported(Exception):
            pass

        def write(model, path, **kwargs):
            rng = torch.Generator().manual_seed(5090)
            tensors = {}
            for name, tensor in model.state_dict().items():
                if tensor.dtype == torch.int8:
                    value = torch.randint(-127, 128, tensor.shape, dtype=tensor.dtype, generator=rng)
                else:
                    value = torch.rand(tensor.shape, generator=rng).mul_(.02).to(tensor.dtype)
                tensors[name] = value
            save_file(tensors, str(shard))
            (self.root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": dict.fromkeys(tensors, shard.name),
            }))
            raise Exported

        with patch.object(module, "load_weights", write), self.assertRaises(Exported):
            cls(path=self.root, task=task, device="cuda:0")
        return shard

    @torch.inference_mode()
    def exercise(self, kind, backend, task="avatar"):
        if kind == "refiner":
            module, load, cls = self.refiner_module, fast.load_or_convert_refiner, self.refiner_module.ViduS3DenseRefiner
        else:
            module, load = self.backbone_module, fast.load_or_convert_backbone
            cls = module.ViduS3DenseBackbone
        shard = self.export(module, cls, task)
        options = dict(backend=backend, task=task, device="cpu", cache_dir=self.root / "cache", save_cache=True)
        if kind == "refiner":
            options["device"] = "cuda:0"
        elif task == "avatar":
            options.update(timesteps=(0., .75, 1.), i0_renoise_t=.25, sink_frame_num=4, kv_cache_max_frames=10,
                           sink_clean=False)
        with ExitStack() as ctx:
            if kind == "refiner":
                # Keep the real constructor's CUDA validation, actual CPU fold
                # and conversion. Substitute CPU only at the transfer boundary.
                convert, restore_into = fast.convert_quantized_model, fast.restore_quant_cache_into_skeleton
                ctx.enter_context(patch.object(fast, "convert_quantized_model",
                                               side_effect=lambda m, b, d: convert(m, b, "cpu")))
                ctx.enter_context(patch.object(fast, "restore_quant_cache_into_skeleton",
                                               side_effect=lambda m, p, meta, d: restore_into(m, p, meta, "cpu")))
                ctx.enter_context(patch.object(torch.cuda, "synchronize"))
                ctx.enter_context(patch.object(torch.cuda, "device", return_value=nullcontext()))
                empty = ctx.enter_context(patch.object(torch.cuda, "empty_cache"))
            with patch.object(module, "load_weights", wraps=module.load_weights) as reads:
                cold, info = load(self.root, **options)
            reads.assert_called_once()
            if kind == "refiner":
                empty.assert_called_once()
            self.assertFalse(info["cache_hit"])
            self.assertTrue(info["cache_saved"])
            self.assertGreater(info["convert_ms"], 0)
            self.assertGreater(info["cache_save_ms"], 0)
            self.assertIn(f"{kind}_{task}_{backend}_", info["cache_path"])
            shard.rename(shard.with_suffix(".offline"))
            block_cls = type(cold.vidu_blocks[0])
            with (patch.object(module, "load_weights", side_effect=AssertionError("INT8 read on hit")) as reads,
                  patch.object(block_cls, "precompute_adaln", side_effect=AssertionError("AdaLN fold on hit")),
                  patch.object(cls, "to", side_effect=AssertionError("early device move on hit"))):
                warm, warm_info = load(self.root, **options)
            reads.assert_not_called()
            self.assertEqual(warm_info["cache_path"], info["cache_path"])
            self.assertTrue(warm_info["cache_hit"])
            self.assertFalse(warm_info["cache_saved"])
            self.assertEqual((warm_info["convert_ms"], warm_info["cache_save_ms"]), (0., 0.))
            self.assertGreater(warm_info["load_ms"], 0)
            assert_identical(self, cold, warm)
            self.assertEqual(vars(cold).keys(), vars(warm).keys())
            for name, value in vars(cold).items():
                if not name.startswith("_"):
                    self.assertEqual(value, getattr(warm, name), name)
            shard.with_suffix(".offline").rename(shard)
            if kind == "backbone":
                _, changed = load(self.root, **(options | {"timesteps": [0., 1.]}))
                self.assertFalse(changed["cache_hit"])
                self.assertNotEqual(changed["cache_path"], info["cache_path"])
                _, changed = load(self.root, **(options | {"i0_renoise_t": 0.}))
                self.assertNotEqual(changed["cache_path"], info["cache_path"])
            (self.root / "export_manifest.json").write_text('{"revision":2}')
            _, changed = load(self.root, **options)
            self.assertFalse(changed["cache_hit"])
            self.assertNotEqual(changed["cache_path"], info["cache_path"])
        return cold, warm


@unittest.skipUnless((VIDU_ROOT / "engine/transformer").is_dir(), "set VIDU_ROOT to an upstream checkout")
class UpstreamLoaderTests(UpstreamLoaderFixture, unittest.TestCase):
    def test_upstream_backbone_cold_and_shardless_warm(self):
        for backend in ("fp8", "nvfp4"):
            with self.subTest(backend=backend):
                (self.root / "export_manifest.json").unlink(missing_ok=True)
                self.exercise("backbone", backend)

    def test_upstream_refiner_cold_and_shardless_warm(self):
        for backend in ("fp8", "nvfp4"):
            with self.subTest(backend=backend):
                (self.root / "export_manifest.json").unlink(missing_ok=True)
                self.exercise("refiner", backend)

    def test_corrupt_or_stale_cache_rebuilds_and_honors_flags(self):
        self.export(self.backbone_module, self.backbone_module.ViduS3DenseBackbone)
        options = dict(backend="fp8", cache_dir=self.root / "cache", device="cpu")
        load = fast.load_or_convert_backbone
        _, info = load(self.root, **options, save_cache=True)
        weights = Path(info["cache_path"])
        path = weights.with_suffix(".meta.json")
        good = json.loads(path.read_bytes())
        for field, value in (("source_fingerprint", "changed"), ("backend", "nvfp4"), ("task", "editing"),
                             ("cache_key", "changed"), ("timesteps", [0., 1.]), ("format_version", 99)):
            path.write_text(json.dumps(good | {field: value}))
            with self.subTest(field=field), self.assertWarnsRegex(UserWarning, "invalid cache"):
                _, invalid = load(self.root, **options)
            self.assertFalse(invalid["cache_hit"])
            self.assertFalse(invalid["cache_saved"])
        path.write_text("{")
        with self.assertWarnsRegex(UserWarning, "invalid cache"):
            _, fixed = load(self.root, **options, save_cache=True)
        self.assertTrue(fixed["cache_saved"])
        weights.write_bytes(b"broken")
        with self.assertWarnsRegex(UserWarning, "invalid cache"):
            _, fixed = load(self.root, **options, save_cache=True)
        self.assertTrue(fixed["cache_saved"])
        _, hit = load(self.root, **options)
        self.assertTrue(hit["cache_hit"])
        _, bypass = load(self.root, **options, load_cache=False)
        self.assertFalse(bypass["cache_hit"])
        self.assertFalse(bypass["cache_saved"])
        _, int8 = load(self.root, **(options | {"backend": "int8"}), save_cache=True)
        self.assertIsNone(int8["cache_path"])
        self.assertEqual(int8["convert_ms"], 0.)


if __name__ == "__main__":
    unittest.main()
