"""Exercise the real avatar state machine with a tiny, locally generated checkpoint."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

# Preload triton before any patch.dict(sys.modules) so C-extension submodules
# (triton._C.libtriton.*) are not evicted when a CPU test's patch exits.
try:
    import triton as _triton  # noqa: F401
except ImportError:
    pass

from vidu_s3_nvfp4.models import DEFAULT_WORKSPACE
from vidu_s3_nvfp4.quant_backends import (
    Nvfp4Linear, convert_backbone_quant, enable_avatar_cuda_graph, load_or_convert_backbone,
)


ROOT = Path(os.environ.get("VIDU_ROOT", DEFAULT_WORKSPACE / "Vidu-S3"))
SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


class Phases(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    widths: tuple


def phases(start, length, dim):
    angle = torch.arange(start, start + length)[:, None] * torch.linspace(.02, .2, dim // 2)
    return Phases(angle.cos(), angle.sin(), (dim,))


@contextmanager
def _scoped_stub_modules(overrides):
    """Replace only stubbed modules and newly imported engine.* modules without evicting torch/triton C extensions."""
    # CPU and real-CUDA fixtures can be run in either order. Dense modules
    # bind their RoPE and attention functions when first imported.
    cached = {k: sys.modules[k] for k in tuple(sys.modules)
              if k == "engine.transformer" or k.startswith("engine.transformer.")}
    for k in cached:
        del sys.modules[k]
    saved = {k: sys.modules.get(k) for k in overrides}
    before_engine = {k for k in sys.modules if k == "engine" or k.startswith("engine.")}
    sys.modules.update(overrides)
    try:
        yield
    finally:
        for k in list(sys.modules):
            if (k == "engine" or k.startswith("engine.")) and k not in before_engine:
                sys.modules.pop(k, None)
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        sys.modules.update(cached)


@contextmanager
def upstream(cpu):
    """Use real loader, embeddings, dense blocks, requests and state transitions on both hosts."""
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(sys, "path", [str(ROOT), *sys.path]))
        if cpu:
            package = ModuleType("engine.transformer")
            package.__path__ = [str(ROOT / "engine/transformer")]
            rope = ModuleType("engine.transformer.triton_ops.rope")
            rope.RotaryPhases = Phases
            rope.video_rotary = lambda grids, start, dim, device, **opts: phases(
                start, sum(t * h * w for t, h, w in grids), dim)
            rope.temporal_rotary = lambda start, length, dim, device, **opts: phases(start, length, dim)

            def rotate(x, pos):
                width = 2 * pos.cos.shape[1]
                a, b = x[..., :width].float().chunk(2, -1)
                c, s = pos.cos[:, None], pos.sin[:, None]
                return torch.cat((a * c - b * s, b * c + a * s, x[..., width:]), -1).to(x.dtype)

            def attention(q, k, v):
                return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                      v.transpose(1, 2)).transpose(1, 2)

            rope.apply_rotary = rotate
            attn = ModuleType("engine.transformer.modules.attention")
            attn.sage_attention = attention
            flash = ModuleType("flash_attn")
            flash.flash_attn_func = attention
            ctx.enter_context(_scoped_stub_modules({m.__name__: m for m in (package, rope, attn, flash)}))
            quant = importlib.import_module("engine.transformer.modules.quantized")

            def cpu_linear(layer, x):
                scale = layer.weight_scale.repeat_interleave(layer.weight.shape[1] // layer.weight_scale.shape[1], 1)
                return F.linear(x, (layer.weight.float() * scale).to(x.dtype), layer.bias)

            ctx.enter_context(patch.object(quant.Int8Linear, "forward", cpu_linear))
        yield importlib.import_module("engine.transformer.models.dense_backbone")


def tiny_backbones(dense, directory, steps, *, backend="int8", depth=2):
    from safetensors.torch import save_file

    config = dict(hidden_size=128, num_attention_heads=2, num_layers=depth, ffn_hidden_size=128, video_channels=16,
                  dac_channels=4, speech_channels=8, text_dim=32, caption_length=16, reference_embeddings=4,
                  rope_interpolate_factor=1.)
    (directory / "config.json").write_text(json.dumps(config))
    options = dict(path=directory, device="cpu", task="avatar", gemm_backend=backend, timesteps=steps, i0_renoise_t=.25,
                   sink_frame_num=4, kv_cache_max_frames=10)
    load = dense.load_weights

    def create_then_load(model, path, **kwargs):
        rng = torch.Generator().manual_seed(249)
        state = {}
        for name, t in model.state_dict().items():
            if t.dtype == torch.int8:
                value = torch.randint(-100, 101, t.shape, generator=rng, dtype=t.dtype)
            elif name.endswith("weight_scale"):
                value = torch.rand(t.shape, generator=rng) * .001 + .0001
            elif t.ndim == 1 and name.endswith("weight"):
                value = torch.ones(t.shape, dtype=t.dtype)
            else:
                value = (torch.randn(t.shape, generator=rng) * .06).to(t.dtype)
            state[name] = value
        save_file(state, path)
        load(model, path, **kwargs)

    with patch.object(dense, "load_weights", create_then_load):
        first = dense.ViduS3DenseBackbone(**options)
    return first, dense.ViduS3DenseBackbone(**options)


@contextmanager
def cpu_graph_api(runner):
    """Simulate a launch into fixed CPU output buffers to test keying, copy_ and ownership."""
    denoise = runner._denoise
    caller = Mock()

    @contextmanager
    def capture(graph, *, stream):
        def record(*static):
            output, current = denoise(*static)

            def replay():
                video, kvs = denoise(*static)
                output.copy_(video)
                for dst, src in zip(current, kvs, strict=True):
                    dst.key.copy_(src.key)
                    dst.value.copy_(src.value)

            graph.replay = replay
            return output, current

        with patch.object(runner, "_denoise", record):
            yield

    with patch.multiple(torch.cuda, device=nullcontext, stream=nullcontext, current_stream=lambda *args: caller,
                        Stream=Mock, graph=capture, CUDAGraph=SimpleNamespace):
        yield


@unittest.skipUnless((ROOT / "engine/transformer").is_dir(), "set VIDU_ROOT to an upstream checkout")
class AvatarGraphTests(unittest.TestCase):
    @torch.inference_mode()
    def check_sequence(self, cpu, steps):
        with tempfile.TemporaryDirectory() as tmp, upstream(cpu) as dense, ExitStack() as ctx:
            eager, trial = tiny_backbones(dense, Path(tmp), steps)
            if not cpu:
                for model in (eager, trial):
                    convert_backbone_quant(model, "nvfp4", torch.device("cuda:0"))
            runner = enable_avatar_cuda_graph(trial)
            self.assertIs(runner, enable_avatar_cuda_graph(trial))
            if cpu:
                ctx.enter_context(cpu_graph_api(runner))
            rng = torch.Generator().manual_seed(35)

            def rand(*shape):
                return torch.randn(shape, generator=rng)

            request = dense.ViduS3AvatarBackboneRequest(
                mode="prefill", prompt=rand(1, 5, 32), seed=23, resolution=(32, 48),
                cond_video_latent=rand(1, 16, 1, 2, 3), audio_ref=rand(1, 4, 8), speech_cond=rand(1, 8, 8),
            )
            held = []
            for i in range(8):
                if i:
                    request = replace(request, mode="decode", cond_video_latent=None, prompt=None, prompt_mask=None,
                                      audio_ref=rand(1, 4, 25), speech_cond=rand(1, 8, 25))
                if i in (4, 5):  # New text, audio, image and noise with identical condition shapes.
                    request = replace(request, prompt=rand(1, 5, 32), references=(rand(1, 16, 1, 2, 3),))
                if i == 6:  # Mask shrinks the caption, and the reference disappears.
                    request = replace(request, prompt=rand(1, 5, 32), prompt_mask=torch.tensor([[1, 1, 0, 0, 1]]),
                                      references=())
                expected = eager.infer(request)
                if cpu and i >= 4:
                    actual = runner._steady_decode(request)
                else:
                    actual = trial.infer(request)
                torch.testing.assert_close(actual.video_latent, expected.video_latent, rtol=0, atol=0)
                torch.testing.assert_close(actual.audio_latent, expected.audio_latent, rtol=0, atol=0)
                self.assertEqual(eager.chunk_index, trial.chunk_index)
                self.assertEqual(len(eager.cache), len(trial.cache))
                self.assertEqual(trial.pending_i0_video_kv is None, i >= 4)
                self.assertTrue(torch.equal(trial.generator.get_state(), eager.generator.get_state()))
                for a, b in zip(eager.cache, trial.cache, strict=True):
                    for kv1, kv2 in zip(a.video + a.audio, b.video + b.audio, strict=True):
                        torch.testing.assert_close(kv1.key, kv2.key, rtol=0, atol=0)
                        torch.testing.assert_close(kv1.value, kv2.value, rtol=0, atol=0)
                if i == 4:
                    for t in (actual.video_latent, *trial.cache[-1].video[0]):
                        held.append((t, t.clone()))
            for tensor, snapshot in held:
                torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)
            if cpu:
                # Also convert an actual folded model loaded by weights.py on CPU.
                eager.reset()
                convert_backbone_quant(eager, "nvfp4", torch.device("cpu"))
                self.assertIsInstance(eager.vidu_blocks[0].self_attention.x_qkv, Nvfp4Linear)
                self.assertIsNone(eager.timestep_embed)
            self.assertEqual(runner.stats, {"captures": 2, "replays": 4})
            eager.release()
            trial.release()
            self.assertIsNone(runner.entry)

    def test_full_cache_state_matches_upstream_on_cpu(self):
        for steps in ((0., .75, 1.), (0., .75, .953125, 1.)):
            with self.subTest(steps=steps):
                self.check_sequence(cpu=True, steps=steps)

    @unittest.skipUnless(SM120, "requires RTX 5090 / SM120 and the Vidu attention wheels")
    def test_native_steady_replay_matches_upstream(self):
        self.check_sequence(cpu=False, steps=(0., .75, .953125, 1.))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and the Vidu attention wheels")
    @torch.inference_mode()
    def test_bf16_offload_matches_resident_avatar(self):
        with tempfile.TemporaryDirectory() as tmp, upstream(cpu=False) as dense:
            root = Path(tmp)
            steps = (0., .75, .953125, 1.)
            tiny_backbones(dense, root, steps, backend="bf16", depth=3)
            opts = dict(backend="bf16", device="cuda:0", timesteps=steps, i0_renoise_t=.25,
                        sink_frame_num=4, kv_cache_max_frames=10, cache_dir=root / "cache", save_cache=True)
            resident, _ = load_or_convert_backbone(root, **opts)
            paged, info = load_or_convert_backbone(root, offload=True, **opts)
            self.assertEqual(info["convert_ms"], 0.)
            self.assertFalse((root / "cache").exists())
            first = paged.vidu_blocks[0].source.block
            self.assertEqual(first.self_attention.x_qkv.weight.device.type, "cpu")
            self.assertEqual(first.self_attention.q_layernorm.weight.device.type, "cuda")
            self.assertEqual(paged.patch_embed[0].weight.device.type, "cuda")
            with self.assertRaisesRegex(ValueError, "GPU-resident"):
                enable_avatar_cuda_graph(paged)

            rng = torch.Generator().manual_seed(35)
            request = dense.ViduS3AvatarBackboneRequest(
                mode="prefill", prompt=torch.randn(1, 5, 32, generator=rng), seed=23, resolution=(32, 48),
                cond_video_latent=torch.randn(1, 16, 1, 2, 3, generator=rng),
                audio_ref=torch.randn(1, 4, 8, generator=rng), speech_cond=torch.randn(1, 8, 8, generator=rng),
            )
            for index in range(6):
                if index:
                    request = replace(request, mode="decode", cond_video_latent=None, prompt=None,
                                      audio_ref=torch.randn(1, 4, 25, generator=rng),
                                      speech_cond=torch.randn(1, 8, 25, generator=rng))
                expected, actual = resident.infer(request), paged.infer(request)
                torch.testing.assert_close(actual.video_latent, expected.video_latent, rtol=0, atol=0)
            self.assertEqual(first.self_attention.x_qkv.weight.device.type, "cpu")
            resident.release()
            paged.release()


if __name__ == "__main__":
    unittest.main()
