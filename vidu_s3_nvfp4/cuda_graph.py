"""Instance-local CUDA graph for the steady-state Vidu Avatar Mini Euler loop."""

from __future__ import annotations

import math
from typing import NamedTuple
from weakref import WeakMethod, proxy

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_unflatten


class _Entry(NamedTuple):
    key: tuple
    graph: torch.cuda.CUDAGraph
    inputs: list[Tensor]
    video: Tensor
    video_kv: list


class AvatarCudaGraphRunner:
    """Keep one layout resident. Replays count launches, including the first after each capture."""

    def __init__(self, model):
        self.model = proxy(model)
        self.original_infer = WeakMethod(model.infer)
        self.original_release = WeakMethod(model.release)
        self.entry: _Entry | None = None
        self.last_stream: torch.cuda.Stream | None = None
        self.stats = {"captures": 0, "replays": 0}

    def clear(self):
        if self.last_stream is not None:
            self.last_stream.synchronize()  # Retire all reads and output clones before freeing the pool.
        self.entry = self.last_stream = None

    def release(self):
        self.clear()
        return self.original_release()()

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def infer(self, request):
        model = self.model
        if request.mode == "prefill":
            self.clear()
        if (request.mode != "decode" or model.cp_group is not None or model.device.type != "cuda"
                or len(model.cache) != model.sink_chunks + model.window_chunks
                or (model.sink_clean and model.chunk_index < model.sink_chunks)):
            return self.original_infer()(request)
        return self._steady_decode(request)

    def _steady_decode(self, request):
        # This checkout has a monolithic infer(), with no overridable avatar
        # denoise method. Mirror only its full-cache, single-device decode branch.
        from engine.transformer.base import ViduS3BackboneOutput
        from engine.transformer.models.dense_backbone import BODY_FRAMES, ChunkKV, temporal_rotary, video_rotary

        model = self.model
        height, width = model.grid
        channels = model.patch_embed[0].in_features
        head_dim = model.patch_embed[0].out_features // model.num_heads
        device, dtype = model.device, model.dtype
        if self.last_stream is not None:
            caller = torch.cuda.current_stream(device)
            if caller != self.last_stream:
                caller.wait_stream(self.last_stream)  # Includes the previous chunk's audio/video KV.
        chunk, cache, pending = model.chunk_index, model.cache, model.pending_i0_video_kv
        if pending is not None and chunk == model.sink_chunks + model.window_chunks:
            cache = (ChunkKV(pending, cache[0].audio), *cache[1:])
            pending = None

        # Mask compaction, optional references and all audio history processing
        # stay eager. Only their resulting tensors cross the capture boundary.
        caption = model.prepare_caption(request, prefill=False)
        dac, audio = model.prepare_audio(request, chunk)
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            refs.append(ref[0, :, 0].flatten(1).T.to(device, dtype))
            grids.append(tuple(ref.shape[2:]))
        ref_rope = video_rotary(grids, 0, head_dim, device, mode="exp2", pinned=True) if refs else None
        ids = torch.tensor([i for i, grid in enumerate(grids, 1) for _ in range(math.prod(grid))],
                           device=device, dtype=torch.long)
        history_frames = sum(len(part.video[0].key) for part in cache) // (height * width)
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope = video_rotary([(history_frames, height, width)], 0, head_dim, device, mode="exp2")
        video_rope = video_rotary([(BODY_FRAMES, height, width)], history_frames, head_dim, device, mode="exp2")
        audio_opts = dict(mode="exp2", interpolation=model.rope_interpolate_factor)
        audio_rope = temporal_rotary(history_audio, len(dac), head_dim // 4, device, **audio_opts)
        audio_history = temporal_rotary(0, history_audio, head_dim // 4, device, **audio_opts)
        text, audio = model.c_embed(caption), model.a_embed(audio)
        reference = model.patch_embed(torch.cat(refs)) if refs else None
        conditions, new_audio = [], []
        for i, block in enumerate(model.vidu_blocks):
            text, audio, reference, condition, raw_audio = block.prepare_conditions(
                text, audio, reference, [part.audio[i] for part in cache],
                audio_rope, audio_history, ref_rope, ids, (len(caption),),
            )
            conditions.append(condition)
            new_audio.append(raw_audio)

        # Advance the upstream CPU RNG exactly once and commit it with the chunk.
        generator = model.generator.clone_state()
        noise = torch.randn((BODY_FRAMES * height * width, channels), generator=generator,
                            dtype=torch.float32, device="cpu").to(device, dtype).float()
        video, new_video = self._run_loop(noise, conditions, cache, video_rope, history_rope)
        cache = (*cache, ChunkKV(new_video, new_audio))
        model.cache = cache[:model.sink_chunks] + cache[-model.window_chunks:]
        model.chunk_index, model.pending_i0_video_kv = chunk + 1, pending
        model.prompt, model.generator = caption, generator
        latent = video.reshape(BODY_FRAMES, height, width, channels).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        return ViduS3BackboneOutput(latent, dac.T.unsqueeze(0).contiguous())

    def _denoise(self, video, conditions, cache, video_rope, history_rope):
        model = self.model
        for step in range(len(model.timesteps) - 1, 0, -1):
            s, t = model.timesteps[step - 1], model.timesteps[step]
            velocity, current = model(video.to(model.dtype), step, conditions, cache, video_rope, history_rope,
                                      write=step == 1)
            video = video + velocity * (s - t)
        return video.to(model.dtype), current

    def _run_loop(self, noise, conditions, cache, video_rope, history_rope):
        leaves, spec = tree_flatten((noise, conditions, cache, video_rope, history_rope))
        tensors = [t for t in leaves if isinstance(t, Tensor)]
        # Static buffers are contiguous. A different source stride only changes
        # copy_, while different optional fields, RoPE widths or Euler constants change the graph.
        layout = tuple((t.shape, t.dtype, t.device) if isinstance(t, Tensor) else t for t in leaves)
        key = (self.model.grid, len(cache), tuple(self.model.timesteps), spec, layout)
        with torch.cuda.device(noise.device):
            caller = torch.cuda.current_stream()
            if self.entry is None or self.entry.key != key:
                self.clear()
                static = [t.clone(memory_format=torch.contiguous_format) if isinstance(t, Tensor) else t
                          for t in leaves]
                args = tree_unflatten(static, spec)
                side = torch.cuda.Stream(device=noise.device)
                side.wait_stream(caller)
                with torch.cuda.stream(side):
                    self._denoise(*args)  # Prime Triton, native GEMM and SageAttention for this layout.
                caller.wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    video, current = self._denoise(*args)
                self.entry = _Entry(key, graph, [t for t in static if isinstance(t, Tensor)], video, current)
                self.stats["captures"] += 1
            else:
                for dst, src in zip(self.entry.inputs, tensors, strict=True):
                    dst.copy_(src)

            entry = self.entry
            entry.graph.replay()  # Capture records work. The first chunk also needs a launch.
            self.last_stream = caller
            self.stats["replays"] += 1
            return entry.video.clone(), [type(kv)(kv.key.clone(), kv.value.clone()) for kv in entry.video_kv]


def enable_avatar_cuda_graph(model) -> AvatarCudaGraphRunner:
    """Install on this avatar instance's normal infer/release entry points. Idempotent."""
    if model.task != "avatar":
        raise ValueError("Avatar CUDA graphs require an avatar backbone")
    if getattr(model, "bf16_block_offload", False):
        raise ValueError("Avatar CUDA graphs require GPU-resident backbone weights")
    runner = getattr(model, "avatar_cuda_graph_runner", None)
    if runner is None:
        runner = AvatarCudaGraphRunner(model)
        model.avatar_cuda_graph_runner = runner
        model.infer, model.release = runner.infer, runner.release
    return runner
