"""Page single-device Avatar transformer blocks from the original CPU weights."""

from functools import partial
from weakref import proxy

import torch
from torch import nn


class _BlockCall(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, method, *args, **kwargs):
        # Upstream uses a separate block pass for audio and text conditioning.
        call = self.block if method == "forward" else self.block.prepare_conditions
        return call(*args, **kwargs)


class _BlockPrefetcher:
    def __init__(self, blocks, device):
        self.device = device
        self.blocks = tuple(_BlockCall(block).eval() for block in blocks)
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None
        self.finished = None

    def _prefetch(self, index):
        # Bound outstanding weight storage to the current block and one lookahead.
        # A stream dependency alone would still let the host allocate ahead.
        if self.finished is not None:
            self.finished.synchronize()
        block = self.blocks[index]
        with torch.cuda.stream(self.stream):
            state = {name: value.to(self.device, non_blocking=True)
                     for name, value in block.named_parameters() if value.device.type == "cpu"}
            self.pending = index, state, self.stream.record_event()

    def call(self, index, method, args, kwargs):
        if self.pending is None or self.pending[0] != index:
            self.pending = None
            self._prefetch(index)
        _, state, ready = self.pending
        self.pending = None
        compute = torch.cuda.current_stream(self.device)
        compute.wait_event(ready)
        for value in state.values():
            value.record_stream(compute)
        try:
            result = torch.func.functional_call(self.blocks[index], state, (method, *args), kwargs)
            if index + 1 < len(self.blocks):
                self._prefetch(index + 1)
            return result
        except BaseException:
            self.pending = None
            raise
        finally:
            self.finished = compute.record_event()


class _PagedBlock(nn.Module):
    def __init__(self, pager, index):
        super().__init__()
        self.pager = pager
        self.index = index
        self.source = pager.blocks[index]

    def forward(self, *args, **kwargs):
        return self.pager.call(self.index, "forward", args, kwargs)

    def prepare_conditions(self, *args, **kwargs):
        return self.pager.call(self.index, "prepare_conditions", args, kwargs)


def _eager_refiner_forward(model, state, audio_ref, *, first):
    positions = model.prepare_positions(state, audio_ref)
    return model.forward_with_positions(state, audio_ref, positions)


def offload_bf16_blocks(model, *, refiner):
    """Leave transformer linears on CPU and make the small tensors resident."""
    blocks = model.vidu_blocks
    model.vidu_blocks = None
    try:
        model.to(model.device)
    finally:
        model.vidu_blocks = blocks

    for module in blocks.modules():
        if isinstance(module, nn.Linear):
            continue
        # Work on each module's own tensors so children with linear weights
        # stay on CPU. This also retains the folded, nonpersistent AdaLN buffers.
        for name, value in module.named_parameters(recurse=False):
            setattr(module, name, nn.Parameter(value.to(model.device), requires_grad=False))
        for name, value in module.named_buffers(recurse=False):
            setattr(module, name, value.to(model.device))

    pager = _BlockPrefetcher(blocks, model.device)
    model.vidu_blocks = nn.ModuleList(_PagedBlock(pager, index) for index in range(len(blocks)))
    model.vidu_blocks.eval()
    model.bf16_block_offload = True
    if refiner:
        # Upstream captures its refiner unconditionally. Host paging must run eagerly.
        model.forward_cuda_graph = partial(_eager_refiner_forward, proxy(model))
    return model
