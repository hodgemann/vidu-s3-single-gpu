# WVAEProcessor.initialize() initializes NCCL and calls dist.get_rank() even when parallel=False

In `engine/video_vae/wvae/wvae_processor.py`, lines 99–103 of `initialize()` create an NCCL process group whenever distributed PyTorch is uninitialized. A plain Python process with one visible GPU reaches the default environment rendezvous and fails on a missing `RANK`, before the VAE reads its weights. Line 103 also evaluates `dist.get_rank()` as the default argument to `os.environ.get`. Python evaluates that argument even when `LOCAL_RANK` is set. Guarding only the NCCL initialization would therefore still raise an error. [Source at the reviewed revision](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/engine/video_vae/wvae/wvae_processor.py#L96-L104)

## Minimal reproduction

Run on a CUDA host with the upstream dependencies installed. The stub isolates device selection from checkpoint access.

```bash
env -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT -u LOCAL_RANK python - <<'PY'
from unittest.mock import patch
import torch.distributed as dist
from engine.video_vae.wvae.wvae_processor import WVAEProcessor

processor = WVAEProcessor("Wan2.2_VAE.pth", parallel=False, encoder_only=True)
with patch.object(processor, "_build_model") as build:
    processor.initialize()
    build.assert_called_once()
assert not dist.is_initialized()
PY
```

## Suggested change

Replace lines 99–103 with the five lines below. Line 104 can continue to build the model with the selected device and `self.parallel`. Under `torchrun`, `LOCAL_RANK` selects the process-local GPU. In a standalone process the fallback respects the current CUDA device.

```python
        local_rank = int(os.environ.get("LOCAL_RANK", torch.cuda.current_device()))
        if self.parallel and not dist.is_initialized():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
        self.device = f"cuda:{local_rank}"
```
