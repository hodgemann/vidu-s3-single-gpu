[English](README.md) | [中文](README_ZH.md)

# 在单张 RTX 4090 或 RTX 5090 上运行 Vidu S3 Avatar Mini

单张显卡即可分阶段运行 19.2B 的 Avatar Mini 主干和可选的 12.9B Avatar Refiner。**24 GB RTX 4090** 支持逐行 FP8，也可通过 CPU 卸载运行官方 BF16 Mini 权重。**32 GB RTX 5090** 还支持原生 NVFP4。[RTX 4090 FP8](#单张-rtx-4090-离线推理) · [BF16 Mini 与 CPU 卸载](#bf16-主干与-cpu-卸载) · [RTX 5090 NVFP4](#rtx-5090-官方样例基准)

文本和音频在 CPU 上编码，参考图在 GPU 上编码。每个 GPU 阶段完成后释放模型，再加载下一阶段。运行器以 `parallel=False` 在指定设备上构建上游 WVAE，单个 Python 进程即可推理，无需 `torchrun` 或 NCCL 进程组。[Vidu-S3 上游仓库](https://github.com/shengshu-ai/Vidu-S3) · [WVAE 问题草案](docs/UPSTREAM_WVAE_ISSUE.md)

**仅分发代码，采用 MIT 许可证。** 权重由用户直接从发布方下载。Vidu 的地域、商业收入条款和 Google 的 Gemma 条款分别适用于对应模型。[代码许可证](LICENSE) · [模型许可说明](#代码与模型许可)

- **Blackwell SM120 原生 NVFP4。** 使用 PyTorch `torch.nn.functional.scaled_mm` 计算打包的 E2M1 权重和激活。融合 Triton 核通过内联 PTX `cvt.rn.satfinite.e2m1x2.f32` 将两个值打包为一个字节，同时按 `SWIZZLE_32_4_4` 布局写入 E4M3 块尺度。主干和 Refiner 也可分别选择逐行 FP8 后端。[PyTorch scaled_mm](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_mm.html)
- **无需额外下载量化权重。** 首次在本地转换官方分组 INT8 权重。后续运行从 safetensors 和 JSON 元数据直接恢复到目标设备（Mini 主干 `9.7 GiB`、Refiner `5.2 GiB`），全程无需 pickle。RTX 5090 实测热加载耗时：**Mini `2.46 秒`**（OS 页缓存命中）、**Refiner `0.69–0.75 秒`**，且 `convert_ms = 0`。
- **仅下载 T5Gemma 编码器所需分片。** 下载器根据官方索引选择包含编码器张量的分片，跳过五个仅含解码器的分片，节省 **20.66 GiB**。每个文件均按发布方提供的校验值验证。
- **两种 2× 输出方式。** 可使用官方潜空间 Refiner 和高分辨率反馈，也可在 Mini 输出上测试像素超分。基准脚本支持 `realesr-animevideov3`、`RealESRGAN_x2plus` 和双三次插值。

想在浏览器中使用 Avatar Mini？[Vidu S3 Studio](https://github.com/hodgemann/vidu-s3-studio) 支持将生成任务加入队列、编辑提示词时间轴，以及在指定时间切换参考图。

## 四步快速开始

在本仓库根目录执行以下命令。GPU 环境需要 Linux x86-64、支持 CUDA 13 的驱动，以及 `PATH` 中的 `uv` 或 `conda`。上游 GPU wheel 对应 CPython 3.14 与 PyTorch `2.11.0+cu130`。CPU 编码、权重转换需要主机内存，磁盘须能容纳原始权重、转换缓存及替换缓存时的临时文件。[上游环境依赖](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/requirements.txt) · [GPU 计算能力表](https://developer.nvidia.com/cuda/gpus)

第 1、2 步适用于两种显卡。第 3、4 步在 RTX 5090 上运行 NVFP4。使用 RTX 4090 时，完成第 2 步后可选用以下命令。[FP8](#单张-rtx-4090-离线推理) · [BF16 与 CPU 卸载](#bf16-主干与-cpu-卸载)

1. **创建工作区和运行环境。** 脚本安装上游依赖，并以可编辑模式安装本包。

   ```bash
   export VIDU_S3_ROOT="${VIDU_S3_ROOT:-$PWD/vidu-s3-workspace}"
   bash scripts/setup_env.sh
   PY="$VIDU_S3_ROOT/venv/bin/python"
   CACHE="$VIDU_S3_ROOT/quant_cache"
   ```

2. **下载 Mini 和条件编码器。** 默认源为 Hugging Face。先在 Google 模型页接受条款，再用工作区环境中的 `hf auth login` 登录，或设置有读取权限的 `HF_TOKEN`。**中国大陆可使用 ModelScope 镜像**，在命令末尾添加 `--source modelscope`，模型许可同样适用。`--dry-run` 只列出文件和大小。去掉 `--skip-refiner` 即可同时下载 Refiner。[Google T5Gemma 访问页面](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)

   ```bash
   "$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" --skip-refiner
   ```

3. **首次运行官方样例并写入缓存。** 使用空缓存可测得冷启动时间。运行器默认读取上游仓库中的图片、音频和提示词。

   ```bash
   "$PY" scripts/run_avatar_mini.py --resolution 384 --duration 30 --seed 0 \
     --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
     --out-dir "$VIDU_S3_ROOT/outputs/cold"
   ```

4. **复用同一缓存运行。** 热启动的 MP4 和 `benchmark.json` 写入独立目录。检查 `stages.backbone.cache_hit` 与 `stages.backbone.convert_ms`，应分别为 `true` 和 `0`。

   ```bash
   "$PY" scripts/run_avatar_mini.py --resolution 384 --duration 30 --seed 0 \
     --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
     --out-dir "$VIDU_S3_ROOT/outputs/warm"
   ```

## 单张 RTX 4090 离线推理

完成快速开始的前两步后，可将已下载的 INT8 权重转换为逐行 FP8。缩短注意力窗口会减少主干可使用的历史潜变量帧数，可能改变较长视频中的动作表现。

```bash
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration 4.5 \
  --quant-backend fp8 --kv-cache-max-frames 10 --skip-refiner \
  --quant-cache-dir "$CACHE" --out-dir "$VIDU_S3_ROOT/outputs/fp8-384"
```

以下是在 2026 年 12 月 8 日使用 24 GiB RTX 4090、PyTorch `2.11.0+cu130` 和上游样例测得的结果。各次运行使用种子 `0` 与默认 Euler 时间步，生成 4.5 秒正文块。每个 MP4 均验证为 24 fps、109 帧，并含 48 kHz 双声道音轨。显存为主干阶段 PyTorch 的已分配峰值，正文块 p50 和 p95 排除了预填充及首个正文块。

| 主干与分辨率预设 | KV 缓存（潜变量帧） | LightVAE 输出 | 已分配显存峰值 | 正文块 p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| FP8，384 | 10 | 288×512 | 18.45 GiB | 0.96 / 0.97 秒 |
| FP8，512 | 10 | 384×688 | 20.96 GiB | 1.72 / 1.73 秒 |
| BF16 与 CPU 卸载，384 | 19 | 288×512 | 7.28 GiB | 15.27 / 15.35 秒 |

两次 FP8 运行均命中量化缓存。每次 CPU 条件编码耗时 274–276 秒。使用默认的 19 帧注意力窗口和合成条件输入时，384 预设的最后三个正文块各耗时 46–82 秒。512 预设在单个正文块耗时 272 秒后停止测试。

## BF16 主干与 CPU 卸载

使用官方 BF16 权重可以保持主干的原始权重精度。沿用快速开始下载的条件编码器，再单独下载 BF16 主干。BF16 主干权重约占 35.8 GiB 磁盘空间。官方 Avatar Refiner 使用 INT8 权重。[Vidu-S3 模型仓库](https://huggingface.co/GensPI/Vidu-S3)

```bash
"$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" \
  --precision bf16 --transformers-only --skip-refiner
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration 9 \
  --quant-backend bf16 --bf16-offload --skip-refiner \
  --out-dir "$VIDU_S3_ROOT/outputs/bf16-384"
```

`--bf16-offload` 将嵌入层、归一化层和输出层保留在 GPU 上，并通过独立的 CUDA 流预取下一个块的线性层权重。条件计算和去噪时，线性层权重均通过 PCIe 传输。块卸载使用 eager 执行。如果 BF16 权重存放在其他位置，可用 `--backbone-dir` 指定目录。

如需搭配 Avatar Refiner，下载默认 INT8 Refiner，运行时去掉 `--skip-refiner`。RTX 4090 实测生成了 576×1024 的 MP4，Refiner 阶段的已分配显存峰值为 12.76 GiB。如果已有本地 BF16 Refiner 权重，可传入 `--refiner-quant-backend bf16 --refiner-dir PATH`。

## RTX 5090 官方样例基准

以下数据均基于上游仓库自带官方样例（`assets/avatar_example_image.png`、`assets/avatar_example_audio.wav`、`assets/avatar_example_prompt.json`），统一评测 **9.0 秒**（24 fps 共 217 帧、18 个正文块）、种子 `0`、默认 Euler 时间步（`0, 0.75, 0.953125, 1`）、eager 主干；硬件为单张 **NVIDIA GeForce RTX 5090（32 GB）**，PyTorch `2.11.0+cu130`，上游提交 `8bbc0e7fa769`。24 fps 下每个 12 帧正文块的实时预算为 **500 ms**。

![RTX 5090 官方样例四路对比图](assets/comparison_grid.jpg)

> 完整 9 秒四路同屏对比视频（含同步音频）：[`assets/official_comparison_4way.mp4`](assets/official_comparison_4way.mp4)

### 延迟与显存对比（每 12 帧正文块，实时红线 = 500 ms）

| 配置 | 输出分辨率 | 主干 p50 / p95（已分配显存） | 第二阶段 p50 / p95（已分配显存） | 实时性评估 |
| --- | :---: | :---: | :---: | :--- |
| **INT8 原版基线**（`res=512`，INT8 Mini + INT8 Refiner） | `768×1376` | `704.2 / 1346.9 ms`（`25.39 GiB`） | Refiner `928.2 / 935.4` + VAE `261.3` + 反馈 `47.3` = `1268.1 / 1275.0 ms`（`14.97 GiB`） | 单张 5090 仅适合离线 |
| **NVFP4 满血画质**（`res=512`，NVFP4 Mini + NVFP4 Refiner） | `768×1376` | **`564.1 / 590.4 ms`**（**`19.63 GiB`**） | Refiner **`723.9 / 730.5`** + VAE `261.3` + 反馈 `47.3` = **`1068.2 / 1074.7 ms`**（**`10.59 GiB`**） | Mini 显存 **−5.76 GiB**、Refiner **−4.38 GiB**，主干 p95 提速 **2.28×** |
| **NVFP4 384 + 官方 Refiner**（2× 5090 实时甜点） | `576×1024` | **`300.5 / 312.8 ms`**（**`15.44 GiB`**） | Refiner **`357.5 / 367.1`** + VAE `144.3` + 反馈 `28.4` = `533.2 / 550.3 ms`（**`8.38 GiB`**） | **满足 2× 5090 实时预算**：卡 0 主干+VAE `444.8 ms` p50（`457.3` p95）< 500 ms；卡 1 Refiner+反馈 `385.9 ms` p50（`395.6` p95）< 500 ms *（单卡分段实测，跨卡队列交接开销待双卡机实测）* |
| **NVFP4 384 + `animevideov3` 2×**（1× 5090 实时） | `576×1024` | 主干+VAE：**`334.6 / 346.8 ms`**（`15.44 GiB`） | `animevideov3` FP16 2×：**`23.49 / 23.52 ms`**（`507 MiB`，`89.5 fps`） | **单张 RTX 5090 稳跑实时**（计算合计 ~`358.1 ms` p50 / ~`370.3 ms` p95 < 500 ms） |

### 本地 NVFP4 Safetensors 缓存实测（冷转换 vs 热加载）

| 模型 | 缓存体积 | 冷加载 + 转换 | 首次写缓存 | 热加载命中（`cache_hit=true`，`convert_ms=0`） |
| --- | :---: | :---: | :---: | :---: |
| **Avatar Mini 主干**（`nvfp4`） | `9.7 GiB` | `0.30 s` + `55.77 s` | `53.69 s` | **`2.46 s`**（OS 页缓存命中）/ `38.51 s`（云盘冷读） |
| **Avatar Refiner**（`nvfp4`） | `5.2 GiB` | `1.69 s` + `47.18 s` | `28.50 s` | **`0.69 – 0.75 s`** |

RTX 5090 上全部 **32/32 项单元测试**（28 项 CPU 单测 + 4 项 SM120 原生 CUDA 算子/缓存/图重放测试）全部通过。`benchmark.json` 记录上游版本、框架版本、时间步、两个模型的后端和分阶段用时。`stages.backbone` 和 `stages.full`（Refiner）均记录 `cache_hit`、`cache_saved`、`cache_path`、`load_ms`、`convert_ms` 和 `cache_save_ms`。报告分别给出同一块串行处理的时间，以及包括整段渲染与封装的总耗时。启用 CUDA Graph 时，主干稳态样本只统计捕获后的重放。

## 部署方案

### 单卡 384，轻量 2× 实时方案

使用第四步生成的 Mini + LightVAE 视频，在相同帧上测量 FP16 超分。AnimeVideo-v3 先按原生 4× 放大，再用面积插值缩至 2×。`x2plus` 原生放大 2×。首次使用相应网络时，从原始发布页获取权重并保存到 `$VIDU_S3_ROOT/models/upscalers`，可通过 `--weights-dir` 修改。双三次插值无需权重。[Real-ESRGAN 发布页](https://github.com/xinntao/Real-ESRGAN/releases)

```bash
"$PY" scripts/upscale_2x_benchmark.py \
  --input "$VIDU_S3_ROOT/outputs/warm/avatar_mini_no_refiner.mp4" \
  --output "$VIDU_S3_ROOT/outputs/warm/anime_2x.mp4" \
  --model animevideov3 --fp16 --batch-size 12 \
  --report "$VIDU_S3_ROOT/outputs/warm/anime_2x.json"
```

接入流式服务时，在 LightVAE 解码每个块后做超分。将主干、解码、超分和传输的合计耗时与 500 ms 比较。文件基准单独报告模型的每块耗时和处理整个文件的吞吐率。

### 双卡，Mini + 官方 NVFP4 Refiner 实时方案

先用 `"$PY" scripts/download_avatar_mini.py` 补齐 Refiner。在流式宿主中为两张 5090 分别建立单卡推理工作线程。两个加载器可指向同一缓存目录。

```python
from scripts.run_avatar_mini import make_vae
from vidu_s3_nvfp4.models import BACKBONE, DEFAULT_WORKSPACE, REFINER
from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone, load_or_convert_refiner

models = DEFAULT_WORKSPACE / "models"
options = dict(backend="nvfp4", cache_dir=DEFAULT_WORKSPACE / "quant_cache", save_cache=True)
mini, mini_info = load_or_convert_backbone(models / BACKBONE, device="cuda:0", **options)
preview_vae = make_vae(models, device="cuda:0", light=True)
refiner, refiner_info = load_or_convert_refiner(models / REFINER, device="cuda:1", **options)
feedback_vae = make_vae(models, device="cuda:1", light=True, feedback=True)
```

| 工作设备 | 每个块的处理 |
| --- | --- |
| GPU 0 | 常驻 Mini 和预览用 LightVAE。用源图预填充，随后每个正文块生成三个低分辨率潜帧。将潜帧窗口和对齐的 DAC 条件送入 GPU 1 的队列。 |
| GPU 1 | 常驻 NVFP4 Refiner 和支持反馈编码的 LightVAE。首次将首个潜帧与第一个正文窗口拼接，并使用高分辨率源图参考。解码精修窗口后，将末帧编码为下一窗口的参考。 |

保持同一会话的窗口顺序并递增 `latent_start`。以运行器的 DAC 排列为例，第 `i` 个正文窗口从 `8 + 25*i` 开始取 25 项。通过有界队列让 GPU 0 生成下一块的同时，GPU 1 处理上一块。评估实时性时，在输出端测量包含跨卡传输的实际块间隔。此方案用于流式宿主集成，命令行运行器提供单卡分阶段基准。

### 单卡 512，高质量离线渲染

下载 Refiner 后将两个模型都设为 NVFP4。主干释放后才加载 Refiner 和反馈 VAE。`--no-also-no-refiner` 只导出精修版 MP4。

```bash
"$PY" scripts/download_avatar_mini.py
"$PY" scripts/run_avatar_mini.py --resolution 512 --duration 30 --seed 0 \
  --quant-backend nvfp4 --refiner-quant-backend nvfp4 --quant-cache-dir "$CACHE" \
  --no-also-no-refiner --out-dir "$VIDU_S3_ROOT/outputs/refined"
```

## 缓存与推理细节

- **缓存标识。** 模型种类、任务、后端、源指纹、Euler 时间步和构造参数共同决定缓存文件名。构造参数包括 `i0_renoise_t`、`sink_frame_num`、`kv_cache_max_frames` 和 `sink_clean`。每组缓存的文件名以 `<kind>_<task>_<backend>_<key>` 开头，key 取 SHA-256 的前 16 个十六进制字符。源指纹覆盖模型配置、可选的导出清单和分片索引。单文件权重使用 safetensors 文件头和大小。若手动更改权重内容且这些描述信息完全相同，请用 `--no-load-quant-cache` 强制重建。
- **恢复。** 命中时运行上游构造函数创建 meta 骨架，跳过权重读取、AdaLN 预计算和提前搬卡。Safetensors 将张量直接加载到目标设备。打包的 FP4 与 E4M3 以原始字节无损保存。JSON 元数据用于恢复共享张量，以及常规 state dict 中缺失的非持久化 AdaLN 调制张量和最终尺度。冷写入时原子替换文件，读取时验证元数据。本地文件标识发生变化时重新检查数据摘要。
- **开关。** `--quant-cache-dir` 同时启用 NVFP4 与 FP8 缓存读写。`--no-save-quant-cache` 允许读取现有缓存，未命中时仅在本次进程中转换。INT8 使用原始加载器。`--check-only` 在上游环境中用 CPU 检查本地输入、索引和分片文件头。`--reference-timeline` 接受 JSON 数组，各项按正文时间 `start`（秒）升序排列，每项最多三个图像路径，路径相对于时间线文件。
- **CUDA Graph。** `--cuda-graph` 可捕获主干 KV 缓存填满后的 Euler 循环。静态 KV 输入和图内存池会占用显存，多参考图变化还可能触发重新捕获。32 GB 显卡建议先保留默认 eager 基线，比较时同时记录捕获、重放次数和保留显存。
- **精度。** 上游 INT8 使用分组整数权重及激活尺度。上游 W4A8 将 4 位有符号整数权重解包后做 INT8 点积。NVFP4 采用 E2M1 浮点数，每 16 个元素共用一个 E4M3 尺度，尺度采用硬件要求的布局。从 Mini 或 Refiner 的 INT8 导出转换后，舍入行为、访存量和执行的 Blackwell 指令都会变化。画质和延迟应分别实测。[上游量化层](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/engine/transformer/modules/quantized.py)

CPU 验证可在独立的 Python ≥3.11 环境中安装本项目的 `test` 可选依赖，并将 `VIDU_ROOT` 指向上游源码目录。运行 `python -m unittest discover -s tests -v`。原生 CUDA 测试还需要 SM120 显卡和上游注意力算子的 wheel。

## 代码与模型许可

本仓库仅分发集成代码，采用 **MIT License**。模型权重、转换缓存和样例媒体均由用户另行取得或在本地生成。示例文件由上游仓库提供。[MIT License](LICENSE)

Vidu 权重直接从 GensPI 下载，适用 **Vidu S3 Community Model License Agreement**。在欧盟、英国、美国或韩国使用须另行获得书面授权。被许可方及其关联方来自协议所涵盖产品或服务的年度总收入超过 **100 万美元**时，须主动通知许可方，并在继续商业使用前取得单独书面授权。收入计算口径及其他条件请查阅协议原文。[GensPI/Vidu-S3 权重](https://huggingface.co/GensPI/Vidu-S3) · [Vidu 模型协议](https://huggingface.co/GensPI/Vidu-S3/blob/main/LICENSE)

T5Gemma 编码器由 Google 官方模型仓库提供，适用 **Gemma Terms of Use**。Wan VAE、wav2vec 条件编码器及可选的 Real-ESRGAN 权重分别遵循各自的上游条款。[Google T5Gemma 权重](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
