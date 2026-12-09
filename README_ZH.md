[English](README.md) | [中文](README_ZH.md)

# 单张 RTX 5090 运行 Vidu S3 Avatar Mini 与 Editing Mini

用**一张 32 GB RTX 5090** 替代官方多卡依赖：单个普通 Python 进程（无需 `torchrun` 和 NCCL）即可完整运行 **Vidu S3 Avatar Mini** 与 **Editing Mini**（均支持官方 Refiner），单卡即可实现 **Avatar 384 轻量 2× 实时流式**（~`358 ms` < 500 ms）与 **Editing 384 超实时**（**`44.92 fps`**）。所有运行器均以 `parallel=False` 在指定单卡上构建上游 WVAE。[Vidu-S3 上游仓库](https://github.com/shengshu-ai/Vidu-S3) · [WVAE 问题草案](docs/UPSTREAM_WVAE_ISSUE.md)

**仅分发代码，采用 MIT 许可证。** 权重由用户直接从发布方下载。Vidu 的地域、商业收入条款和 Google 的 Gemma 条款分别适用于对应模型。输出 MP4 及对比图均保留上游水印。[代码许可证](LICENSE) · [模型许可说明](#代码与模型许可)

- **Blackwell SM120 原生 NVFP4。** 使用 PyTorch `torch.nn.functional.scaled_mm` 计算打包的 E2M1 权重和激活。融合 Triton 核通过内联 PTX `cvt.rn.satfinite.e2m1x2.f32` 将两个值打包为一个字节，同时按 `SWIZZLE_32_4_4` 布局写入 E4M3 块尺度。主干和 Refiner 也可分别选择逐行 FP8 后端。[PyTorch scaled_mm](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_mm.html)
- **单张 RTX 5090 同时覆盖 Avatar Mini 与 Editing Mini。** 单卡跑 Avatar Mini `res=512` 显存直降 **5.76 GiB**（Refiner 降 **4.38 GiB**）、主干 p95 提速 **2.28×**；单卡跑 Editing Mini 提速 **24–25%**、显存节省 **3.57 GiB / 2.20 GiB**，`res=512` 达 **`20.65 fps`**，`res=384` 达 **`44.92 fps`**。
- **无需额外下载量化权重。** 首次在本地转换官方分组 INT8 权重，后续通过无 pickle 的 safetensors 与 JSON 边车直接恢复到目标 GPU（Avatar Mini `9.7 GiB`、Avatar Refiner `5.2 GiB`、Editing Mini `7.2 GiB`、Editing Refiner `2.7 GiB`），热加载 **`0.7–2.5 秒`**，`convert_ms = 0`。
- **仅下载 T5Gemma 编码器所需分片。** 下载器根据官方索引跳过五个仅含解码器的分片，节省 **20.66 GiB**，并逐文件按官方校验值校验。
- **可选双卡进阶方案（官方 Refiner 真 24 fps 实时）。** 若希望同时兼得**官方 Refiner 画质**与**持续 24 fps 实时输出**，无需官方的 4–8 卡集群，可选双卡流水线脚本（`run_avatar_2gpu_pipeline.py`）在 2× RTX 5090 上实测可达 **`25.96 fps`**（`p95 = 477.1 ms ≤ 500 ms`）。

## 四步快速开始（单张 RTX 5090）

在本仓库根目录执行以下命令。GPU 环境需要 Linux x86-64、RTX 5090、支持 CUDA 13 的驱动，以及 `PATH` 中的 `uv` 或 `conda`。上游 GPU wheel 对应 CPython 3.14 与 PyTorch `2.11.0+cu130`。CPU 编码、权重转换需要主机内存，磁盘须能容纳原始权重、转换缓存及替换缓存时的临时文件。[上游环境依赖](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/requirements.txt) · [GPU 计算能力表](https://developer.nvidia.com/cuda/gpus)

1. **创建工作区和运行环境。** 脚本安装上游依赖，并以可编辑模式安装本包。

   ```bash
   export VIDU_S3_ROOT="${VIDU_S3_ROOT:-$PWD/vidu-s3-workspace}"
   bash scripts/setup_env.sh
   PY="$VIDU_S3_ROOT/venv/bin/python"
   CACHE="$VIDU_S3_ROOT/quant_cache"
   ```

2. **下载 Mini（及可选 Editing Mini）和条件编码器。** 默认源为 Hugging Face，先在 Google 模型页接受条款，再用 `hf auth login` 登录或设置 `HF_TOKEN`。**中国大陆可使用 ModelScope 镜像**，在命令末尾添加 `--source modelscope`（模型许可同样适用）。去掉 `--skip-refiner` 同时下载 Refiner；追加 `--include-editing` 同时下载 Editing Mini 与 Editing Refiner。[Google T5Gemma 访问页面](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)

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

## 单张 RTX 5090 官方样例基准

以下数据均在**单张 NVIDIA GeForce RTX 5090（32 GB）**上使用上游官方样例实测，PyTorch `2.11.0+cu130`，种子 `0`，上游提交 `8bbc0e7fa769`。

### 1. 单卡 Avatar Mini（9.0 秒，24 fps，每 12 帧正文块实时红线 = 500 ms）

![RTX 5090 官方样例四路对比图](assets/comparison_grid.jpg)

> 完整 9 秒四路同屏对比视频（含同步音频并完整保留上游水印）：[`assets/official_comparison_4way.mp4`](assets/official_comparison_4way.mp4)

| 配置（单张 RTX 5090） | 输出分辨率 | 主干 p50 / p95（已分配显存） | 第二阶段 p50 / p95（已分配显存） | 实时性评估 |
| --- | :---: | :---: | :---: | :--- |
| **INT8 原版基线**（`res=512`，INT8 Mini + INT8 Refiner） | `768×1376` | `704.2 / 1346.9 ms`（`25.39 GiB`） | Refiner `928.2 / 935.4` + VAE `261.3` + 反馈 `47.3` = `1268.1 / 1275.0 ms`（`14.97 GiB`） | 单张 5090 仅适合离线 |
| **NVFP4 满血画质**（`res=512`，NVFP4 Mini + NVFP4 Refiner） | `768×1376` | **`564.1 / 590.4 ms`**（**`19.63 GiB`**） | Refiner **`723.9 / 730.5`** + VAE `261.3` + 反馈 `47.3` = **`1068.2 / 1074.7 ms`**（**`10.59 GiB`**） | Mini 显存 **−5.76 GiB**、Refiner **−4.38 GiB**，主干 p95 提速 **2.28×** |
| **NVFP4 384 + 官方 Refiner** | `576×1024` | **`300.5 / 312.8 ms`**（**`15.44 GiB`**） | Refiner **`357.5 / 367.1`** + VAE `144.3` + 反馈 `28.4` = `533.2 / 550.3 ms`（**`8.38 GiB`**） | 单卡分段实测（可选双卡流水可达 **`25.96 fps`**，见下文） |
| **NVFP4 384 + `animevideov3` 2×**（1× 5090 实时） | `576×1024` | 主干+VAE：**`334.6 / 346.8 ms`**（`15.44 GiB`） | `animevideov3` FP16 2×：**`23.49 / 23.52 ms`**（`507 MiB`，`89.5 fps`） | **单张 RTX 5090 稳跑实时**（计算合计 ~`358.1 ms` p50 / ~`370.3 ms` p95 < 500 ms） |

### 2. 单卡 Editing Mini + Editing Refiner（4.0 秒，24 fps，每 4 帧块实时红线 = 166.67 ms）

使用 `scripts/run_editing_mini.py` 评测上游 4 秒视频编辑官方样例（`assets/editing_example_source.mp4` + 角色与背景参考图，24 fps 共 96 帧）。

![RTX 5090 Editing Mini 四路对比图](assets/editing_comparison_grid.jpg)

> 完整 4 秒四路同屏对比视频（完整保留上游水印）：[`assets/editing_comparison_4way.mp4`](assets/editing_comparison_4way.mp4)

| 配置（单张 RTX 5090） | 输出分辨率（无精修 / 精修） | 主干 p50 / p95 | Refiner / LightVAE / 反馈 p50 | 无精修稳态（有效帧率） | 精修稳态（有效帧率） | 显存峰值（主干 / 精修） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **INT8 原版基线（`res=512`）** | `416×624` / `832×1248` | `224.9 / 225.3 ms` | `384.0 / 85.8 / 23.2 ms` | `248.0 / 248.6 ms`（`16.15 fps`） | `748.7 / 752.7 ms`（`5.34 fps`） | `19.50 / 10.08 GiB` |
| **NVFP4 热加载（`res=512`）** | `416×624` / `832×1248` | **`168.6 / 177.3 ms`** | **`292.1 / 85.6 / 23.2 ms`** | **`192.8 / 201.4 ms`（`20.65 fps`）** | **`575.6 / 598.6 ms`（`6.90 fps`）** | **`15.93 / 7.88 GiB`** |
| **NVFP4 热加载（`res=384`）** | `304×464` / `608×928` | **`72.7 / 81.9 ms`** | **`135.7 / 47.0 / 12.7 ms`** | **`87.5 / 96.6 ms`（`44.92 fps`，实时）** | **`274.1 / 281.0 ms`（`14.57 fps`）** | **`12.20 / 5.68 GiB`** |

> 在 `res=512` 下，NVFP4 使 Editing Mini 主干提速 **1.33×**（−25%）、Refiner 提速 **1.31×**（−24%），显存分别节省 **3.57 GiB / 2.20 GiB**，且画质与 INT8 肉眼几乎无差别；在 `res=384` 下单卡无精修即可跑到 **`44.92 fps`**（接近 2 倍实时）。

### 3. 本地 NVFP4 Safetensors 缓存实测（冷转换 vs 热加载）

| 模型（`nvfp4`） | 缓存体积 | 冷加载 + 转换 | 首次写缓存 | 热加载命中（`cache_hit=true`，`convert_ms=0`） |
| --- | :---: | :---: | :---: | :---: |
| **Avatar Mini 主干** | `9.7 GiB` | `0.30 s` + `55.77 s` | `53.69 s` | **`2.17 – 2.47 s`**（OS 页缓存命中） |
| **Avatar Refiner** | `5.2 GiB` | `1.69 s` + `47.18 s` | `28.50 s` | **`0.69 – 1.43 s`** |
| **Editing Mini 主干** | `7.2 GiB` | `0.29 s` + `37.00 s` | `21.37 s` | **`2.12 – 2.28 s`** |
| **Editing Refiner** | `2.7 GiB` | `0.18 s` + `20.81 s` | `5.74 s` | **`0.98 – 0.99 s`** |

## 部署方案

### 1. 单卡 RTX 5090 · 384 · 轻量 2× Avatar 实时方案

使用第四步生成的 Mini + LightVAE 视频（`334.6 ms` p50），在相同帧上测量 FP16 超分（`23.49 ms` p50 → 计算合计 ~`358.1 ms`，单张 RTX 5090 稳跑 24 fps / 500 ms 实时红线）。AnimeVideo-v3 先按原生 4× 放大再用面积插值缩至 2×；`x2plus` 原生放大 2×。首次使用相应网络时，从原始发布页获取权重并保存到 `$VIDU_S3_ROOT/models/upscalers`（可通过 `--weights-dir` 修改），双三次插值无需权重。[Real-ESRGAN 发布页](https://github.com/xinntao/Real-ESRGAN/releases)

```bash
"$PY" scripts/upscale_2x_benchmark.py \
  --input "$VIDU_S3_ROOT/outputs/warm/avatar_mini_no_refiner.mp4" \
  --output "$VIDU_S3_ROOT/outputs/warm/anime_2x.mp4" \
  --model animevideov3 --fp16 --batch-size 12 \
  --report "$VIDU_S3_ROOT/outputs/warm/anime_2x.json"
```

接入流式服务时，在 LightVAE 解码每个块后做超分，并在最终编码时保留水印。将主干、解码、超分和传输的合计耗时与 `500 ms` 比较。文件基准单独报告模型的每块耗时和处理整个文件的吞吐率。

### 2. 单卡 RTX 5090 · 512 · 高质量离线 Avatar 渲染

下载 Refiner 后将两个模型都设为 NVFP4（Mini `19.63 GiB` / Refiner `10.59 GiB`）。主干释放后才加载 Refiner 和反馈 VAE。`--no-also-no-refiner` 只导出精修版 MP4。

```bash
"$PY" scripts/download_avatar_mini.py
"$PY" scripts/run_avatar_mini.py --resolution 512 --duration 30 --seed 0 \
  --quant-backend nvfp4 --refiner-quant-backend nvfp4 --quant-cache-dir "$CACHE" \
  --no-also-no-refiner --out-dir "$VIDU_S3_ROOT/outputs/refined"
```

### 3. 单卡 RTX 5090 · Editing Mini + Refiner（NVFP4）

```bash
"$PY" scripts/download_avatar_mini.py --include-editing
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_editing_mini.py \
  --resolution 384 --quant-backend nvfp4 --refiner-quant-backend nvfp4 \
  --quant-cache-dir "$CACHE" --out-dir "$VIDU_S3_ROOT/outputs/editing"
```

默认示例使用主体和背景两张参考图。自定义视频可按顺序传入最多两个 `--reference-image`；传入 `--no-default-references` 可仅用文本指导编辑（此时主干使用源视频首潜帧作为参考）。默认四秒示例在 24 fps 下读取 96 帧，VAE 补齐到 97 帧以满足 `1+4N` 因果网格，输出的无音轨 MP4 仍保留 96 帧。

`benchmark.json` 按输出分别汇总主干和解码/精修的串行耗时，稳态 p50/p95 与有效帧率统计上游 Editing 图重放中的完整四帧正文块（每块实时预算 `166.67 ms`）。

### 4. 可选进阶 · 双卡 RTX 5090 · Avatar + 官方 Refiner 实时流式方案（`25.96 fps`）

如果希望在无需官方 4–8 卡集群的前提下同时获得**官方 Refiner 画质 + 持续 24 fps 实时输出**，`run_avatar_2gpu_pipeline.py` 可将 NVFP4 主干放在 GPU 0，将官方 Refiner、`torch.compile` LightVAE 解码、末帧反馈编码及 GPU 侧 `uint8` 打包放在 GPU 1 重叠流水执行。

```bash
"$PY" scripts/download_avatar_mini.py
CUDA_VISIBLE_DEVICES=0,1 "$PY" scripts/run_avatar_2gpu_pipeline.py \
  --quant-cache-dir "$CACHE" --compile-vae default \
  --out-dir "$VIDU_S3_ROOT/outputs/avatar-2gpu"
```

`benchmark_2gpu.json` 中的 `time_to_first_chunk_ms` 从条件编码、模型加载和流初始化完成后起算（开启 `--compile-vae default` 时包含窗口 0 的一次性编译）；`output_interval_ms` 统计窗口 2 至倒数第二个窗口的完成间隔，`sustained_fps` 用这些窗口的总帧数除以总间隔。

单帧 Conv2d 和 cuDNN 自动选优默认开启（`--single-frame-conv2d`、`--cudnn-benchmark`）。若将 Refiner 集成到长驻在线服务并在会话间动态切换参考图长宽比，请关闭 `cudnn.benchmark`（`--no-cudnn-benchmark`）并在新几何尺寸重捕获前调用 `clear_cuda_graphs()`。

## 可选进阶：双卡实时流水线 & 多卡参考对比

使用 `scripts/run_avatar_2gpu_pipeline.py` 实测（`res=384`，`576×1024`，官方 9 秒样例，每 12 帧正文块预算 500 ms）。`--compile-vae default` 配合 `torch._dynamo.config.cache_size_limit >= 64` 可将 LightVAE 解码耗时压低 **42%**（`145.4 ms → 83.8 ms`），使双卡稳定跑进 24 fps 红线。

| 方案（`res=384`，`576×1024`，NVFP4） | Refiner / LightVAE / 反馈 p50 | GPU 1 计算 p50 / p95 | 帧块输出间隔 p50 / p95 | 持续帧率 | 流水显存（GPU0 / GPU1） | 过 24fps 红线（p95 ≤ 500 ms） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 纯基线（`--no-single-frame-conv2d --no-cudnn-benchmark`） | `360.2 / 145.4 / 28.8 ms` | `534.4 / 535.5 ms` | `536.0 / 537.0 ms` | `22.41 fps` | `15.44 / 8.38 GiB` | 否 |
| Eager 优化（`--single-frame-conv2d --cudnn-benchmark`） | `360.2 / 137.1 / 12.1 ms` | `509.3 / 510.4 ms` | `510.8 / 511.9 ms` | `23.51 fps` | `15.44 / 13.89 GiB` | 否 |
| **推荐方案（`+ --compile-vae default`）** | **`360.4 / 83.8 / 12.4 ms`** | **`456.6 / 460.1 ms`** | **`458.9 / 477.1 ms`** | **`25.96 fps`** | **`15.44 / 13.89 GiB`** | **是** |
| `+ --compile-vae default --cuda-graph` | `360.8 / 83.9 / 12.4 ms` | `457.1 / 459.0 ms` | `458.9 / 1710.8 ms` | `18.83 fps` | `19.90 / 13.89 GiB` | 否（捕获停顿） |

> **实测避坑：** 请勿在多线程双卡下使用 `--compile-vae reduce-overhead`（PyTorch `cudagraph_trees` 在多流多线程下不安全，可能触发段错误），也不建议叠加主干 `--cuda-graph`（KV 填满与提示词切换时的重捕获停顿会拉高 p95 至 `1710.8 ms` 并多占 `4.5 GiB` 显存）。

<details>
<summary><strong>展开查看：4× RTX 5090 双路并发、官方 CP=4 对比与 Avatar Pro 133B 视觉参照</strong></summary>

为了验证轻量化 NVFP4 流水线相对官方多卡分布式方案在消费级 PCIe 5090（无 NVLink）上的实际优势，我们在 4× RTX 5090 上补充了三组对照实测：

1. **4× RTX 5090 双路并发（`res=384`）**：在 GPU 0–1 和 GPU 2–3 同时启动两路独立流水线，实测分别为 **`26.16 fps`**（`458.5 / 460.3 ms`）与 **`26.10 fps`**（`452.5 / 491.3 ms`），合计 **`52.26 fps`** 且零竞争。
2. **`res=512`（`768×1376`）对比：2× 5090 NVFP4 流水线 vs 官方 4× 5090 INT8 CP=4 vs Avatar Pro 133B W4A8**：

![Avatar Pro 133B vs Avatar Mini INT8 vs Avatar Mini NVFP4 视觉对比](assets/pro_vs_mini_comparison.jpg)

| 模型与并行方式（`res=512`，`768×1376`，9 秒） | 硬件 | 主干 + Refiner/VAE/反馈耗时 | 单卡已分配显存峰值 | 实测结论 |
| --- | :---: | :---: | :---: | :--- |
| **Avatar Mini NVFP4 流水线**（`--compile-vae default`） | **2× RTX 5090** | 稳态 `909.6 / 994.4 ms` / 12 帧块（9 秒稳态合计 ~`19.1 s`） | `19.63 / 19.50 GiB` | 持续 **`12.97 fps`**（比 4 卡 PCIe 官方 CP=4 快约 **3.3×**） |
| **官方 Avatar Mini INT8**（`torchrun`，CP=4） | 4× RTX 5090 | 主干 `36.96 s` + 精修解码 `26.16 s` = `63.12 s`（总耗时 `176.5 s`） | `18.05 GiB`（主干）/ `11.73 GiB`（精修） | 消费级 PCIe 跨 NUMA 通信显著拖慢 CP=4 |
| **官方 Avatar Pro 133B MoE**（W4A8，TP=4） | 4× RTX 5090 | 主干 `55.17 s` + 精修解码 `21.42 s` = `76.60 s`（总耗时 `169.7 s`） | `21.41 GiB`（主干）/ `11.73 GiB`（精修） | 快速挥手手指更锐利，6s 处眼神微表情更灵动；Mini NVFP4 与 Mini INT8 几乎一致 |

</details>

## 缓存与推理细节

- **缓存标识。** 模型种类、任务（`avatar` / `editing`）、后端、源指纹、Euler 时间步和构造参数（`i0_renoise_t`、`sink_frame_num`、`kv_cache_max_frames`、`sink_clean`）共同决定缓存文件名，格式为 `<kind>_<task>_<backend>_<key>`（16 位 SHA-256 前缀）。若手动替换源权重且描述信息不变，请用 `--no-load-quant-cache` 强制重建。
- **恢复。** 命中时运行上游构造函数创建 meta 骨架，跳过权重读取与提前搬卡，由 safetensors 直接加载到目标设备；打包 FP4 与 E4M3 以原始字节无损存储，JSON 边车恢复共享张量及非持久化 AdaLN 调制/最终尺度缓冲区。冷写入采用原子替换。
- **开关。** `--quant-cache-dir` 同时启用 NVFP4 与 FP8 缓存读写；`--no-save-quant-cache` 仅读不写；INT8 使用上游加载器；`--check-only` 在 CPU 上校验本地输入、索引和分片文件头；`--reference-timeline` 支持按正文时间 `start`（秒）升序切换最多三张参考图。
- **CUDA Graph。** `--cuda-graph` 可捕获 Avatar 主干 KV 缓存填满后的 Euler 循环，但静态缓冲会多占约 `4.5 GiB` 显存，且提示词或参考图变化会触发重捕获；双卡实时流式建议保留默认 eager 主干。
- **精度。** 上游 INT8 使用分组整数权重及激活尺度，上游 W4A8 将 4 位有符号整数解包后做 INT8 点积；NVFP4 采用 E2M1 与每 16 元素一个 E4M3 尺度，按 Blackwell 硬件布局执行。[上游量化层](https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/engine/transformer/modules/quantized.py)

验证可在 Python ≥3.11 环境中安装 `test` 可选依赖并将 `VIDU_ROOT` 指向上游源码目录，运行 `python -m unittest discover -s tests -v`。RTX 5090 上全部 **47/47 项单元测试**（含 SM120 原生 NVFP4/FP8 CUDA 核、Editing 图重放与双卡跨设备交接测试）均已通过。原生 CUDA 测试需要 SM120 显卡和上游注意力算子 wheel。

## 代码与模型许可

本仓库仅分发集成代码，采用 **MIT License**。模型权重、转换缓存和样例媒体均由用户另行取得或在本地生成。示例文件由上游仓库提供。输出编码使用上游 `watermark_filter(w)`。[MIT License](LICENSE)

Vidu 权重直接从 GensPI 下载，适用 **Vidu S3 Community Model License Agreement**。在欧盟、英国、美国或韩国使用须另行获得书面授权。被许可方及其关联方来自协议所涵盖产品或服务的年度总收入超过 **100 万美元**时，须主动通知许可方，并在继续商业使用前取得单独书面授权。收入计算口径及其他条件请查阅协议原文。[GensPI/Vidu-S3 权重](https://huggingface.co/GensPI/Vidu-S3) · [Vidu 模型协议](https://huggingface.co/GensPI/Vidu-S3/blob/main/LICENSE)

T5Gemma 编码器由 Google 官方模型仓库提供，适用 **Gemma Terms of Use**。Wan VAE、wav2vec 条件编码器及可选的 Real-ESRGAN 权重分别遵循各自的上游条款。[Google T5Gemma 权重](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) · [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
