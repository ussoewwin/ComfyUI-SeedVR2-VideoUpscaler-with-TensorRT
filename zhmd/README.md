# ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT

<table align="center">
  <tr>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="../README.md"><font color="#4b5563"><b>EN</b></font></a></td>
    <td align="center" bgcolor="#d4465e" width="88" height="36"><font color="#ffffff"><b>中文</b></font></td>
  </tr>
</table>

[![View Code](https://img.shields.io/badge/📂_View_Code-GitHub-181717?style=for-the-badge&logo=github)](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)

[SeedVR2](https://github.com/ByteDance-Seed/SeedVR) 的 ComfyUI 官方发布版本，支持高质量视频和图像放大。

本仓库是官方仓库（[https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)）的 Fork，基于 Apache 2.0 许可证创建。独立实现了 ConvRot INT8、ConvRot W4A8 与 NVFP4 量化模型支持，以及显存（VRAM）节省功能。

本 Fork 不支持 FP8 或 GGUF DiT 检查点。FP16 DiT 检查点仅可通过 DisTorch2 加载器加载；标准 DiT 加载器仅接受 ConvRot INT8、NVFP4 与 W4A8 量化包。FP16 VAE 仍受支持。

本 Fork 的节点 ID 与 socket 类型使用 `SeedVR2TRT` 命名空间，因此上游 SeedVR2 节点包可以在同一 ComfyUI 中共存。使用旧 Fork ID 的工作流需要迁移到新的 `SeedVR2TRT...` ID。

![SeedVR2 标志](../docs/logo.png)

## 工作流与节点示例

### 完整工作流概览（TensorRT VAE 与量化模型）

- 工作流 JSON（TensorRT VAE + DisTorch2 / 量化 DiT）：[`example_workflows/SeedVR2_tensorrt.json`](../example_workflows/SeedVR2_tensorrt.json)
- 工作流 JSON（传统 DiT 加载器，不使用 DisTorch2 加载器 / W4A8 与原生算子）：[`example_workflows/SeedVR2_tensorrt_legacy.json`](../example_workflows/SeedVR2_tensorrt_legacy.json)

![Usage Example - Full Workflow](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/usage_01.png)

### TensorRT VAE 编码器与解码器节点

> [!WARNING]
> **每次更换 TensorRT RTX 版本，已构建的引擎全部失效，必须重新构建。**
> TensorRT 会把 `.rtxplan` 与其构建时的运行时版本绑定，旧版 `tensorrt-rtx` 构建的引擎无法被新版本加载。没有任何自动重建，加载失败时也不会回退到普通 VAE。
> - 任何 `tensorrt-rtx` 变更之后（手动升级，或被其他节点包改动），用 `SeedVR2 TRT Build TensorRT VAE Engines` 节点或 `scripts/prepare_tensorrt.py` 重新构建全部引擎，然后重启 ComfyUI。
> - 未重建时的症状：`Could not deserialize TensorRT encoder/decoder: ... .rtxplan`，现在会附带 `validity: INVALID (VERSION_MISMATCH)` 与拒绝该引擎的运行时版本。
> - 跨 TensorRT RTX 升级沿用旧引擎，属于不受支持的配置。

![Usage Example - TensorRT VAE Encoder & Decoder Nodes](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/usage_02.png)

**`SeedVR2 TRT Load TensorRT VAE Encoder`** 与 **`SeedVR2 TRT Load TensorRT VAE Decoder`** 节点提供两个选择器：**`engine_frames`**（引擎帧长规格；`auto` = 使用可用的最大引擎）与 **`engine_tile`**（空间分块；`auto` / `256` / `512` / `768` / `1024`）。`auto` 按 1024 → 768 → 512 → 256 的顺序选择可用的最大分块引擎（编码器与解码器相同）；选择 `256`、`512`、`768` 或 `1024` 时将严格限定为该分块的引擎——若对应分块的引擎不存在，节点会直接报错，而不会静默回退到其他分块。

### TensorRT VAE 引擎构建节点

- 工作流 JSON：[`example_workflows/Tensor Build.json`](../example_workflows/Tensor%20Build.json)

![TensorRT VAE Engine Builder Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/build.png)

**`SeedVR2 TRT Build TensorRT VAE Engines`** 节点允许用户在 ComfyUI 中直接按需显式构建专用的 TensorRT RTX VAE 引擎（`.rtxplan`）。该节点在后台调用 GPU 追踪（`tools/cloud_export_gpu.py`）与 TensorRT 编译（`tools/cloud_build_engine.py`）。

构建完成的引擎会自动保存至 `tensorrt_backend/artifacts/` 目录中。重启 ComfyUI 后，TensorRT VAE 解码器加载节点的 `engine_frames` 下拉菜单中将自动出现新构建的帧长规格。

`tensorrt-rtx` 版本变更后必须重新构建：引擎无法跨运行时版本通用（见上方警告）。

#### 节点参数与设置详解

- **`model`**：原始 PyTorch VAE 模型权重（例如 `ema_vae_fp16.safetensors`）。
- **`frames`**：引擎目标帧长。自动规范化为所需的 **4n+1** 格式（例如 `5`、`21`、`29`、`61`、`89`、`101`、`185`、`205` 等）。
- **`tile_size`**：空间分块尺寸（`256` 或 `512`）：
  - **`256`**：空间分块较小；编译与运行时显存占用更低。适合在 16GB–24GB 显存显卡上构建长帧序列（60f–185f+）引擎。
  - **`512`**：空间分块更大、细节还原更优，但编译时显存占用较高。编码器与解码器引擎均支持。
- **`kind`**：选择构建的引擎类型：
  - **`both`**：同时构建编码器与解码器引擎。
  - **`decoder`**：仅构建 VAE 解码器引擎（推荐用于 Phase 3 解码加速）。
  - **`encoder`**：仅构建 VAE 编码器引擎。
- **`workspace_gb`**：TensorRT 编译时的最大工作区显存上限（单位：GB，默认 `8.0`–`16.0` GB）。
- **`min_ws`**：启用（`True`）后，通过二分搜索查找可成功构建的最小工作区尺寸，进一步降低运行时显存占用（编译时间略有增加）。
- **`force_rebuild`**：启用（`True`）后，即使引擎文件已存在也会强制重新构建并覆盖。
- **输出（`STRING`）**：输出构建状态、生成引擎文件名、文件大小及总耗时。可连接 `Show Text` 节点实时查看。

#### 使用与构建步骤

1. 在工作流中添加 **`SeedVR2 TRT Build TensorRT VAE Engines`** 节点。
2. 配置所需的帧长（`frames`）、空间尺寸 `tile_size` 以及 `kind`（如 `decoder`）。
3. 点击 **Queue Prompt** 启动构建，系统将在后台自动完成 ONNX 导出与 TensorRT 引擎构建。
4. 构建完成后重启 ComfyUI，**`SeedVR2 TRT Load TensorRT VAE Decoder`** 节点的 `engine_frames` 下拉列表中将显示新构建的帧数，即可开启极速解码。


### SeedVR2 TRT (Down)Load DiT Model（标准 / 传统加载器）节点

![SeedVR2 TRT (Down)Load DiT Model Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/legacy_dit.png)

**`SeedVR2 TRT (Down)Load DiT Model`** 节点是标准 DiT 加载器。它将 DiT 检查点（ConvRot INT8 / NVFP4 / W4A8 量化）加载到计算设备上，并可通过 BlockSwap（`blocks_to_swap` / `swap_io_components`）把部分模型转移到卸载设备，适合低显存系统。其输出类型为 `SEEDVR2_TRT_DIT`。DisTorch2 加载器改为输出 `SEEDVR2_DIT`，本分支 Upscaler 与上游 `SeedVR2 Video Upscaler` 均可接收。

#### 节点参数与设置

- **`model`**：DiT 检查点（如 `seedvr2_7b_convrot_int8.safetensors`）。支持 ConvRot INT8 / NVFP4 / W4A8 量化包。
  - *W4A8 支持说明：* W4A8 检查点（`seedvr2_7b_convrot_w4a8.safetensors`、`seedvr2_7b_sharp_convrot_w4a8.safetensors`）仅在本传统加载器上能以低显存（Low VRAM）模式运行。W4A8 模型仅在此标准 / 传统加载器节点上保证正常运行。
- **`device`**：DiT 推理的计算设备。
- **`blocks_to_swap`**：推理时在设备之间交换的 transformer 块数量（0 = 禁用）。需要设置 `offload_device` 且与 `device` 不同。
- **`swap_io_components`**：将输入/输出嵌入与归一化层卸载到卸载设备。需要设置 `offload_device` 且与 `device` 不同。
- **`offload_device`**：DiT 非活跃处理时的承载设备（`none` / `cpu` / 其他 GPU）。BlockSwap 的前提条件。
- **`cache_model`**：在工作流多次运行之间将 DiT 保留在 `offload_device` 上（需要设置 `offload_device`）。
- **`eject_models`**：加载本 DiT 前卸载其他常驻模型以释放 VRAM（建议开启）。
- **`attention_mode`**：注意力后端（与 DisTorch2 加载器相同）。
- **`torch_compile_args`**：可选的 `torch.compile` 设置，来自 SeedVR2 TRT Torch Compile Settings 节点。
- **`norm_bf16`**：Phase 2 的 RMS/QK norm 精度。关闭 = 传统 fp32 路径（质量优先）。开启 = bf16 norm 路径（节省常驻 VRAM；输出与 fp32 路径不同）。

### SeedVR2 TRT (Down)Load DiT Model with Distorch2 节点

![SeedVR2 TRT (Down)Load DiT Model with Distorch2 节点](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/distorch2.png)

**`SeedVR2 TRT (Down)Load DiT Model with Distorch2`** 节点将整个（量化）DiT 常驻于系统内存，并在去噪时按需流式传输到计算设备，使用内置的 DisTorch2 后端（来自 `ComfyUI-MultiGPU` / `pollockjj`，GPL-3.0）。其输出类型为上游的 `SEEDVR2_DIT`，配置字典既可连接到本分支 **`SeedVR2 TRT Video Upscaler`**，也可连接到上游 **`SeedVR2 Video Upscaler`**。它也是唯一接受 FP16 DiT 检查点的加载器；标准加载器仍限于 ConvRot INT8 / NVFP4 / W4A8。

#### 节点参数与设置

- **`model`**：DiT 检查点（如 `seedvr2_7b_convrot_int8.safetensors`）。支持 ConvRot INT8 / NVFP4 / W4A8 量化包。
  - *W4A8 注意事项：* DisTorch2 的 packed-size 计算已计入 W4A8 的配套 scale 张量。W4A8 在 DisTorch2 下仍可能增加显存开销；运行 W4A8 检查点时，标准 / 传统加载器（**`SeedVR2 TRT (Down)Load DiT Model`**）仍是推荐路径。
- **`device`**：DiT 推理的计算设备。
- **`attention_mode`**：注意力后端（与标准加载器相同）。
- **`distorch2_enabled`**：启用 DisTorch2 放置。关闭时行为等同标准加载器。
- **`virtual_vram_gb`**：在计算设备上为流式传输预留的虚拟 VRAM 预算（GB）。`0` = 整个模型保留在 donor（默认放置）。
- **`donor_device`**：物理承载打包 DiT 权重的设备（通常为 `cpu` = 系统内存）。
- **`expert_mode_allocations`**：高级逐块设备分配字符串，如 `"cpu,cpu,cuda:0"`。留空 = 由 `device` / `virtual_vram_gb` 推导放置。
- **`eject_models`**：放置前卸载其他常驻模型以释放 VRAM（建议开启）。
- **`emb_repeat_nocache`**：禁用 Phase 2 的 `emb_repeat` 缓存。开启则每次重算（节省常驻 VRAM；输出逐位相同）。
- **`norm_bf16`**：Phase 2 的 RMS/QK norm 精度。关闭 = 传统 fp32 路径（质量优先）。开启 = bf16 norm 路径（节省常驻 VRAM；输出与 fp32 路径不同）。

节点会在控制台报告最终放置结果（`[MultiGPU DisTorch V2] ... Final Allocation String` 及逐设备的层分布表）。

### SeedVR2 TRT Video Upscaler 节点

![SeedVR2 TRT Video Upscaler Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/upscaler.png)

**`SeedVR2 TRT Video Upscaler`** 节点是统筹整个放大流水线的核心执行节点，按序串联三个处理阶段：(1) 视频帧预处理与 VAE 潜空间编码，(2) 基于 720P 局部窗口注意力的 DiT 扩散放大，以及 (3) 带有色彩校正与后处理的 VAE 潜空间解码。该节点无缝支持 TensorRT VAE 引擎与 PyTorch VAE 原生模型，以及 DisTorch2 / 标准 DiT 加载器。

#### 节点参数与设置

- **输入 (Inputs)**：
  - **`image`**：作为图像批次输入的视频帧（支持 RGB 或 RGBA）。输出格式与输入一致。
  - **`dit`**：来自任一加载器的 DiT 模型配置（标准加载器为 `SEEDVR2_TRT_DIT`，DisTorch2 加载器或上游加载器为 `SEEDVR2_DIT`）。
  - **`vae_encode`** *(可选)*：TensorRT VAE 编码器配置（`SEEDVR2_TRT_VAE`）。
  - **`vae_decode`** *(可选)*：TensorRT VAE 解码器配置（`SEEDVR2_TRT_VAE`）。

- **参数 (Parameters)**：
  - **`seed`**：用于可复现生成的随机种子（默认：`42`）。支持标准 64 位整数范围。
  - **`resolution`**：目标最短边分辨率（像素，默认：`1080`）。自动保持原始输入宽高比。
  - **`max_resolution`**：任何维度的最大分辨率上限（默认：`0`，无限制）。若缩放后任意边超过该值，两个维度将等比例缩小，防止极端宽高比下显存溢出。
  - **`batch_size`**：每批同时处理的视频帧数（默认：`5`）。必须符合 $4n+1$ 规律（`1, 5, 9, 13, 17, 21, ...`）。较大值可提升时间一致性与处理吞吐量；较小值可显著降低显存峰值。
  - **`uniform_batch_size`**：将最后一批填充补齐至 `batch_size`（默认：`False`）。避免末尾少帧引起的时间一致性伪影。
  - **`color_correction`**：VAE 解码后应用的色彩校正算法，以贴合原始输入色调（默认：`lab`）。可选：`lab`（感知色彩匹配，推荐）、`wavelet`、`wavelet_adaptive`、`hsv`、`adain`、`none`。
  - **`temporal_overlap`**：连续批次间的重叠帧数（默认：`0`）。平滑批次过渡边界，消除接缝伪影（长视频推荐设为 `1–4`）。
  - **`prepend_frames`**：在视频开头前置倒放的帧数（默认：`0`）。有助于减少视频初始位置的伪影；最终输出中会自动裁去该部分。
  - **`input_noise_scale`**：在 VAE 编码前注入到输入图像的微小噪声比例（默认：`0.0`，范围 `0.0–1.0`）。
  - **`latent_noise_scale`**：在扩散去噪过程中注入到潜空间的噪声比例（默认：`0.0`，范围 `0.0–1.0`）。
  - **`offload_device`**：各处理阶段之间暂存中间张量的设备（默认：`cpu`）。可选：`cpu`（系统内存，超长视频推荐，极低显存）、`none`（全部保留在显卡上，速度最快）、`cuda:X`（第二张 GPU）。
  - **`enable_debug`**：在终端打印详细的分阶段显存占用、执行耗时及张量维度信息（默认：`False`）。
  - **`safe_padding`**：针对 DiT 720P 局部窗口注意力的自适应安全填充开关（默认：`False`）。
    - **`False` (默认)**：保持纯净的 16 倍数填充。显存开销完全最小化。适合 1280×720、1920×1080 等标准规整分辨率。
    - **`True`**：在特殊或竖屏宽高比（如 560×938 放大 2 倍）下自适应追加安全边距，彻底消除因 DiT 极小残片窗口（$< 6$ 潜像素）导致的右边缘及右下角高频棋盘格噪点。

    <p align="left">
      <img src="https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/noise.png" width="100" alt="特殊分辨率（如 560x938 2x）下的棋盘格噪点" />
    </p>

  - **`alignment_mode`**：分辨率网格对齐方式选择（默认：`pad (lossless)`）。用于精准控制非标分辨率与任意长宽比在对齐模型空间整倍数网格时的处理机制：
    - **`pad (lossless)`（默认）**：采用黑色（零值）填充（`DivisiblePad`）将图像尺寸扩展至 16 的倍数，在解码后无损裁剪恢复原生目标长宽比与像素规格。
    - **`crop_16`（SeedVR2 原生默认行为）**：采用居中裁剪（`DivisibleCrop(16)`）将非整倍数端数截断至最近的 16 倍数，彻底不引入任何填充区域，从根本上杜绝填充边界在特定长宽比下可能产生的边缘瑕疵。
    - **`crop_32` / `crop_64`**：将端数尺寸居中裁剪至 32 或 64 的整数倍，以适配高阶网格对齐约束。

## 文档

详细说明请参阅官方仓库：

https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler

### 基准测试结果

- [SeedVR2 7B 量化基准测试结果](../benchmark/benchmark%20result.md)

### 本 Fork 技术指南（中文）

> [!NOTE]
> 下列部分指南提及 FP8 或 GGUF DiT 检查点。这些检查点格式不受支持。FP16 DiT 检查点仅可通过 DisTorch2 加载器加载。FP16 VAE 仍受支持。

- [3B INT8 / NVFP4 模型支持](SEEDVR2_3B_INT8_NVFP4_REGISTRY_GUIDE.md)
- [INT8 原生推理](SEEDVR2_INT8_NATIVE_OPS_GUIDE.md)
- [NVFP4 与 torch.compile](SEEDVR2_NVFP4_AND_TORCH_COMPILE_GUIDE.md)
- [速度 / 显存余量](SEEDVR2_SPEED_VRAM_HEADROOM.md)
- [Windows 并行编译修复](SEEDVR2_WINDOWS_PARALLEL_COMPILE_FIX.md)
- [云环境依赖错误](vastai_dependency_guide.md)

## 更新日志

- [changelogzh.md](changelogzh.md)

## 🙏 致谢

本 ComfyUI 实现由 **[NumZ](https://github.com/numz)** 与 **[AInVFX](https://www.youtube.com/@AInVFX)**（Adrien Toupet）协作完成，基于 ByteDance Seed Team 的原始 [SeedVR2](https://github.com/ByteDance-Seed/SeedVR)。

特别感谢社区贡献者 [naxci1](https://github.com/naxci1)、[thehhmdb](https://github.com/thehhmdb)、[s-cerevisiae](https://github.com/s-cerevisiae)、[benjaminherb](https://github.com/benjaminherb)、[cmeka](https://github.com/cmeka)、[FurkanGozukara](https://github.com/FurkanGozukara)、[JohnAlcatraz](https://github.com/JohnAlcatraz)、[lihaoyun6](https://github.com/lihaoyun6)、[Luchuanzhao](https://github.com/Luchuanzhao)、[Luke2642](https://github.com/Luke2642)、[proxyid](https://github.com/proxyid)、[q5sys](https://github.com/q5sys) 以及许多其他人，在官方仓库（[https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)）中的改进、错误修复与测试。

### TensorRT VAE 后端

本仓库中的 TensorRT VAE 编码/解码引擎受到 [VRGDG-SeedVR2-TensorRT-Studio](https://github.com/vrgamegirl19/VRGDG-SeedVR2-TensorRT-Studio)（Apache 2.0）的启发。我曾考虑将 DiT 移植到 TensorRT，但由于困难重重而放弃，转而通过创建支持 ConvRot INT8/NVFP4 量化模型的 ComfyUI 节点来提升性能。不过，将 VAE 编码/解码移植到 TensorRT 的构想正是来自该项目——没有这项工作，这一方案根本不会诞生。向原作者致以诚挚的敬意与感谢。

### DisTorch2 后端

**`SeedVR2 TRT (Down)Load DiT Model with Distorch2`** 节点使用的 DisTorch2 后端，是
[ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)（作者 **pollockjj**，亦以
`comfyui-multigpu` 分发）的逐字副本。被复制的文件位于 `src/distorch2/`
（`distorch_2.py`、`wrappers.py`、`device_utils.py`、`model_management_mgpu.py`），
与上游源码逐字节一致；`src/core/distorch2_placement.py` 是本仓库自有的桥接层，
负责将 SeedVR2 DiT 接入该后端。DisTorch2 实现的所有功劳归于上游作者；
原始项目见 [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)。

## 📜 许可协议

本仓库的代码以 **Apache 2.0** 许可协议发布，详见
[LICENSE](../LICENSE) 文件。

TensorRT VAE 后端受
[VRGDG-SeedVR2-TensorRT-Studio](https://github.com/vrgamegirl19/VRGDG-SeedVR2-TensorRT-Studio)
启发，该项目同样以 Apache 2.0 许可协议发布。依照 Apache 2.0 要求保留署名与版权声明。

**DisTorch2 后端（GPL-3.0 声明）。** `src/distorch2/` 下的 DisTorch2 后端是
[ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) 的逐字副本，后者以
**GNU General Public License v3.0（GPL-3.0）** 发布，而本仓库其余部分为
**Apache 2.0**。GPL-3.0 是 copyleft（传染性）许可：GPL-3.0 的义务附着于这些被复制的文件
——其源码在此提供，上游版权与许可声明在各复制文件中完整保留，
任何再分发或修改 `src/distorch2/` 的一方均须遵守 GPL-3.0。
