# ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT

<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="zhmd/README.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>

> [!IMPORTANT]
> **ComfyUI has supported SeedVR2 natively since [v0.28.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.28.0) (July 2026), so the upstream repository is no longer maintained. This fork continues to maintain the fork-specific features below.** Version 2.5.24 (December 2025) is the last release of this custom node.
>
> **To switch:** update ComfyUI, open the Template Library and search for SeedVR2. These three templates use the native nodes:
>
> - [Video Upscale: SeedVR2 3B Int8](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/utility_seedvr2_3b_int8_upscale_video.json)
> - [Image Upscale: SeedVR2 3B Int8](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/utility_seedvr2_3b_int8_upscale_image.json)
> - [Image Upscale: SeedVR2 7B Int8](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/utility_seedvr2_7b_int8_upscale_image.json)
>
> The older "Image Upscale: SeedVR2" and "Video Upscale: SeedVR2" templates still use this custom node. The official guide is [SeedVR2: Image and video upscaling in ComfyUI](https://docs.comfy.org/tutorials/utility/seedvr2), and the models are on [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2).
>
> This page, the code and the model files stay online for existing workflows.

**Thank you** to everyone who tested this node, reported bugs, sent pull requests, shared models and helped others in Discussions. Many of you are named in [Credits](#-credits). Thank you to ByteDance Seed for releasing SeedVR2 under Apache 2.0 and for linking this node from their repository. Thank you to the ComfyUI team for the native nodes.

*NumZ and AInVFX*

**More from AInVFX.** [AInVFX](https://www.ainvfx.com/) is a collective of VFX and AI specialists. It brings artificial intelligence to visual effects and animation, the human way: ComfyUI courses, AI consulting and open-source tools.

- [SeedVR2 for ComfyUI](https://www.ainvfx.com/blog/seedvr2-v2-5-the-complete-redesign-that-makes-7b-models-run-on-8gb-gpus/): native nodes or this custom node, which model to pick, VRAM and settings
- [ComfyUI for VFX](https://www.ainvfx.com/comfyui-for-vfx/): a guide for artists and studios
- [AI VFX Masterclass](https://www.ainvfx.com/masterclass/) and [AI VFX Bootcamp](https://www.ainvfx.com/bootcamp/): live, hands-on ComfyUI courses for film and TV
- [Open-source ComfyUI tools](https://www.ainvfx.com/open-source/), such as Paint a plate, ainvfx-fluid and ainvfx-runpod

---

[![View Code](https://img.shields.io/badge/📂_View_Code-GitHub-181717?style=for-the-badge&logo=github)](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)

Official release of [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) for ComfyUI that enables high-quality video and image upscaling.

This repository is a fork of the official repository ([https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)), created under the Apache 2.0 license. It independently implements support for ConvRot INT8, ConvRot W4A8, and NVFP4 quantized models, along with VRAM-saving features.

FP8 and GGUF DiT checkpoints are not supported. FP16 DiT checkpoints load through the DisTorch2 loader only; the standard DiT loader accepts the ConvRot INT8, NVFP4, and W4A8 packs. The FP16 VAE remains supported.

Fork node IDs and socket types use the `SeedVR2TRT` namespace, so the upstream SeedVR2 node pack can coexist in the same ComfyUI installation. Workflows created with the previous fork IDs must be migrated to the new `SeedVR2TRT...` IDs.

![SeedVR2 logo](docs/logo.png)

## Workflow & Node Examples

### Complete Workflow Overview (TensorRT VAE & Quantized Models)

- Workflow JSON (TensorRT VAE + DisTorch2 / Quantized DiT): [`example_workflows/SeedVR2_tensorrt.json`](example_workflows/SeedVR2_tensorrt.json)
- Workflow JSON (Legacy DiT Loader, no DisTorch2 loader / W4A8 & Native Ops): [`example_workflows/SeedVR2_tensorrt_legacy.json`](example_workflows/SeedVR2_tensorrt_legacy.json)

![Usage Example - Full Workflow](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/usage_01.png)

### TensorRT VAE Encoder & Decoder Nodes

> [!WARNING]
> **Every TensorRT RTX version change invalidates the engines you already built. Rebuild them, every time.**
> TensorRT serializes an `.rtxplan` against the runtime build that produced it, so an engine built by an older `tensorrt-rtx` cannot be loaded by a newer one. Nothing rebuilds automatically, and the loader never falls back to the plain VAE.
> - After any change to `tensorrt-rtx` (a manual upgrade, or another node pack that changes it), rebuild every engine with the `SeedVR2 TRT Build TensorRT VAE Engines` node or `scripts/prepare_tensorrt.py`, then restart ComfyUI.
> - Symptom when skipped: `Could not deserialize TensorRT encoder/decoder: ... .rtxplan`, now reported with `validity: INVALID (VERSION_MISMATCH)` and the runtime version that rejects the engine.
> - Keeping engines across a TensorRT RTX upgrade is not a supported configuration.

![Usage Example - TensorRT VAE Encoder & Decoder Nodes](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/usage_02.png)

The **`SeedVR2 TRT Load TensorRT VAE Encoder`** and **`SeedVR2 TRT Load TensorRT VAE Decoder`** nodes provide two selectors: **`engine_frames`** (engine frame size; `auto` = largest available) and **`engine_tile`** (spatial tile; `auto` / `256` / `512` / `768` / `1024`). `auto` selects the largest available tile in the order 1024 → 768 → 512 → 256 for both the Encoder and the Decoder, while `256` / `512` / `768` / `1024` strictly restrict the engine to that tile — if no engine exists for the selected tile, the node raises an explicit error instead of silently falling back.

### TensorRT VAE Engine Builder Node

- Workflow JSON: [`example_workflows/Tensor Build.json`](example_workflows/Tensor%20Build.json)

![TensorRT VAE Engine Builder Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/build.png)

The **`SeedVR2 TRT Build TensorRT VAE Engines`** node builds dedicated TensorRT RTX VAE engines (`.rtxplan`) on demand directly within ComfyUI by running GPU tracing (`tools/cloud_export_gpu.py`) and TensorRT compilation (`tools/cloud_build_engine.py`).

Built engines land in `tensorrt_backend/artifacts/` and automatically populate the `engine_frames` dropdown in the TensorRT VAE Decoder loader upon restarting ComfyUI.

Rebuilding is mandatory after a `tensorrt-rtx` version change: the engines are not portable between runtime versions (see the warning above).

#### Node Parameters & Settings

- **`model`**: Source PyTorch VAE model checkpoint (e.g. `ema_vae_fp16.safetensors`).
- **`frames`**: Target frame count for the engine. Automatically normalized to the required **4n+1** sequence format (e.g. `5`, `21`, `29`, `61`, `89`, `101`, `185`, `205`).
- **`tile_size`**: Spatial tile size (`256` or `512`):
  - **`256`**: Smaller spatial patches; lower compilation and runtime VRAM. Recommended for long frame sequences (60f–185f+) on 16GB–24GB VRAM GPUs.
  - **`512`**: Larger spatial patches; requires significantly higher compilation VRAM. Supported for both Encoder and Decoder engines.
- **`kind`**: Select which engine to build:
  - **`both`**: Builds both encoder and decoder engines.
  - **`decoder`**: Builds the VAE decoder engine only (recommended for Phase 3 acceleration).
  - **`encoder`**: Builds the VAE encoder engine only.
- **`workspace_gb`**: Maximum TensorRT workspace memory limit in GB during compilation (default: `8.0`–`16.0` GB).
- **`min_ws`**: When enabled (`True`), performs a binary search to discover the minimal buildable workspace, reducing runtime VRAM allocation (build time is slightly longer).
- **`force_rebuild`**: When enabled (`True`), rebuilds and overwrites existing engine files.
- **Output (`STRING`)**: Outputs build status, generated engine filename, file size, and total compilation time. Connect to a `Show Text` node to inspect results in real time.

#### How to Use & Build Engines

1. Place the **`SeedVR2 TRT Build TensorRT VAE Engines`** node in your workflow.
2. Select your desired target frame count (`frames`), spatial `tile_size`, and `kind` (e.g. `decoder`).
3. Click **Queue Prompt** to run the build. The node executes ONNX export and TensorRT compilation in the background.
4. Once completed, restart ComfyUI. The newly built engine frame size will appear in the `engine_frames` list of the **`SeedVR2 TRT Load TensorRT VAE Decoder`** node.


### SeedVR2 TRT (Down)Load DiT Model (Standard / Legacy Loader) Node

![SeedVR2 TRT (Down)Load DiT Model Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/legacy_dit.png)

The **`SeedVR2 TRT (Down)Load DiT Model`** node is the standard DiT loader. It loads the DiT checkpoint (ConvRot INT8 / NVFP4 / W4A8 quantized) onto the compute device, with BlockSwap (`blocks_to_swap` / `swap_io_components`) available to move parts of the model to an offload device for low-VRAM systems. Its output type is `SEEDVR2_TRT_DIT`. The DisTorch2 loader emits `SEEDVR2_DIT` instead, and both this pack's Upscaler and the upstream `SeedVR2 Video Upscaler` accept it.

#### Node Parameters & Settings

- **`model`**: DiT checkpoint (e.g. `seedvr2_7b_convrot_int8.safetensors`). ConvRot INT8 / NVFP4 / W4A8 quantized packs are supported.
  - *W4A8 Support Note:* W4A8 checkpoints (`seedvr2_7b_convrot_w4a8.safetensors`, `seedvr2_7b_sharp_convrot_w4a8.safetensors`) operate with low VRAM consumption exclusively on this legacy loader. Operation of W4A8 is officially guaranteed only on this standard/legacy loader node.
- **`device`**: Compute device for DiT inference.
- **`blocks_to_swap`**: Number of transformer blocks swapped between devices during inference (0 = disabled). Requires `offload_device` to be set and different from `device`.
- **`swap_io_components`**: Offload input/output embeddings and normalization layers to the offload device. Requires `offload_device` to be set and different from `device`.
- **`offload_device`**: Device that hosts the DiT when it is not actively processing (`none` / `cpu` / another GPU). Required for BlockSwap.
- **`cache_model`**: Keep the DiT loaded on `offload_device` between workflow runs (requires `offload_device` to be set).
- **`eject_models`**: Eject other resident models before this DiT loads to free VRAM (recommended ON).
- **`attention_mode`**: Attention backend (identical to the DisTorch2 loader).
- **`torch_compile_args`**: Optional `torch.compile` settings from the SeedVR2 TRT Torch Compile Settings node.
- **`norm_bf16`**: RMS/QK norm precision during Phase 2. OFF = stock fp32 path (quality-priority). ON = bf16 norm path (saves resident VRAM; output differs from the fp32 path).

### SeedVR2 TRT (Down)Load DiT Model with Distorch2 Node

![SeedVR2 TRT (Down)Load DiT Model with Distorch2 Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/distorch2.png)

The **`SeedVR2 TRT (Down)Load DiT Model with Distorch2`** node hosts the entire (quantized) DiT in system RAM and streams it to the compute device during denoising, using the vendored DisTorch2 backend (from `ComfyUI-MultiGPU` / `pollockjj`, GPL-3.0). It emits the upstream `SEEDVR2_DIT` type, so its config dict connects both to this pack's **`SeedVR2 TRT Video Upscaler`** and to the upstream **`SeedVR2 Video Upscaler`**. This is also the only loader that accepts FP16 DiT checkpoints; the standard loader stays on ConvRot INT8 / NVFP4 / W4A8.

#### Node Parameters & Settings

- **`model`**: DiT checkpoint (e.g. `seedvr2_7b_convrot_int8.safetensors`). ConvRot INT8 / NVFP4 / W4A8 quantized packs are supported.
  - *W4A8 Notice:* W4A8 packs are accounted for by the DisTorch2 bridge's packed-size calculation, including companion scale tensors. W4A8 under DisTorch2 can still increase VRAM consumption; the standard/legacy loader (**`SeedVR2 TRT (Down)Load DiT Model`**) remains the recommended path for W4A8 models.
- **`device`**: Compute device for DiT inference.
- **`attention_mode`**: Attention backend (identical to the standard loader).
- **`distorch2_enabled`**: Enable DisTorch2 placement. When off, behaves like the standard loader.
- **`virtual_vram_gb`**: Virtual-VRAM budget in GB reserved on the compute device for streaming. `0` = keep the whole model on the donor (default placement).
- **`donor_device`**: Device that physically hosts the packed DiT weights (typically `cpu` = system RAM).
- **`expert_mode_allocations`**: Advanced per-block device allocation string, e.g. `"cpu,cpu,cuda:0"`. Empty = derive placement from `device` / `virtual_vram_gb`.
- **`eject_models`**: Eject other resident models before placement to free VRAM (recommended ON).
- **`emb_repeat_nocache`**: Disable the `emb_repeat` cache during Phase 2. ON recomputes every use (saves resident VRAM; output bit-identical).
- **`norm_bf16`**: RMS/QK norm precision during Phase 2. OFF = stock fp32 path (quality-priority). ON = bf16 norm path (saves resident VRAM; output differs from the fp32 path).

The node reports its final placement in the console (`[MultiGPU DisTorch V2] ... Final Allocation String` and the per-device layer distribution table).

### SeedVR2 TRT Video Upscaler Node

![SeedVR2 TRT Video Upscaler Node](https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/upscaler.png)

The **`SeedVR2 TRT Video Upscaler`** node is the core execution node that orchestrates the entire upscaling pipeline across three sequential phases: (1) Frame pre-processing & VAE latent encoding, (2) DiT diffusion upscaling with 720P window attention, and (3) VAE latent decoding with color correction and post-processing. It seamlessly interfaces with both TensorRT VAE engines and PyTorch VAE models, as well as DisTorch2 / Standard DiT loaders.

#### Node Parameters & Settings

- **Inputs**:
  - **`image`**: Input video frames as an image batch (RGB or RGBA). Output format matches input.
  - **`dit`**: DiT model configuration from either loader (`SEEDVR2_TRT_DIT` from the standard loader, `SEEDVR2_DIT` from the DisTorch2 loader or the upstream loader).
  - **`vae_encode`** *(Optional)*: TensorRT VAE encoder configuration (`SEEDVR2_TRT_VAE`).
  - **`vae_decode`** *(Optional)*: TensorRT VAE decoder configuration (`SEEDVR2_TRT_VAE`).

- **Parameters**:
  - **`seed`**: Random seed for reproducible generation (default: `42`). Supports standard 64-bit integer range.
  - **`resolution`**: Target resolution for the shortest edge in pixels (default: `1080`). Automatically maintains the input aspect ratio.
  - **`max_resolution`**: Maximum resolution cap for any dimension (default: `0`, no limit). If any edge exceeds this after scaling, both dimensions are downscaled proportionally to prevent out-of-memory errors on extreme aspect ratios.
  - **`batch_size`**: Number of frames processed together per batch (default: `5`). Must follow the $4n+1$ pattern (`1, 5, 9, 13, 17, 21, ...`). Higher values enhance temporal consistency and throughput; lower values reduce peak VRAM.
  - **`uniform_batch_size`**: Pad the final batch to match `batch_size` (default: `False`). Prevents temporal artifacts on trailing frames.
  - **`color_correction`**: Color grading method applied after VAE decode to match original input tones (default: `lab`). Options: `lab` (perceptual color matching, recommended), `wavelet`, `wavelet_adaptive`, `hsv`, `adain`, `none`.
  - **`temporal_overlap`**: Overlapping frames between consecutive batches (default: `0`). Blends batch transitions to prevent temporal seam lines (values `1–4` recommended for long videos).
  - **`prepend_frames`**: Number of reversed frames prepended to video start (default: `0`). Reduces initialization artifacts at the beginning of videos; automatically stripped from final output.
  - **`input_noise_scale`**: Noise injected into input images prior to VAE encoding (default: `0.0`, range `0.0–1.0`).
  - **`latent_noise_scale`**: Noise injected into latent representations during diffusion (default: `0.0`, range `0.0–1.0`).
  - **`offload_device`**: Device for storing intermediate tensors between pipeline phases (default: `cpu`). Options: `cpu` (system RAM, minimizes VRAM for long sequences), `none` (keep on GPU, fastest), `cuda:X` (secondary GPU).
  - **`enable_debug`**: Print detailed stage-by-stage memory usage, execution timing, and shape information to console (default: `False`).
  - **`safe_padding`**: Adaptive safety padding switch for DiT 720P window attention (default: `False`).
    - **`False` (Default)**: Standard 16-multiple padding. Keeps VRAM strictly minimal. Ideal for clean standard aspect ratios (e.g. 1280×720, 1920×1080).
    - **`True`**: Adaptively appends safety margins for non-standard aspect ratios (e.g. 560×938 2x) to eliminate right-edge and bottom-right corner checkerboard noise caused by DiT runt window slivers ($< 6$ latent pixels).

    <p align="left">
      <img src="https://raw.githubusercontent.com/ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT/main/docs/noise.png" width="100" alt="Checkerboard noise on custom aspect ratio (e.g. 560x938 2x)" />
    </p>

  - **`alignment_mode`**: Resolution grid alignment selector (default: `pad (lossless)`). Controls how non-standard resolutions and arbitrary aspect ratios are aligned to the spatial divisible grid of the model:
    - **`pad (lossless)` (Default)**: Pads with black (zero) values (`DivisiblePad`) up to a 16-multiple without altering the native image content, restoring the original dimensions losslessly after decoding.
    - **`crop_16` (Original SeedVR2 Behavior)**: Truncates odd remainder dimensions to the nearest multiple of 16 using center-crop (`DivisibleCrop(16)`), completely eliminating padding-induced edge artifacts on custom aspect ratios by eliminating padding altogether.
    - **`crop_32` / `crop_64`**: Center-crops odd dimensions to multiples of 32 or 64 for strict alignment constraints.


## Documentation

For details, refer to the official repository:

https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler

### Benchmark Results

- [SeedVR2 7B Quantization Benchmark Results](benchmark/benchmark%20result.md)

### Technical Guides (This Fork)

> [!NOTE]
> Some guides below mention FP8 or GGUF DiT checkpoints. Those checkpoint formats are unsupported. FP16 DiT checkpoints load through the DisTorch2 loader only. The FP16 VAE remains supported.

- [3B INT8 / NVFP4 Model Registry Guide](md/SEEDVR2_3B_INT8_NVFP4_REGISTRY_GUIDE.md)
- [INT8 Native Ops Inference Guide](md/SEEDVR2_INT8_NATIVE_OPS_GUIDE.md)
- [NVFP4 & torch.compile Guide](md/SEEDVR2_NVFP4_AND_TORCH_COMPILE_GUIDE.md)
- [Speed & VRAM Headroom Analysis](md/SEEDVR2_SPEED_VRAM_HEADROOM.md)
- [Windows Parallel Compile Fix](md/SEEDVR2_WINDOWS_PARALLEL_COMPILE_FIX.md)
- [Cloud Environment Dependency Guide](md/vastai_dependency_guide.md)

## Changelog

- [md/changelog.md](md/changelog.md)

## 🙏 Credits

This ComfyUI implementation is a collaborative project by **[NumZ](https://github.com/numz)** and **[AInVFX](https://www.ainvfx.com/)** (Adrien Toupet), based on the original [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) by ByteDance Seed Team.

Special thanks to our community contributors including [naxci1](https://github.com/naxci1), [thehhmdb](https://github.com/thehhmdb), [s-cerevisiae](https://github.com/s-cerevisiae), [benjaminherb](https://github.com/benjaminherb), [cmeka](https://github.com/cmeka), [FurkanGozukara](https://github.com/FurkanGozukara), [JohnAlcatraz](https://github.com/JohnAlcatraz), [lihaoyun6](https://github.com/lihaoyun6), [Luchuanzhao](https://github.com/Luchuanzhao), [Luke2642](https://github.com/Luke2642), [proxyid](https://github.com/proxyid), [q5sys](https://github.com/q5sys), and many others for their improvements, bug fixes, and testing in the official repository ([https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)).

### TensorRT VAE backend

The TensorRT VAE encode/decode engine in this repository was inspired by [VRGDG-SeedVR2-TensorRT-Studio](https://github.com/vrgamegirl19/VRGDG-SeedVR2-TensorRT-Studio) (Apache 2.0). I had considered porting the DiT to TensorRT, but gave up due to the many difficulties involved and instead focused on improving performance by creating a ComfyUI node that supports ConvRot INT8/NVFP4 quantized models. The idea of porting the VAE encode/decode to TensorRT, however, came from this project — without that work, this approach would never have been conceived. Sincere respect and gratitude to the original author.

### DisTorch2 backend

The **`SeedVR2 TRT (Down)Load DiT Model with Distorch2`** node uses a DisTorch2 backend that is a
verbatim copy of [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) by
**pollockjj** (also distributed as `comfyui-multigpu`). The copied files live in `src/distorch2/`
(`distorch_2.py`, `wrappers.py`, `device_utils.py`, `model_management_mgpu.py`) and are
byte-for-byte identical to the upstream sources; `src/core/distorch2_placement.py` is this
repository's own bridge that feeds the SeedVR2 DiT into that backend. All credit for the DisTorch2
implementation belongs to the upstream author(s); see
[ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) for the original project.

## 📜 License

The code in this repository is released under the **Apache 2.0** license, as found in the
[LICENSE](LICENSE) file.

The TensorRT VAE backend is inspired by
[VRGDG-SeedVR2-TensorRT-Studio](https://github.com/vrgamegirl19/VRGDG-SeedVR2-TensorRT-Studio),
which is also released under the Apache 2.0 license. Attribution and copyright notices are
retained in accordance with Apache 2.0 requirements.

**DisTorch2 backend (GPL-3.0 notice).** The vendored DisTorch2 backend under `src/distorch2/` is a
verbatim copy of [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU), which is
released under the **GNU General Public License v3.0 (GPL-3.0)**, whereas the rest of this
repository is under **Apache 2.0**. GPL-3.0 is a copyleft license: the GPL-3.0 obligations attach
to those copied files — their source is provided here, the upstream copyright and license
notices are retained in full in each copied file, and any party redistributing or modifying
`src/distorch2/` must comply with GPL-3.0.
