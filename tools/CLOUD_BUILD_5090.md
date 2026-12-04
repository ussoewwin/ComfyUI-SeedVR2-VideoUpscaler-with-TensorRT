# TensorRT VAE Engine Build on RTX 5090 (32 GB, Blackwell sm_120)

If ONNX export / engine building is slow or runs out of memory on the local RTX 5060 Ti (16 GB), rent an RTX 5090 (32 GB, sm_120) in the cloud and run the build there.

**Compatibility:** the RTX 5090 is the same Blackwell consumer architecture (sm_120) as the RTX 5060 Ti. An `.rtxplan` built on the 5090 runs on the 5060 Ti, provided the TensorRT version matches.

---

## Step 1: ONNX export on the cloud RTX 5090 (GPU trace, fastest)

Tracing 185f × 512 × 512 needs about 25 GB of VRAM, which fits in the 5090's 32 GB.

```bash
# 1) Put the repository on the cloud host
git clone <your-repo>  # or upload a zip

# 2) Place the VAE model (upload from local)
#    models/SEEDVR2/ema_vae_fp16.safetensors

# 3) Install dependencies
pip install -r tools/cloud_requirements.txt

# 4) ONNX export (GPU trace)
python tools/cloud_export_gpu.py --repo . --kind encoder --frames 185 \
    --output vae_encoder_185f_tile512.onnx --model ema_vae_fp16.safetensors

# Decoder, if needed
python tools/cloud_export_gpu.py --repo . --kind decoder --frames 185 \
    --output vae_decoder_tile_256_185f.onnx --model ema_vae_fp16.safetensors
```

Success: `WORKER-OK encoder 185f -> ...` (seconds to tens of seconds)

---

## Step 2: Engine build (on the same 5090)

```bash
python tools/cloud_build_engine.py vae_encoder_185f_tile512.onnx \
    --output vae_encoder_185f_tile512.rtxplan --workspace-gb 24

python tools/cloud_build_engine.py vae_decoder_tile_256_185f.onnx \
    --output vae_decoder_tile_256_185f.rtxplan --workspace-gb 24
```

Success: `OK: ...rtxplan (... MiB in ...s)`

---

## Step 3: Copy back to the local 5060 Ti

Download the artifacts and place them here:

```
D:\USERFILES\ComfyUI\ComfyUI\custom_nodes\seedvr2_videoupscaler\tensorrt_backend\artifacts\
  ├─ vae_encoder_185f_tile512.rtxplan
  ├─ vae_encoder_185f_tile512.onnx      (optional: for rebuilds)
  ├─ vae_decoder_tile_256_185f.rtxplan
  └─ vae_decoder_tile_256_185f.onnx     (optional)
```

After placing them, queue a run in ComfyUI; the engine is detected and executed.

---

## Alternative: ONNX export locally on CPU, build only on the cloud 5090

ONNX is device-independent, so it can be exported locally and uploaded.

```bash
# Local (CPU trace, slow)
python tools/export_onnx_worker.py --repo D:\USERFILES\ComfyUI\ComfyUI\custom_nodes\seedvr2_videoupscaler \
    --kind encoder --frames 185 --output vae_encoder_185f_tile512.onnx

# Build only on the cloud 5090
python tools/cloud_build_engine.py vae_encoder_185f_tile512.onnx \
    --output vae_encoder_185f_tile512.rtxplan --workspace-gb 24
```

---

## Notes

- **Engines are GPU-architecture specific.** An engine built on anything other than the 5090 (sm_120) (A100/H100, etc.) does not run on the 5060 Ti. Always build on Blackwell (sm_120).
- Match the TensorRT version to the local one (`tensorrt-rtx==1.6.1.120`).
- To change the frame count (185/205/101, etc.), change the `185f` part of the ONNX and engine filenames to the corresponding value.
