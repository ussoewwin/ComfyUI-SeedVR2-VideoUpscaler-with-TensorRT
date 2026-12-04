# W4A8 × torch.compile Technical Guide

Repository: `ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT`
Model: `seedvr2_7b_convrot_w4a8.safetensors` (W4A8 / `asym_w4a8_int8`)
Feature: BlockSwap + torch.compile
Final fix commit: `b900a2f`
Date: 2026-12-04

---

## 0. Conclusion

The failure was not caused by a torch.compile setting. Two contracts with Dynamo were missing:

1. **The W4A8 ConvRot GEMM was not registered as an opaque custom op.**
   Dynamo traced into the CUDA extension (`__dlpack__`) and failed on FakeTensor.
2. **The BlockSwap device move was not kept outside the compiled forward.**
   Dynamo traced `module.to()`, and `QuantizedTensor._handle_to` rebuilt `Params`; Python `tuple()` then iterated a `torch.fx.Proxy`.

The final implementation registers the W4A8 GEMM as `torch.library.custom_op`, moves BlockSwap device movement into forward pre/post hooks, and places the compile boundary on each block/I/O pure forward. No `@torch._dynamo.disable` is used.

---

## 1. Error Details

### 1.1 Conditions

- ComfyUI 0.47.1
- `comfy-kitchen==0.2.42`
- PyTorch 2.15.0+cu134
- DiT: `seedvr2_7b_convrot_w4a8.safetensors`
- BlockSwap: `blocks_to_swap=36`, `swap_io_components=True`, `offload_device=cpu`
- `torch.compile`: enabled for the DiT
- Failure occurred in Phase 2 (DiT upscaling), on the first batch

### 1.2 First error (BlockSwap move traced)

```
TraceError: Proxy object cannot be iterated. This can be attempted when the Proxy is used in a loop or as a *args or **kwargs function argument.

from user code:
   File ".../comfy_kitchen/tensor/base.py", line 396, in __torch_dispatch__
     return handler(qt, args, kwargs)
   File ".../comfy_kitchen/tensor/base.py", line 478, in _handle_to
     return qt._copy_with(qdata=new_qdata, params=new_params, clone_params=False)
   File ".../comfy_kitchen/tensor/w4a8_int8.py", line 217, in _validate_tensor_fields
     if tuple(self.scale.shape) != expected_scale_shape:
   File ".../torch/fx/proxy.py", line 705, in __iter__
     return self.tracer.iter(self)
```

Call stack:

```
blockswap.py:499  wrapped_forward
blockswap.py:506  self.to(model.main_device, non_blocking=False)
comfy/ops.py:1326  _quantized_apply
  p = fn(param)
torch/nn/modules/module.py:1374  convert
  return t.to(device, dtype, non_blocking)
comfy_kitchen/tensor/base.py:478  _handle_to
comfy_kitchen/tensor/w4a8_int8.py:217  _validate_tensor_fields
  if tuple(self.scale.shape) != expected_scale_shape:
```

Result:

```
Error in Phase 2 (Upscaling): TraceError: Proxy object cannot be iterated.
[ERROR] !!! Exception during processing !!!
[INFO] Prompt executed in 366.90 seconds
```

### 1.3 Second error (exposed after the move was separated)

After removing the move from the graph, Dynamo traced the W4A8 kernel itself:

```
TorchRuntimeError: RuntimeError when making fake tensor call
  Explanation: Dynamo failed to run FX node with fake tensors: call_method __dlpack__(
      *(FakeTensor(..., device='cuda:0', size=(520, 3072), dtype=torch.bfloat16),),
      **{'stream': -1}):
    got RuntimeError("Cannot access data pointer of Tensor (e.g. FakeTensor, FunctionalTensor). ...")

from user code:
   File ".../comfy_kitchen/backends/cuda/__init__.py", line 1678, in quantize_int8_rowwise_convrot64
     _wrap_for_dlpack(weight_2d),
   File ".../comfy_kitchen/backends/cuda/__init__.py", line 622, in _wrap_for_dlpack
     return tensor.__dlpack__(stream=-1)
```

Thus:

- first failure = **BlockSwap `.to()` entered the graph**
- second failure = **the W4A8 CUDA kernel entered the graph**

Both are cases of tracing something Dynamo must not trace.

---

## 2. Root Cause

### 2.1 Dynamo assumptions

Dynamo traces the Python forward at bytecode level and converts tensor operations into an FX graph. In that process:

- arguments and module parameters are represented as `torch.fx.Proxy` / FakeTensor
- Python control flow (`if`, `for`, `tuple()`, `len()`) is evaluated on real values
- CUDA extension internals and data-pointer access cannot be traced

W4A8 and BlockSwap violated all three assumptions.

### 2.2 First cause: `module.to()` inside forward

BlockSwap moved a block to the GPU, ran forward, and moved it back inside `wrapped_forward`:

```
if current_device != target_device:
    self.to(model.main_device, non_blocking=False)
output = original_forward(*args, **kwargs)
self.to(model.offload_device, non_blocking=False)
```

Dynamo followed `self.to()` into `nn.Module.to()` → `_apply()` → `comfy.ops._quantized_apply()`. `_quantized_apply` calls `fn(param)` for each parameter, where `fn` is `t.to(device, dtype, non_blocking)`.

The W4A8 weight is a `QuantizedTensor`, so `t.to()` reaches `QuantizedTensor.__torch_dispatch__` → `_handle_to()`. On a device change:

```
new_qdata = qt._qdata.to(device=target_device)
new_params = qt._params.to_device(target_device)
...
return qt._copy_with(qdata=new_qdata, params=new_params, clone_params=False)
```

`_copy_with` rebuilds `Params`, and `Params.__post_init__` calls `_validate_tensor_fields()`. W4A8 then executes:

```
if tuple(self.scale.shape) != expected_scale_shape:
```

During tracing, `self.scale` is a `torch.fx.Proxy`. `tuple(Proxy)` calls `Proxy.__iter__` and raises `TraceError: Proxy object cannot be iterated`.

**Essence:** device movement is an I/O side effect, not model math. Placing it inside forward made Dynamo trace it as computation.

### 2.3 Second cause: the custom CUDA kernel was not opaque

The W4A8 GEMM is implemented by `_efficient_w4a8_linear`, which calls `comfy_kitchen`'s `quantize_int8_rowwise_convrot64` and `w4a8_codebook_gemm_chunked`. These are CUDA extensions; `_wrap_for_dlpack` requires `tensor.__dlpack__(stream=-1)`.

During tracing, tensors are FakeTensors, which hold no data. `__dlpack__` therefore fails with `Cannot access data pointer`.

**Essence:** a CUDA kernel is not something Dynamo can trace internally. It must be registered as `torch.library.custom_op`, exposed to Dynamo as one graph node, and dispatched to the real kernel at runtime.

### 2.4 Third cause: the compile boundary was the whole model

`torch.compile(model)` wraps the entire `CompatibleDiT`. BlockSwap's `wrapped_forward` is inside it, so the `.to()` move enters the graph.

**Essence:** the compile boundary must be pure computation. The move must be eager, the block forward must be compiled, and the model forward must stay eager while scheduling hooks and compiled blocks.

### 2.5 Relationship to the ComfyUI update

The measured environment is ComfyUI 0.47.1 (2026-12-02) and `comfy-kitchen 0.2.42` (installed 2026-12-03). The W4A8 `_validate_tensor_fields` / `_handle_to` path and the `__dlpack__`-based kernel path became visible with this combination.

Because the previous `comfy_kitchen` build was not retained, it cannot be proven by measurement that 0.2.42 newly added this validation. What is established is that, with the current 0.47.1 + 0.2.42, tracing the BlockSwap move and the W4A8 kernel produces the two errors above.

---

## 3. Files Created / Modified

| Kind | File | Change |
|---|---|---|
| Modified | `src/optimization/blockswap.py` | Removed the forward wrapper; the device move now runs in forward pre/post hooks. Cleanup removes hooks. |
| Modified | `src/optimization/w4a8_native_ops.py` | Removed the Dynamo decorator from `_efficient_w4a8_linear`; added the `seedvr2::w4a8_linear` custom op and fake implementation; `Linear._forward` now calls the custom op. |
| Modified | `src/core/model_configuration.py` | Added `_apply_blockwise_compile()`; when BlockSwap is active, each block/I/O pure forward is compiled individually. |
| New | none | Only the three existing files were modified. |

Commit: `b900a2f` — `fix(compile): compile block forwards individually with BlockSwap and register W4A8 GEMM as a custom op`

> Note: the earlier commit `88dfa4a` excluded the move and the kernel from the graph with `@torch._dynamo.disable`. That revision is superseded by `b900a2f`, which removes the decorator.

---

### 3.1 Source coverage

This revision is based on a full-tree read audit: **436 files opened**, 239 text files (78,974 lines), 197 binaries hashed with SHA-256, and 131 Python files parsed with AST top-level symbols. The audit record is kept outside the public repository.

Previously unread areas were read for this revision:

- `src/models/video_vae_v3/modules/attn_video_vae.py` — `slicing_encode` / `slicing_decode` (first frame `INITIALIZING`, uniform `ACTIVE` chunks, causal memory cleared after), `tiled_encode` / `tiled_decode`.
- `src/common/config.py` — `__inherit__` resolution, `MODEL_CLASSES`-first `import_item`, `create_object(..., **extra_kwargs)` construction-time ops injection.
- `src/distorch2/wrappers.py` — DisTorch2 override factory, `virtual_vram_gb` / `donor_device` / `expert_mode_allocations` / `eject_models`, `register_patched_safetensor_modelpatcher()`.

## 4. Full Code

### 4.1 `src/optimization/blockswap.py` — hook-based movement

```python
def _install_swap_hooks(module, name, model, debug, is_block):
    if hasattr(module, "_blockswap_handles"):
        return
    model_ref = weakref.ref(model)
    debug_ref = weakref.ref(debug) if debug is not None else (lambda: None)
    module._module_name = name
    module._blockswap_is_block = is_block

    def pre_hook(mod, args):
        m = model_ref()
        d = debug_ref()
        if m is None:
            return None
        if is_block and not (mod._block_idx <= m.blocks_to_swap):
            return None
        mod._swap_t_start = _get_swap_start_time(d, d.enabled if d else False)
        target = torch.device(m.main_device)
        if next(mod.parameters()).device != target:
            mod.to(m.main_device, non_blocking=False)
        return None

    def post_hook(mod, args, output):
        m = model_ref()
        d = debug_ref()
        if m is None:
            return None
        if is_block and not (mod._block_idx <= m.blocks_to_swap):
            return None
        mod.to(m.offload_device, non_blocking=False)
        _log_swap_timing(d, mod._swap_t_start, getattr(mod, "_module_name", name),
                         "block" if is_block else "I/O")
        clear_memory(debug=d, deep=False, force=True, timer_name="blockswap_hook")
        return None

    module._blockswap_handles = [
        module.register_forward_pre_hook(pre_hook),
        module.register_forward_hook(post_hook),
    ]
```

```python
def _wrap_block_forward(
    block: torch.nn.Module,
    block_idx: int,
    model: torch.nn.Module,
    debug: 'Debug'
) -> None:
    """Keep the block forward pure and move the block in eager pre/post hooks.

    The device move is I/O, not model math. With hooks it runs outside the
    compiled forward, so torch.compile sees only the block computation and
    W4A8 QuantizedTensor.to() is never traced as a Proxy.
    """
    if hasattr(block, "_blockswap_handles"):
        return
    block._block_idx = block_idx
    _install_swap_hooks(block, f"block_{block_idx}", model, debug, True)
```

```python
def _wrap_io_forward(
    module: torch.nn.Module,
    module_name: str,
    model: torch.nn.Module,
    debug: 'Debug'
) -> None:
    """Same separation as _wrap_block_forward for I/O components."""
    if hasattr(module, "_blockswap_handles"):
        debug.log(f"Reusing existing I/O wrapper for {module_name}", category="reuse")
        return
    _install_swap_hooks(module, module_name, model, debug, False)
    if not hasattr(model, "_io_swappers"):
        model._io_swappers = []
    model._io_swappers.append((module, module_name))
```

`cleanup_blockswap()` (hook removal):

```python
def cleanup_blockswap(runner, keep_state_for_cache=False):
    """
    Clean up BlockSwap configuration based on caching mode.
    
    When caching (keep_state_for_cache=True):
    - Keep all BlockSwap configuration intact
    - Only mark as inactive for safety during non-inference operations
    
    When not caching (keep_state_for_cache=False):
    - Full cleanup of all BlockSwap state
    
    Args:
        runner: VideoDiffusionInfer instance to clean up
        keep_state_for_cache: If True, preserve BlockSwap state for reuse
    """
    # Get debug instance from runner
    if not hasattr(runner, 'debug') or runner.debug is None:
        raise ValueError("Debug instance must be available on runner for cleanup_blockswap")
    
    debug = runner.debug
    
    # Get the actual model (handle CompatibleDiT wrapper)
    model = runner.dit
    if hasattr(model, "dit_model"):
        model = model.dit_model
    
    # Check if there's any BlockSwap state to clean up (check both runner and model)
    has_blockswap_state = (
        hasattr(runner, "_blockswap_active") or 
        hasattr(model, "_block_swap_config") or
        hasattr(model, "_blockswap_bypass_protection")
    )
    
    if not has_blockswap_state:
        return

    debug.log("Starting BlockSwap cleanup", category="cleanup")

    if keep_state_for_cache:
        # Minimal cleanup for caching - just mark as inactive and allow offloading
        # Everything else stays intact for fast reactivation
        if hasattr(runner, "_blockswap_active") and runner._blockswap_active:
            if not getattr(model, "_blockswap_bypass_protection", False):
                set_blockswap_bypass(runner=runner, bypass=True, debug=debug)
            runner._blockswap_active = False
        debug.log("BlockSwap deactivated for caching (configuration preserved)", category="success")
        return

    # Full cleanup when not caching
    # Get the actual model (handle CompatibleDiT wrapper)
    model = runner.dit
    if hasattr(model, "dit_model"):
        model = model.dit_model

    # 1. Remove block swap hooks
    if hasattr(model, 'blocks'):
        restored_count = 0
        for block in model.blocks:
            handles = getattr(block, '_blockswap_handles', None)
            if handles:
                for handle in handles:
                    handle.remove()
                delattr(block, '_blockswap_handles')
                restored_count += 1
            for attr in ['_block_idx', '_swap_t_start', '_blockswap_is_block', '_module_name']:
                if hasattr(block, attr):
                    delattr(block, attr)
        
        if restored_count > 0:
            debug.log(f"Removed block swap hooks from {restored_count} blocks", category="success")

    # 2. Restore RoPE patches
    if hasattr(model, '_rope_patches'):
        for module, original_method in model._rope_patches:
            module.get_axial_freqs = original_method
            # Clean up wrapper attributes
            for attr in ['_rope_wrapped', '_original_get_axial_freqs']:
                if hasattr(module, attr):
                    delattr(module, attr)
        debug.log(f"Restored {len(model._rope_patches)} RoPE methods", category="success")
        delattr(model, '_rope_patches')

    # 3. Remove I/O swap hooks and move to offload device
    if hasattr(model, '_io_swappers'):
        for module, module_name in model._io_swappers:
            handles = getattr(module, '_blockswap_handles', None)
            if handles:
                for handle in handles:
                    handle.remove()
                delattr(module, '_blockswap_handles')
            for attr in ['_swap_t_start', '_blockswap_is_block', '_module_name']:
                if hasattr(module, attr):
                    delattr(module, attr)
        debug.log(f"Removed I/O swap hooks from {len(model._io_swappers)} components", category="success")
        delattr(model, '_io_swappers')
    
    # Move all IO components to offload device during full cleanup
    if hasattr(model, 'offload_device'):
        offload_device = model.offload_device
        moved_count = 0
        for name, module in model.named_children():
            if name != "blocks":
                module.to(offload_device)
                moved_count += 1
        if moved_count > 0:
            debug.log(f"Moved {moved_count} IO components to offload device", category="success")

    # 4. Restore original .to() method
    if hasattr(model, '_original_to'):
        model.to = model._original_to
        delattr(model, '_original_to')
        debug.log("Restored original .to() method", category="success")

    # 5. Clean up BlockSwap-specific attributes
    for attr in ['_blockswap_runner_ref', 'blocks_to_swap', 'main_device', 
                 'offload_device']:
        if hasattr(model, attr):
            delattr(model, attr)

    # 6. Clean up runner attributes
    runner._blockswap_active = False
    
    # Remove all config attributes
    for attr in ['_cached_blockswap_config', '_block_swap_config', '_blockswap_debug']:
        if hasattr(runner, attr):
            delattr(runner, attr)
    
    debug.log("BlockSwap cleanup complete", category="success")
```

### 4.2 `src/optimization/w4a8_native_ops.py` — custom op

`_efficient_w4a8_linear` (the only change is removal of `@torch._dynamo.disable`; the body is unchanged):

```python
def _efficient_w4a8_linear(x, qdata, s_rel, s_channel, codebook=None,
                           correction=None, bias=None, group_size=16,
                           convrot_groupsize=256, out_dtype=None):
    """W4A8 convrot GEMM without the unused m*k int8 preallocation.

    Delegates to the stock kernel for shapes it does not handle (small m / non
    fast_act), so behavior matches upstream exactly where it matters.
    """
    import comfy_kitchen.backends.cuda as cb
    from comfy_kitchen.backends.cuda import (
        _wrap_for_dlpack, DTYPE_TO_CODE, _int4_int8_weight_chunk_cols,
        _convrot_fused_shared_memory_fits, quantize_int8_rowwise_convrot64,
        _gemm_vector_arg,
    )
    orig = getattr(cb, "_stock_w4a8_int8_linear", cb.w4a8_int8_linear)

    if out_dtype is None:
        out_dtype = x.dtype
    n = int(qdata.shape[0])
    k = int(qdata.shape[1]) * 2
    if x.shape[-1] != k:
        return orig(x, qdata, s_rel, s_channel, codebook, correction, bias,
                    group_size, convrot_groupsize, out_dtype)

    # __W4A8_MEM__: avoid a full contiguous copy of the activation when already
    # contiguous (m*k*2 bytes at m=92664,k=12288). convrot quantize only needs
    # the last dim contiguous per row.
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    fast_act = (
        m >= 512
        and correction is None
        and s_rel.dtype == torch.float8_e4m3fn
        and convrot_groupsize == 256
        and k % 256 == 0
        and getattr(cb, "_W4A8_CHUNKED", True)
        and 256 <= k <= cb._CONVROT_FUSED_MAX_K
        and _convrot_fused_shared_memory_fits(x_2d, k, convrot_groupsize)
    )
    if not fast_act:
        return orig(x, qdata, s_rel, s_channel, codebook, correction, bias,
                    group_size, convrot_groupsize, out_dtype)

    out = torch.empty(m, n, dtype=out_dtype, device=x.device)
    output_dtype_code = DTYPE_TO_CODE[out_dtype]
    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
    bias_arg = _gemm_vector_arg(bias, x.device, out_dtype) if bias is not None else None
    s_rel_u8 = s_rel.view(torch.uint8)  # wrap per kernel call (dlpack capsule is single-use)

    # __W4A8_MEM__: cap the activation-side int8 buffer. The stock kernel needs a
    # full m*k int8 activation (xq); at m=92664,k=12288 that is ~1.08 GiB. Row-wise
    # (and convrot64) quantization is independent per row, so processing the
    # activation in row chunks is bit-exact and shrinks xq to chunk_m*k.
    # Chunk only the ACTIVATION/GEMM side; weight tensors are untouched.
    _CHUNK_ROWS = 2048
    if m <= _CHUNK_ROWS:
        chunk_cols = _int4_int8_weight_chunk_cols(m, n)
        workspace = torch.empty(min(chunk_cols, n), k, dtype=torch.int8, device=x.device)
        xq, xs = quantize_int8_rowwise_convrot64(x_2d, convrot_groupsize)
        used = cb._C.w4a8_codebook_gemm_chunked(
            _wrap_for_dlpack(xq), _wrap_for_dlpack(qdata), _wrap_for_dlpack(s_rel_u8),
            _wrap_for_dlpack(codebook) if codebook is not None else None,
            _wrap_for_dlpack(s_channel), _wrap_for_dlpack(xs.reshape(m)),
            _wrap_for_dlpack(bias_arg) if bias_arg is not None else None,
            _wrap_for_dlpack(workspace), _wrap_for_dlpack(out),
            group_size, chunk_cols, output_dtype_code, stream_ptr,
        )
        if not used:
            return orig(x, qdata, s_rel, s_channel, codebook, correction, bias,
                        group_size, convrot_groupsize, out_dtype)
    else:
        used_any = False
        # Allocate the int8 workspace ONCE (sized for the chunk) and reuse it,
        # instead of re-allocating per chunk (removes per-chunk peak growth).
        _wc = _int4_int8_weight_chunk_cols(_CHUNK_ROWS, n)
        workspace = torch.empty(min(_wc, n), k, dtype=torch.int8, device=x.device)
        for start in range(0, m, _CHUNK_ROWS):
            end = min(start + _CHUNK_ROWS, m)
            x_chunk = x_2d[start:end]
            mc = end - start
            chunk_cols = _int4_int8_weight_chunk_cols(mc, n)
            xq, xs = quantize_int8_rowwise_convrot64(x_chunk, convrot_groupsize)
            out_chunk = out[start:end]
            used = cb._C.w4a8_codebook_gemm_chunked(
                _wrap_for_dlpack(xq), _wrap_for_dlpack(qdata), _wrap_for_dlpack(s_rel_u8),
                _wrap_for_dlpack(codebook) if codebook is not None else None,
                _wrap_for_dlpack(s_channel), _wrap_for_dlpack(xs.reshape(mc)),
                _wrap_for_dlpack(bias_arg) if bias_arg is not None else None,
                _wrap_for_dlpack(workspace), _wrap_for_dlpack(out_chunk),
                group_size, chunk_cols, output_dtype_code, stream_ptr,
            )
            if not used:
                return orig(x, qdata, s_rel, s_channel, codebook, correction, bias,
                            group_size, convrot_groupsize, out_dtype)
            used_any = True
            if correction is not None:
                groups = k // group_size
                sx = xq.view(mc, groups, group_size).sum(-1, dtype=torch.int32).to(out_dtype)
                sx = sx * xs.to(out_dtype)
                out_chunk.addmm_(sx, correction.to(out_dtype))
        if not used_any:
            return orig(x, qdata, s_rel, s_channel, codebook, correction, bias,
                        group_size, convrot_groupsize, out_dtype)
        return out.reshape(*x.shape[:-1], n)

    if correction is not None:
        groups = k // group_size
        sx = xq.view(m, groups, group_size).sum(-1, dtype=torch.int32).to(out_dtype)
        sx = sx * xs.to(out_dtype)
        out.addmm_(sx, correction.to(out_dtype))
    return out.reshape(*x.shape[:-1], n)
```

```python
def _dtype_code(dtype: torch.dtype) -> int:
    import comfy_kitchen.backends.cuda as cb
    return cb.DTYPE_TO_CODE.get(dtype, cb.DTYPE_TO_CODE[torch.bfloat16])


def _code_dtype(code: int) -> torch.dtype:
    import comfy_kitchen.backends.cuda as cb
    for dtype, value in cb.DTYPE_TO_CODE.items():
        if value == code:
            return dtype
    return torch.bfloat16


@torch.library.custom_op("seedvr2::w4a8_linear", mutates_args=())
def _w4a8_linear_op(
    x: torch.Tensor,
    qdata: torch.Tensor,
    s_rel: torch.Tensor,
    s_channel: Optional[torch.Tensor],
    codebook: Optional[torch.Tensor],
    correction: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    group_size: int,
    convrot_groupsize: int,
    out_dtype_code: int,
) -> torch.Tensor:
    """Opaque ConvRot W4A8 GEMM for torch.compile.

    The kernel launches a CUDA extension and cannot be traced. Registering it
    as a custom op makes Dynamo keep it as one graph node and call the real
    kernel at runtime, instead of tracing into __dlpack__/FakeTensor.
    """
    return _efficient_w4a8_linear(
        x, qdata, s_rel, s_channel,
        codebook=codebook, correction=correction, bias=bias,
        group_size=group_size, convrot_groupsize=convrot_groupsize,
        out_dtype=_code_dtype(out_dtype_code),
    )


@_w4a8_linear_op.register_fake
def _w4a8_linear_fake(
    x, qdata, s_rel, s_channel, codebook, correction, bias,
    group_size, convrot_groupsize, out_dtype_code,
):
    return torch.empty(
        (*x.shape[:-1], qdata.shape[0]),
        dtype=_code_dtype(out_dtype_code),
        device=x.device,
    )
```

`Linear` after the change:

```python
    class Linear(_BaseLinear):
        def forward(self, input, *args, **kwargs):
            if (
                isinstance(input, torch.Tensor)
                and getattr(self, "quant_format", None) in ("asym_w4a8_int8", "w4a8")
                and not getattr(self, "_full_precision_mm", False)
                and input.dtype not in (torch.float16, torch.bfloat16)
            ):
                input = input.to(dtype=_act_dtype)
            return super().forward(input, *args, **kwargs)

        def _forward(self, input, weight, bias):
            # __W4A8_SELF_FORWARD__: run the W4A8 linear with OUR OWN convrot
            # kernel, independent of comfy core's W4A8 layout dispatch. Core's
            # forward_comfy_cast_weights already streamed the weight onto
            # input.device (DisTorch2 offload), so offload is preserved; only the
            # compute is replaced.
            p = getattr(weight, "_params", None)
            if (
                type(weight).__name__ == "QuantizedTensor"
                and getattr(weight, "_layout_cls", None) == _LAYOUT
                and p is not None
            ):
                return _w4a8_linear_op(
                    input,
                    weight._qdata,
                    p.scale,
                    getattr(p, "s_channel", None),
                    getattr(p, "codebook", None),
                    getattr(p, "correction", None),
                    bias,
                    int(getattr(p, "group_size", 16)),
                    int(getattr(p, "convrot_groupsize", 256)),
                    _dtype_code(getattr(p, "orig_dtype", input.dtype)),
                )
            # Streamed/dequantized weight (non-quantized): regular linear.
            return torch.nn.functional.linear(input, weight, bias)
```

### 4.3 `src/core/model_configuration.py` — blockwise compile

```python
def _apply_blockwise_compile(model: torch.nn.Module, compile_args: Dict[str, Any],
                            debug: Optional['Debug'] = None) -> None:
    """Compile each block's pure forward while BlockSwap owns the device moves.

    BlockSwap moves a block in forward pre/post hooks, outside the module's
    forward. Compiling the whole model traces those hooks (and the W4A8
    QuantizedTensor.to() inside them), so the compile boundary is the block
    forward itself: every block and I/O component gets its own compiled
    forward, and the hooks stay eager around it.
    """
    actual = model.dit_model if hasattr(model, "dit_model") else model
    settings, _ = _configure_torch_compile(compile_args, "DiT", debug)
    targets = []
    blocks = getattr(actual, "blocks", None)
    if blocks is not None:
        targets.extend((f"block_{i}", block) for i, block in enumerate(blocks))
    for name, child in actual.named_children():
        if name != "blocks":
            targets.append((name, child))
    compiled = 0
    for name, module in targets:
        forward = module.forward
        if getattr(forward, "_seedvr2_blockwise_compiled", False):
            continue
        try:
            wrapped = torch.compile(forward, **settings)
            wrapped._seedvr2_blockwise_compiled = True
            module.forward = wrapped
            compiled += 1
        except Exception as e:
            if debug:
                debug.log(f"BlockSwap: torch.compile failed for {name}: {e}",
                          level="WARNING", category="setup", force=True)
    if debug:
        debug.log(f"BlockSwap: compiled {compiled} block/I/O forward(s) individually",
                  category="setup", force=True)
```

Compile branch in `apply_model_specific_config()`:

```python
        # Apply torch.compile after BlockSwap (only if not already compiled)
        # Check: model has _orig_mod attribute means it's already torch.compiled
        if hasattr(runner, '_dit_compile_args') and runner._dit_compile_args:
            if not hasattr(model, '_orig_mod'):
                if getattr(runner, '_blockswap_active', False):
                    _apply_blockwise_compile(model, runner._dit_compile_args, debug)
                else:
                    model = _apply_torch_compile(model, runner._dit_compile_args, "DiT", debug)
```

---

## 5. Meaning

### 5.1 Why a custom op is required

`torch.library.custom_op` declares to PyTorch that a function is one op whose internals must not be traced. Dynamo records the op as a graph node and uses the `register_fake` implementation only for shape/dtype. At runtime the real CUDA kernel is called.

This provides:

- no tracing into `__dlpack__` / FakeTensor data-pointer access
- the W4A8 GEMM remains one node in the compiled graph
- the same function is used in eager execution
- no need to give up compilation with `@torch._dynamo.disable`

### 5.2 Why hooks are required

`nn.Module` forward pre/post hooks run around `__call__`. Dynamo compiles `forward`; hooks stay in eager execution outside it.

This provides:

- `.to()` never enters the compiled forward
- `QuantizedTensor._handle_to` never receives a Proxy
- only the block computation is compiled
- BlockSwap's VRAM saving is preserved

### 5.3 Why blockwise compile is required

Compiling the whole model traces the block calls inside the model forward, including hooks. Under BlockSwap:

- each block forward = pure computation → compiled individually
- model forward = eager, schedules hooks and compiled blocks
- I/O components follow the same rule

This establishes the boundary: movement eager, computation compiled.

### 5.4 Measured results

- Minimal setup (real W4A8 layer + BlockSwap hooks + blockwise compile, two calls)
  - `RESULT OK (520, 12288) bfloat16 True True`
  - `maxdiff 0.0`
  - block final device `cpu`
- 3B W4A8 DiT + BlockSwap + compile + 1 step
  - `FULL DIT OK (2, 16, 16, 16) float32 True`
  - 69.25 s
- 7B W4A8 + BlockSwap 36/36 + compile (user log)
  - batch 1: 355 kernels, 440.6 s
  - batches 2–13: 0 new kernels, 19–20 s each
  - batch 14 (6/9-frame tail shape): 268 new kernels

### 5.5 Unverified / limits

- The full 7B + 36 blocks + `sageattn_2` + 50-step production run was not completed in this measurement. The 7B log reached batch 14/14 (355 kernels in batch 1 at 440.6 s, 0 new kernels in batches 2–13 at 19–20 s, 268 new kernels in batch 14) and ended during batch 14's compile; final output and Phase 3 were not observed.
- Blockwise compile compiles each block separately; first-run compile time can exceed a whole-model compile (not yet benchmarked).
- Movement stays eager, so BlockSwap PCIe transfer cost is not removed by compilation.
- `max_autotune_gemm` is not selected on GPUs below inductor's 68-SM threshold (RTX 5060 Ti has 36 SM); this is unchanged PyTorch behavior.
- ComfyUI must be restarted for Live changes to take effect.

---

## 6. Before / After

| Item | Before | After |
|---|---|---|
| BlockSwap movement | `self.to()` inside `wrapped_forward` | forward pre/post hooks |
| W4A8 GEMM | Dynamo traced the kernel internals | `seedvr2::w4a8_linear` custom op |
| Compile boundary | whole model | each block / I/O pure forward |
| Dynamo decorator | used in the superseded revision | not used |
| Phase 2 | failed with `TraceError` / `__dlpack__` | 3B DiT 1 step completed; 7B reached batch 14/14 |
