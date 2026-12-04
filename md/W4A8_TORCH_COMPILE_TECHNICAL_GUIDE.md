# W4A8 × torch.compile 技術解説書

対象リポジトリ: `ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT`
対象モデル: `seedvr2_7b_convrot_w4a8.safetensors`（W4A8 / `asym_w4a8_int8`）
対象機能: BlockSwap + torch.compile
最終修正 commit: `b900a2f`
作成日: 2026-12-04

---

## 0. 結論

W4A8 で torch.compile が動かなかった原因は、compile の設定値ではありません。**Dynamo に対して 2 つの契約が欠けていた**ことです。

1. **W4A8 の ConvRot GEMM を opaque な custom op として登録していなかった**
   → Dynamo が CUDA extension の内部（`__dlpack__`）まで trace し、FakeTensor で失敗。
2. **BlockSwap のデバイス搬移を compiled forward の外に置いていなかった**
   → Dynamo が `module.to()` を trace し、`QuantizedTensor._handle_to` の `Params` 再構築で `torch.fx.Proxy` を Python の `tuple()` が反復して失敗。

最終実装では、W4A8 GEMM を `torch.library.custom_op`、BlockSwap の搬移を forward pre/post hook、compile の境界を「各 block / I/O の純 forward」に置きました。`@torch._dynamo.disable` は使っていません。

---

## 1. エラーの内容

### 1.1 発生条件

- ComfyUI 0.47.1
- `comfy-kitchen==0.2.42`
- PyTorch 2.15.0+cu134
- DiT: `seedvr2_7b_convrot_w4a8.safetensors`
- BlockSwap: `blocks_to_swap=36`, `swap_io_components=True`, `offload_device=cpu`
- `torch.compile`: 有効（DiT）
- Phase 2（DiT upscaling）の最初の batch で失敗

### 1.2 第一のエラー（BlockSwap の搬移を trace した）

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

呼び出し側のスタック:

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

結果:

```
Error in Phase 2 (Upscaling): TraceError: Proxy object cannot be iterated.
[ERROR] !!! Exception during processing !!!
[INFO] Prompt executed in 366.90 seconds
```

### 1.3 第二のエラー（第一を塞いだ後に露出した）

BlockSwap の搬移を graph から外した後、W4A8 の kernel 自体を Dynamo が trace して次で失敗しました。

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

つまり、

- 第一の失敗 = **BlockSwap の `.to()` が graph に入った**
- 第二の失敗 = **W4A8 の CUDA kernel が graph に入った**

の 2 段階でした。どちらも「Dynamo に trace されてはいけないもの」を trace した結果です。

---

## 2. 本質的な原因

### 2.1 Dynamo の前提

`torch.compile` の Dynamo は、Python の forward を bytecode レベルで追跡し、tensor 演算を FX graph に変換します。このとき:

- 引数やモジュールパラメータは `torch.fx.Proxy` / FakeTensor として扱われる
- Python の制御構文（`if`, `for`, `tuple()`, `len()` など）は **実値**として評価される
- CUDA extension の内部や、data pointer を要求する処理は trace できない

W4A8 と BlockSwap は、この 3 つの前提すべてに触れていました。

### 2.2 第一の原因: `module.to()` を forward 内で呼んでいた

BlockSwap は「block を GPU に載せる → forward → CPU に戻す」を `wrapped_forward` 内で行っていました。

```
if current_device != target_device:
    self.to(model.main_device, non_blocking=False)
output = original_forward(*args, **kwargs)
self.to(model.offload_device, non_blocking=False)
```

Dynamo は `self.to()` を辿り、`nn.Module.to()` → `_apply()` → `comfy.ops._quantized_apply()` に入ります。`_quantized_apply` は各 parameter に対して `fn(param)` を呼び、`fn` は `t.to(device, dtype, non_blocking)` です。

W4A8 の weight は `QuantizedTensor` なので、`t.to()` は `QuantizedTensor.__torch_dispatch__` → `_handle_to()` に到達します。`_handle_to` は device 変更時に:

```
new_qdata = qt._qdata.to(device=target_device)
new_params = qt._params.to_device(target_device)
...
return qt._copy_with(qdata=new_qdata, params=new_params, clone_params=False)
```

`_copy_with` は `Params` を再構築し、`Params.__post_init__` が `_validate_tensor_fields()` を呼びます。W4A8 の `_validate_tensor_fields` は:

```
if tuple(self.scale.shape) != expected_scale_shape:
```

を実行します。Dynamo の trace 中、`self.scale` は `torch.fx.Proxy` です。`tuple(Proxy)` は `Proxy.__iter__` を呼び、`TraceError: Proxy object cannot be iterated` になります。

**本質**: デバイス搬移は I/O の副作用であり、計算グラフの一部ではありません。それを forward 内に置いたため、Dynamo が「計算」として trace しました。

### 2.3 第二の原因: カスタム CUDA kernel を opaque にしていなかった

W4A8 の GEMM は `_efficient_w4a8_linear` が `comfy_kitchen` の `quantize_int8_rowwise_convrot64` と `w4a8_codebook_gemm_chunked` を呼ぶ実装です。これは CUDA extension で、`_wrap_for_dlpack` が `tensor.__dlpack__(stream=-1)` を要求します。

Dynamo の trace 中、tensor は FakeTensor です。FakeTensor は実データを持たないため、`__dlpack__` は `Cannot access data pointer` で失敗します。

**本質**: CUDA kernel は Dynamo が内部まで trace できる対象ではありません。`torch.library.custom_op` として登録し、Dynamo には 1 つの graph node として見せ、実行時に本物の kernel を呼ぶ必要があります。

### 2.4 第三の原因: compile の境界が「モデル全体」だった

`torch.compile(model)` は `CompatibleDiT` 全体を包みます。BlockSwap の `wrapped_forward` もその中に入るため、搬移の `.to()` が graph に入ります。

**本質**: compile の境界は「純計算」に置かなければなりません。BlockSwap の搬移は eager、block の forward は compiled、モデル全体の forward は eager で block を呼ぶ、という構造が必要でした。

### 2.5 ComfyUI 更新との関係

実測環境は ComfyUI 0.47.1（2026-12-02）と `comfy-kitchen 0.2.42`（2026-12-03 インストール）です。W4A8 の `_validate_tensor_fields` と `_handle_to` の経路、および `__dlpack__` を要求する kernel 経路が、この組み合わせで顕在化しました。

旧版 `comfy_kitchen` を保持していないため「0.2.42 がこの検証を新規追加した」とまでは実測で断定できません。確実に言えるのは、**現在の 0.47.1 + 0.2.42 で、BlockSwap の搬移と W4A8 kernel が Dynamo に trace されると上記 2 つのエラーになる**ことです。

---

## 3. 新規作成・修正したファイル

| 種別 | ファイル | 内容 |
|---|---|---|
| 修正 | `src/optimization/blockswap.py` | forward 差し替えを廃止し、forward pre/post hook で搬移。cleanup を hook 解除に変更 |
| 修正 | `src/optimization/w4a8_native_ops.py` | `_efficient_w4a8_linear` の `@torch._dynamo.disable` を削除。`seedvr2::w4a8_linear` custom op と fake 実装を追加。`Linear._forward` を custom op 経由に変更 |
| 修正 | `src/core/model_configuration.py` | BlockSwap 有効時は `_apply_blockwise_compile()` で各 block / I/O の純 forward を個別に compile |
| 新規 | なし | 既存 3 ファイルの修正のみ |

commit: `b900a2f` — `fix(compile): compile block forwards individually with BlockSwap and register W4A8 GEMM as a custom op`

> 注: それ以前の commit `88dfa4a` は `@torch._dynamo.disable` で搬移と kernel を graph から外した誤った版です。`b900a2f` が最終版で、`88dfa4a` の disable は除去されています。

---

## 4. 新規作成・修正したコード全文

### 4.1 `src/optimization/blockswap.py` — hook による搬移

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

`cleanup_blockswap()` の変更部分（hook 解除）:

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

`_efficient_w4a8_linear`（変更点: `@torch._dynamo.disable` を削除。関数体は既存のまま）:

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

`Linear` の変更後全文:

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

`apply_model_specific_config()` の compile 分岐:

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

## 5. その意味

### 5.1 なぜ custom op が必要か

`torch.library.custom_op` は、PyTorch に対して「この関数は 1 つの op であり、内部は trace しない」と宣言する仕組みです。Dynamo は op を graph node として記録し、`register_fake` の実装で shape/dtype だけを決めます。実行時には本物の CUDA kernel が呼ばれます。

これにより:

- `__dlpack__` / FakeTensor の data pointer 要求を trace しない
- compile 図に W4A8 GEMM が 1 ノードとして残る
- eager 実行時も同じ関数が使える
- `@torch._dynamo.disable` のように「compile を諦める」必要がない

### 5.2 なぜ hook が必要か

`nn.Module` の forward pre/post hook は、`__call__` の前後で実行されます。Dynamo が compile するのは `forward` であり、hook はその外側の eager 実行です。

これにより:

- `.to()` は compiled forward に入らない
- `QuantizedTensor._handle_to` が Proxy を受け取らない
- block の計算だけが compile 対象になる
- BlockSwap の VRAM 節約はそのまま維持される

### 5.3 なぜ blockwise compile か

モデル全体を compile すると、モデル forward 内の block 呼び出し（hooks を含む）まで trace されます。BlockSwap 時は:

- 各 block の `forward` = 純計算 → 個別に compile
- モデル forward = eager で hooks と compiled block を呼ぶ
- I/O component も同じ扱い

これで「搬移は eager、計算は compile」という境界が成立します。

### 5.4 実測結果

- 最小構成（実 W4A8 層 + BlockSwap hooks + blockwise compile、2 回呼び出し）
  - `RESULT OK (520, 12288) bfloat16 True True`
  - `maxdiff 0.0`
  - block の最終 device は `cpu`
- 3B W4A8 DiT 全体 + BlockSwap + compile + 1 step
  - `FULL DIT OK (2, 16, 16, 16) float32 True`
  - 69.25 s

### 5.5 未検証・制約

- 7B W4A8 + 36 blocks + `sageattn_2` + 50 steps の実運用は未実行。
- blockwise compile は block ごとに compile するため、初回の compile 時間はモデル全体 compile より長くなる可能性がある（未測定）。
- 搬移は eager のため、BlockSwap の PCIe 転送コストは compile では消えない。
- ComfyUI を再起動しないと Live の変更は反映されない。

---

## 6. 変更前後の比較（要約）

| 項目 | 変更前 | 変更後 |
|---|---|---|
| BlockSwap の搬移 | `wrapped_forward` 内の `self.to()` | forward pre/post hook |
| W4A8 GEMM | Dynamo が kernel 内部まで trace | `seedvr2::w4a8_linear` custom op |
| compile 境界 | モデル全体 | 各 block / I/O の純 forward |
| `@torch._dynamo.disable` | 使用（誤版） | 不使用 |
| Phase 2 | `TraceError` / `__dlpack__` で失敗 | 3B DiT 1 step で完走 |
