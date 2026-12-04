"""
SeedVR2 W4A8 (asym_w4a8_int8) native inference via ComfyUI comfy.ops construction-time injection.

W4A8 safetensors carry ``comfy_quant`` (format ``asym_w4a8_int8``) plus
``weight_s_rel`` (FP8 per-group scale) and ``weight_s_channel`` (FP32 per-channel scale).
Native VRAM-saving load requires Linear modules that already implement
``_load_from_state_dict`` → ``comfy.ops._load_quantized_module`` at
``load_state_dict`` time. That is provided directly by ``comfy.ops.mixed_precision_ops``
using ComfyUI's native AsymW4A8Int8Layout (QUANT_ALGOS["asym_w4a8_int8"]).
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

import numpy as np
import torch


def checkpoint_is_w4a8(checkpoint_path: Optional[str]) -> bool:
    """True if safetensors has at least one ``*.comfy_quant`` with format asym_w4a8_int8."""
    if not checkpoint_path:
        return False
    path = str(checkpoint_path)
    if not (path.endswith(".safetensors") or path.endswith(".sft")):
        return False
    if not os.path.isfile(path):
        return False
    try:
        from safetensors import safe_open
    except ImportError:
        return False
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.endswith(".comfy_quant"):
                    continue
                raw = f.get_tensor(key)
                if raw.dtype != torch.uint8:
                    continue
                conf = json.loads(raw.numpy().tobytes())
                fmt = conf.get("format", "")
                if fmt in ("asym_w4a8_int8", "w4a8"):
                    return True
    except Exception:
        return False
    return False


def _mark_dit_locked(o):
    """Wrap an ops.Linear so quantized weights get flagged as locked.

    The flag stops comfy_kitchen.QuantizedTensor from silently fp16-expanding
    the weight on any unimplemented op (see base.py). Only INT8/NVFP4/W4A8 packed
    weights (int8/uint8 storage) opt in; VAE and other models never do.
    """
    import torch as _t
    class _LockedLinear(o):
        def forward(self, input, *args, **kwargs):
            w = getattr(self, 'weight', None)
            try:
                d = getattr(w, '_qdata', None)
                if d is not None and getattr(d, 'dtype', None) in (_t.int8, _t.uint8):
                    w._dit_quant_locked = True
            except Exception:
                pass
            return super().forward(input, *args, **kwargs)
    return _LockedLinear


def get_w4a8_mixed_precision_ops(compute_dtype: torch.dtype = torch.float16) -> Any:
    """
    Return comfy.ops mixed-precision operations for W4A8 DiT loads.

    Loader approach adopted from starsFriday/ComfyUI-W4A8-Loader (nodes.py):
    instead of relying on comfy.ops._load_quantized_module, each W4A8 Linear
    implements its own ``_load_from_state_dict`` that pops ``comfy_quant`` and the
    companion tensors (weight_s_rel / weight_s_channel / weight_codebook /
    weight_correction) and builds the QuantizedTensor directly. Non-W4A8 layers
    fall through to the parent path unchanged.
    """
    import json as _json
    import comfy.ops as comfy_ops
    import comfy.quant_ops as comfy_quant_ops

    _FORMAT = "asym_w4a8_int8"
    _LAYOUT = "AsymW4A8Int8Layout"

    from comfy_kitchen.tensor import AsymW4A8Int8Layout as _Layout
    comfy_quant_ops.register_layout_class(_LAYOUT, _Layout)
    # __W4A8_SELF__: do NOT overwrite the GLOBAL QUANT_ALGOS entry. ComfyUI core
    # ships its own native asym_w4a8_int8 registry entry (parameters={weight_scale});
    # overwriting it pollutes the shared registry and makes core's own
    # _load_quantized_module register duplicate companion params (extra resident
    # memory). The self loader below builds the QuantizedTensor itself and does
    # not need the overwrite.

    def _decode(value):
        return _json.loads(value.detach().cpu().numpy().tobytes())

    # __W4A8_EFFICIENT_FORWARD__: install the W4A8-only memory-efficient forward
    # before the layers are created, so every W4A8 linear uses it in Phase 2.
    install_efficient_w4a8_forward()

    base_ops = comfy_ops.mixed_precision_ops(
        quant_config={},
        compute_dtype=compute_dtype,
        full_precision_mm=False,
        disabled=[],
    )

    class W4A8Operations(base_ops):
        class Linear(base_ops.Linear):
            def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs):
                config_key = f"{prefix}comfy_quant"
                config_value = state_dict.get(config_key)
                if config_value is None or _decode(config_value).get("format") != _FORMAT:
                    return super()._load_from_state_dict(
                        state_dict, prefix, local_metadata, strict,
                        missing_keys, unexpected_keys, error_msgs)

                config = _decode(state_dict.pop(config_key))
                weight_key = f"{prefix}weight"
                weight = state_dict.pop(weight_key, None)
                if weight is None:
                    raise ValueError(f"Missing W4A8 weight for layer {prefix.rstrip('.')}")

                device = self.factory_kwargs["device"]
                compute_dtype = self.factory_kwargs["dtype"]
                loaded_keys = [config_key, weight_key]

                def pop_required(name, dtype=None):
                    key = f"{prefix}{name}"
                    value = state_dict.pop(key, None)
                    if value is None:
                        raise ValueError(f"Missing W4A8 tensor {key}")
                    loaded_keys.append(key)
                    value = value.to(device=device)
                    if dtype is not None and value.dtype != dtype:
                        value = value.view(dtype)
                    return value

                def pop_optional(name):
                    key = f"{prefix}{name}"
                    value = state_dict.pop(key, None)
                    if value is not None:
                        loaded_keys.append(key)
                        value = value.to(device=device)
                    return value

                params_config = config.get("params", {})
                if not isinstance(params_config, dict):
                    params_config = {}
                params = _Layout.Params(
                    scale=pop_required("weight_s_rel", torch.float8_e4m3fn),
                    s_channel=pop_required("weight_s_channel"),
                    correction=pop_optional("weight_correction"),
                    codebook=pop_optional("weight_codebook"),
                    group_size=int(config.get("group_size", params_config.get("group_size", 16))),
                    convrot_groupsize=int(config.get(
                        "convrot_groupsize", params_config.get("convrot_groupsize", 256))),
                    orig_dtype=compute_dtype,
                    orig_shape=self._orig_shape,
                )
                self.quant_format = _FORMAT
                self.layout_type = _LAYOUT
                # __W4A8_INT8_PARITY__: match core's _dit_quant_lock behavior -
                # quantized DiT weight must never fall back to full-precision mm.
                self._full_precision_mm_config = False
                self._full_precision_mm = False
                self.weight = torch.nn.Parameter(
                    comfy_quant_ops.QuantizedTensor(
                        weight.to(device=device, dtype=torch.int8), _LAYOUT, params),
                    requires_grad=False,
                )
                # __W4A8_OFFLOAD__: do NOT set comfy_cast_weights here. DisTorch2
                # sets it itself (apply_distorch2_placement) for the modules it
                # places on the donor device; pre-setting it in the loader would
                # pre-empt / override that placement decision. We leave device
                # placement entirely to DisTorch2, exactly like INT8.

                torch.nn.Module._load_from_state_dict(
                    self, state_dict, prefix, local_metadata, strict,
                    missing_keys, unexpected_keys, error_msgs)
                for key in loaded_keys:
                    if key in missing_keys:
                        missing_keys.remove(key)

    ops = W4A8Operations
    _BaseLinear = ops.Linear
    _act_dtype = compute_dtype if compute_dtype in (torch.float16, torch.bfloat16) else torch.float16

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

    ops.Linear = _mark_dit_locked(Linear)
    return ops

# ============================================================================
# W4A8 memory-efficient forward (__W4A8_EFFICIENT_FORWARD__)
# ----------------------------------------------------------------------------
# The stock comfy_kitchen cuda ``w4a8_int8_linear`` (convrot path) unconditionally
# preallocates ``xq = torch.empty(m, k, int8)`` and then, on the fast_act branch,
# REASSIGNS xq/xs from ``quantize_int8_rowwise_convrot64`` - the preallocated
# m*k int8 buffer (1.06 GiB at m=92664,k=12288; 0.28 GiB at k=3072) is never used.
# INT8 (``int8_linear``) does not do this, so W4A8 wastes ~1 GiB per large linear
# during SeedVR2 Phase 2 and can overflow VRAM. Measured bit-exact vs the stock
# chunked path (max abs diff 0.0).
#
# This module (W4A8-only) installs a dedicated forward that skips the unused
# prealloc and otherwise runs the identical fused-convrot-quant + chunked-gemm
# path. distorch2 / INT8 / NVFP4 code paths are untouched.
_W4A8_EFF_INSTALLED = False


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


def install_efficient_w4a8_forward() -> bool:
    """Route the W4A8 layout's linear op through the efficient forward. Idempotent."""
    global _W4A8_EFF_INSTALLED
    if _W4A8_EFF_INSTALLED:
        return True
    try:
        import comfy_kitchen.tensor.w4a8_int8 as _tw
        import comfy_kitchen.backends.cuda as _cb
        if not hasattr(_cb, "_stock_w4a8_int8_linear"):
            _cb._stock_w4a8_int8_linear = _cb.w4a8_int8_linear
        _stock = _tw.w4a8_int8_linear

        def _patched(*args, **kwargs):
            try:
                return _efficient_w4a8_linear(*args, **kwargs)
            except Exception:
                return _stock(*args, **kwargs)

        _patched._seedvr2_efficient = True
        _tw.w4a8_int8_linear = _patched
        _W4A8_EFF_INSTALLED = True
        return True
    except Exception:
        return False


def prepare_w4a8_state_dict_for_comfy_ops(state: dict) -> dict:
    """
    Prepare state_dict for W4A8 (asym_w4a8_int8) loading under ComfyUI comfy.ops._load_quantized_module.

    1. Moves ``*.comfy_quant`` tensors to CPU in-place so .numpy().tobytes() works.
    2. Ensures ``weight`` tensor is stored as torch.int8 storage.
    3. Ensures ``weight_s_rel`` is available (aliasing from ``weight_scale`` if present).
    4. Ensures ``weight_s_channel`` is available (1D [N] per-channel scale).
    """
    for key in list(state.keys()):
        if key.endswith(".comfy_quant"):
            val = state[key]
            if torch.is_tensor(val):
                val_cpu = val.cpu()
                try:
                    cq_dict = json.loads(val_cpu.numpy().tobytes())
                    modified = False
                    if cq_dict.get("format") in ("asym_w4a8_int8", "w4a8"):
                        if not cq_dict.get("convrot", False):
                            cq_dict["convrot"] = True
                            modified = True
                        if "convrot_groupsize" not in cq_dict:
                            cq_dict["convrot_groupsize"] = 256
                            modified = True
                        params = cq_dict.get("params")
                        if not isinstance(params, dict):
                            params = {}
                            cq_dict["params"] = params
                            modified = True
                        if not params.get("convrot", False):
                            params["convrot"] = True
                            modified = True
                        if "convrot_groupsize" not in params:
                            params["convrot_groupsize"] = 256
                            modified = True
                        if "group_size" not in params:
                            params["group_size"] = 16
                            modified = True
                        if modified:
                            new_bytes = json.dumps(cq_dict).encode("utf-8")
                            val_cpu = torch.from_numpy(np.frombuffer(new_bytes, dtype=np.uint8).copy())
                except Exception:
                    pass
                state[key] = val_cpu

            prefix = key[:-len(".comfy_quant")]
            w_key = f"{prefix}.weight"

            # Ensure weight is int8
            if w_key in state and torch.is_tensor(state[w_key]):
                w_t = state[w_key]
                if w_t.dtype == torch.uint8:
                    state[w_key] = w_t.view(torch.int8)

            # Ensure weight_s_rel is present
            s_rel_key = f"{prefix}.weight_s_rel"
            s_alt_key = f"{prefix}.weight_scale"
            if s_rel_key not in state and s_alt_key in state:
                state[s_rel_key] = state[s_alt_key]

            # Ensure weight_s_channel is present (1D shape (N,) as required by comfy_kitchen AsymW4A8Int8Layout)
            s_ch_key = f"{prefix}.weight_s_channel"
            if s_ch_key not in state and w_key in state:
                out_features = state[w_key].shape[0]
                state[s_ch_key] = torch.ones((out_features,), dtype=torch.float32)
            elif s_ch_key in state and torch.is_tensor(state[s_ch_key]) and state[s_ch_key].ndim == 2:
                # Squeeze (N, 1) to (N,) to match comfy_kitchen AsymW4A8Int8Layout expected shape (n,)
                state[s_ch_key] = state[s_ch_key].squeeze(-1)

    return state
