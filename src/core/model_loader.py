"""
Model Weight Loading for SeedVR2

This module handles all weight loading operations for DiT and VAE models:
- Loading state dictionaries from SafeTensors and PyTorch files
- Materializing models from meta device to target device
- Applying weights with dtype conversion
- Meta buffer initialization for non-persistent buffers

Key Features:
- Support for .safetensors and .pth files
- Memory-efficient loading with meta device initialization
- Native quantized (INT8 / NVFP4 / W4A8) weight handling with optimal performance
- Automatic dtype conversion for compatibility
- Meta buffer initialization post-materialization

Main Functions:
- load_quantized_state_dict: Load state dict from checkpoint file
- materialize_model: Move model from meta device and load weights
- prepare_model_structure: Create model structure on meta device

Quantized Packs:
- _set_parameter_on_meta_model: Set parameter on meta device model
- _set_parameter_on_materialized_model: Set parameter on materialized model
- _navigate_to_parameter: Navigate to module containing parameter

Meta Buffer Initialization:
- initialize_meta_buffers: Initialize meta buffers with timing wrapper
- initialize_meta_buffers_impl: Initialize non-persistent buffers on target device

Standard Loading:
- _load_model_weights: Orchestrate weight loading process
- _load_standard_weights: Apply SafeTensors/PyTorch weights
- _convert_state_dtype: Convert weight dtypes
- _log_weight_stats: Log weight statistics

This module is used by model_configuration for weight loading during materialization.
"""

import os
import torch
from omegaconf import OmegaConf
from typing import Dict, Any, Optional

# Import SafeTensors with fallback
try:
    from safetensors.torch import load_file as load_safetensors_file
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False

from .infer import VideoDiffusionInfer
from ..common.config import create_object
from ..optimization.int8_native_ops import (
    checkpoint_is_hswq_int8,
    get_hswq_mixed_precision_ops,
    patch_ops_factory_device,
    prepare_hswq_state_dict_for_comfy_ops,
)
from ..optimization.nvfp4_native_ops import (
    checkpoint_is_nvfp4,
    get_nvfp4_mixed_precision_ops,
)
from ..optimization.w4a8_native_ops import (
    checkpoint_is_w4a8,
    get_w4a8_mixed_precision_ops,
    prepare_w4a8_state_dict_for_comfy_ops,
)

def _dit_comfy_quant_ops(checkpoint_path: Optional[str], compute_dtype: torch.dtype):
    """
    Construction-time comfy.ops for DiT packs that use comfy_quant markers.

    INT8 (int8_tensorwise), NVFP4, and W4A8 share the same injection requirement:
    mixed_precision Linear must exist before load_state_dict so
    _load_quantized_module keeps QuantizedTensor (VRAM savings).
    """
    if not checkpoint_path:
        return None
    if checkpoint_is_w4a8(checkpoint_path):
        return get_w4a8_mixed_precision_ops(compute_dtype)
    if checkpoint_is_nvfp4(checkpoint_path):
        return get_nvfp4_mixed_precision_ops(compute_dtype)
    if checkpoint_is_hswq_int8(checkpoint_path):
        return get_hswq_mixed_precision_ops(compute_dtype)
    return None


def _dit_needs_comfy_quant_prep(checkpoint_path: Optional[str]) -> bool:
    if not checkpoint_path:
        return False
    return (
        checkpoint_is_w4a8(checkpoint_path)
        or checkpoint_is_nvfp4(checkpoint_path)
        or checkpoint_is_hswq_int8(checkpoint_path)
    )

from ..utils.constants import get_script_directory

# Get script directory for config paths
script_directory = get_script_directory()


def load_quantized_state_dict(checkpoint_path: str, device: torch.device = torch.device("cpu"),
                              debug: Optional['Debug'] = None) -> Dict[str, torch.Tensor]:
    """
    Load model state dict from checkpoint with support for multiple formats.
    
    Handles .safetensors and .pth files.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Target device for tensor placement (torch.device object, defaults to CPU)
        debug: Optional Debug instance for logging
        
    Returns:
        dict: State dictionary loaded with appropriate format handler
        
    Notes:
        - SafeTensors files use optimized loading with direct device placement
        - PyTorch files use memory-mapped loading to reduce RAM usage
    """
    device_str = str(device)
    
    if checkpoint_path.endswith('.safetensors'):
        if not SAFETENSORS_AVAILABLE:
            error_msg = (
                f"Cannot load {os.path.basename(checkpoint_path)}\n"
                f"SafeTensors library is required but not installed.\n"
                f"Please install it with: pip install safetensors"
            )
            if debug:
                debug.log(error_msg, level="ERROR", category="dit", force=True)
                debug.log("This is a one-time installation that will enable loading of .safetensors files", 
                         level="INFO", category="info", force=True)
            raise ImportError(error_msg)
        
        # Try direct device loading first (optimal path)
        try:
            state = load_safetensors_file(checkpoint_path, device=device_str)
        except RuntimeError as e:
            # MPS allocator fallback: some PyTorch/macOS versions have issues with
            # direct MPS loading (allocation failures, watermark errors, etc.)
            error_msg = str(e).lower()
            is_mps_alloc_error = device.type == "mps" and any(
                keyword in error_msg for keyword in ["watermark", "allocat", "memory"]
            )
            
            if is_mps_alloc_error:
                # Transparent fallback - only log if debug enabled
                if debug:
                    debug.log("Using CPU intermediate loading for MPS compatibility", 
                            category="info", indent_level=1)
                state = load_safetensors_file(checkpoint_path, device="cpu")
                # Tensors will be moved to MPS during model.load_state_dict()
            else:
                # Re-raise if it's a different error (file corruption, etc.)
                raise

    elif checkpoint_path.endswith('.pth'):
        state = torch.load(checkpoint_path, map_location=device_str, mmap=True, weights_only=True)
    else:
        raise ValueError(f"Unsupported checkpoint format. Expected .safetensors or .pth, got: {checkpoint_path}")
    
    return state


def _reject_unsupported_dit_precision(checkpoint_path: Optional[str]) -> None:
    if not checkpoint_path:
        return
    name = os.path.basename(str(checkpoint_path)).lower()
    if "fp16" in name or "fp8" in name:
        raise ValueError(
            f"Unsupported DiT precision: {os.path.basename(str(checkpoint_path))}. "
            "This build supports ConvRot INT8, NVFP4 and W4A8 packs only; "
            "FP16, FP8 and GGUF checkpoints are removed."
        )


def prepare_model_structure(
    runner: VideoDiffusionInfer,
    model_type: str,
    checkpoint_path: str,
    config: OmegaConf,
    debug: 'Debug',
    block_swap_config: Optional[Dict[str, Any]] = None
) -> VideoDiffusionInfer:
    """
    Prepare model structure on meta device without loading weights.
    This uses zero memory as meta device doesn't allocate real memory.
    
    Args:
        runner: VideoDiffusionInfer instance
        model_type: "dit" or "vae"
        checkpoint_path: Path to checkpoint (stored for later loading)
        config: Model configuration
        debug: Debug instance for logging (required)
        block_swap_config: BlockSwap config (stored for DiT, optional)
        
    Returns:
        runner: Updated runner with model structure on meta device
    """
    if debug is None:
        raise ValueError(f"Debug instance required for prepare_model_structure")
    
    is_dit = (model_type == "dit")
    if is_dit:
        # The DisTorch2 loader accepts every precision because its purpose is to host a
        # model that does not fit in VRAM in system RAM. The plain DiT loaders keep
        # rejecting FP16/FP8 packs so this fork stays ConvRot INT8 / NVFP4 / W4A8 only.
        _d2 = getattr(runner, '_dit_distorch2', None)
        _distorch2_active = bool(isinstance(_d2, dict) and _d2.get('enabled'))
        if not _distorch2_active:
            _reject_unsupported_dit_precision(checkpoint_path)
    model_type_upper = "DiT" if is_dit else "VAE"
    model_config = config.dit.model if is_dit else config.vae.model
    
    # Always create on meta device for zero memory usage
    debug.log(f"Creating {model_type_upper} model structure on meta device", 
             category=model_type, force=True)
    debug.start_timer(f"{model_type}_structure")

    # comfy_quant packs (INT8 / NVFP4) need construction-time mixed_precision_ops
    # so load_state_dict hits _load_quantized_module (not post-load Linear replace).
    create_kwargs = {}
    if is_dit:
        # compute_dtype MUST come from the runner's pipeline compute dtype.
        # Hardcoding float16 here is the original defect: it forced every
        # non-quantized DiT param to fp16 and tagged QuantizedTensor logical
        # dtype as fp16, so comfy cast_bias_weight dequantized (fp16-expanded)
        # weights whenever activations were bf16. Quantized DiT => no fp16.
        _compute_dtype_override = getattr(runner, '_compute_dtype', None)
        if _compute_dtype_override is None and getattr(runner, 'config', None) is not None:
            _dtype_str = getattr(getattr(runner.config, 'dit', None), 'dtype', None)
            if _dtype_str:
                _compute_dtype_override = getattr(torch, str(_dtype_str), None)
        if _compute_dtype_override is None:
            _compute_dtype_override = torch.bfloat16
        runner._dit_compute_dtype_override = _compute_dtype_override
        ops = _dit_comfy_quant_ops(checkpoint_path, _compute_dtype_override)
        if ops is not None:
            create_kwargs["operations"] = ops
            if checkpoint_is_w4a8(checkpoint_path):
                fmt = "W4A8"
            elif checkpoint_is_nvfp4(checkpoint_path):
                fmt = "NVFP4"
            else:
                fmt = "INT8"
            debug.log(
                f"{fmt} detected: injecting comfy.ops.mixed_precision_ops at DiT construction",
                category=model_type,
                force=True,
            )
    
    with torch.device("meta"):
        model = create_object(model_config, **create_kwargs)
    
    debug.end_timer(f"{model_type}_structure", f"{model_type_upper} structure created")
    
    # Store model and config for later materialization
    if is_dit:
        runner.dit = model
        runner._dit_checkpoint = checkpoint_path
        runner._dit_block_swap_config = block_swap_config
        runner._dit_distorch2 = getattr(runner, '_dit_distorch2', None)
        runner._dit_comfy_quant_native = bool(create_kwargs)
    else:
        runner.vae = model  
        runner._vae_checkpoint = checkpoint_path
    
    return runner


def materialize_model(runner: VideoDiffusionInfer, model_type: str, device: torch.device, 
                     config: OmegaConf, debug: 'Debug') -> None:
    """
    Materialize model weights from checkpoint to memory.
    Call this right before the model is needed.
    
    Args:
        runner: Runner with model structure on meta device
        model_type: "dit" or "vae"
        device: Target device for inference (torch.device object)
        config: Full configuration
        debug: Debug instance
    """
    if debug is None:
        raise ValueError(f"Debug instance required for materialize_model")
        
    is_dit = (model_type == "dit")
    model_type_upper = "DiT" if is_dit else "VAE"
    
    # Get model and checkpoint path
    if is_dit:
        model = runner.dit
        checkpoint_path = runner._dit_checkpoint
        block_swap_config = runner._dit_block_swap_config
        override_dtype = getattr(runner, '_dit_dtype_override', None)
    else:
        model = runner.vae
        checkpoint_path = runner._vae_checkpoint
        block_swap_config = None
        override_dtype = getattr(runner, '_vae_dtype_override', None)
    
    # Check if already materialized
    if model is None:
        debug.log(f"No {model_type_upper} model structure found", level="WARNING", category=model_type, force=True)
        return
    param_device = next(model.parameters()).device
    if param_device.type != 'meta':
        debug.log(f"{model_type_upper} already materialized on {model.device}", category=model_type)
        return
    
    # Determine target device for materialization
    offload_device_str = None
    if hasattr(runner, f'_{model_type}_offload_device'):
        offload_device_str = getattr(runner, f'_{model_type}_offload_device')

    # If offload_device is set and not "none", materialize to offload device
    if offload_device_str and offload_device_str != "none":
        target_device = torch.device(offload_device_str)
        offload_reason = " (offload device)"
    else:
        # Otherwise materialize to inference device
        target_device = device
        offload_reason = ""
    
    # Start materialization
    debug.start_timer(f"{model_type}_materialize")
    
    # Load weights (this materializes from meta to target device)
    model = _load_model_weights(model, checkpoint_path, target_device, True,
                               model_type_upper, offload_reason, debug, override_dtype) 
   
    # DisTorch2 placement (DiT only): host a whole quantized (INT8/NVFP4) DiT in
    # system RAM per the upstream comfyui-multigpu allocation string, then stream
    # per-block during forward. Applied BEFORE BlockSwap/compile wiring.
    if is_dit:
        _d2 = getattr(runner, '_dit_distorch2', None)
        if _d2 and _d2.get('enabled'):
            try:
                from .distorch2_placement import apply_distorch2_placement
                apply_distorch2_placement(
                    model,
                    _d2.get('allocation_string', ''),
                    debug,
                    virtual_vram_gb=float(_d2.get('virtual_vram_gb', 0.0) or 0.0),
                    donor_device=str(_d2.get('donor_device', 'cpu')),
                    compute_device=str(getattr(runner, '_dit_device', device) or device),
                    blockswap_active=bool(
                        block_swap_config and (
                            block_swap_config.get("blocks_to_swap", 0) > 0
                            or block_swap_config.get("swap_io_components", False)
                        )
                    ),
                )
            except Exception as _e:
                debug.log(
                    f"DisTorch2 placement failed: {_e}", level="ERROR",
                    category="dit", force=True,
                )
                raise

    # Apply model-specific configurations (includes BlockSwap and torch.compile)
    # Import here to avoid circular dependency 
    from .model_configuration import apply_model_specific_config
    model = apply_model_specific_config(model, runner, config, is_dit, debug)
    
    debug.end_timer(f"{model_type}_materialize", f"{model_type_upper} materialized")
    
    # Clean up checkpoint paths (no longer needed after weights are loaded)
    # Note: Config attributes (_dit_block_swap_config, _dit_compile_args) are preserved
    # for configuration change detection on subsequent runs
    if is_dit:
        runner._dit_checkpoint = None
        runner._dit_dtype_override = None
    else:
        runner._vae_checkpoint = None
        runner._vae_dtype_override = None


def _load_model_weights(model: torch.nn.Module, checkpoint_path: str, target_device: torch.device, 
                        used_meta: bool, model_type: str, cpu_reason: str, 
                        debug: Optional['Debug'] = None, override_dtype: Optional[torch.dtype] = None) -> torch.nn.Module:
    """
    Load model weights from checkpoint file.
    
    For meta-initialized models, materializes to target device.
    For standard models, loads weights and applies state dict.
    
    Args:
        model: Model instance (may be on meta device)
        checkpoint_path: Path to checkpoint file
        target_device: Target device for weights (torch.device object)
        used_meta: Whether model was created on meta device
        model_type: Model type string for logging
        cpu_reason: Reason string if using CPU
        debug: Debug instance
        override_dtype: Optional dtype override for weights
        
    Returns:
        Model with loaded weights
    """
    model_type_lower = model_type.lower()
    
    # Log loading action
    action = "Materializing" if used_meta else "Loading"
    target_device_str = str(target_device).upper()
    debug.log(f"{action} {model_type} weights to {target_device_str}{cpu_reason}: {checkpoint_path}", 
             category=model_type_lower, force=True)
    
    # Load state dict from file
    debug.start_timer(f"{model_type_lower}_weights_load")
    state = load_quantized_state_dict(checkpoint_path, target_device, debug)
    debug.end_timer(f"{model_type_lower}_weights_load", f"{model_type} weights loaded from file")

    # INT8 / NVFP4 / W4A8: comfy.ops parses comfy_quant via .numpy() (CPU only), and
    # meta-built mixed_precision Linear needs factory_kwargs["device"] set to
    # the materialization target so QuantizedTensor is not left on meta.
    if model_type_lower == "dit" and _dit_needs_comfy_quant_prep(checkpoint_path):
        if checkpoint_is_w4a8(checkpoint_path):
            prepare_w4a8_state_dict_for_comfy_ops(state)
            fmt = "W4A8"
        elif checkpoint_is_nvfp4(checkpoint_path):
            prepare_hswq_state_dict_for_comfy_ops(state)
            fmt = "NVFP4"
        else:
            prepare_hswq_state_dict_for_comfy_ops(state)
            fmt = "INT8"
        n_patch = patch_ops_factory_device(model, target_device)
        debug.log(
            f"{fmt} load prep: comfy_quant→CPU, factory_kwargs device={target_device} "
            f"({n_patch} modules)",
            category=model_type_lower,
            force=True,
        )
    
    # Apply dtype conversion if requested
    if override_dtype is not None:
        state = _convert_state_dtype(state, override_dtype, model_type, debug)
    
    # Log weight statistics
    _log_weight_stats(state, used_meta, model_type, debug)
    
    model = _load_standard_weights(model, state, used_meta, model_type, model_type_lower, debug)
    
    # Clean up state dict
    del state
    
    # Initialize meta buffers if needed
    if used_meta:
        initialize_meta_buffers(model, target_device, debug)
    
    return model


def _convert_state_dtype(state: Dict[str, torch.Tensor], target_dtype: torch.dtype, 
                        model_type: str, debug: Optional['Debug'] = None) -> Dict[str, torch.Tensor]:
    """Convert floating point tensors in state dict to target dtype."""
    debug.log(f"Converting {model_type} weights to {target_dtype} during loading", category="precision")
    debug.start_timer(f"{model_type.lower()}_dtype_convert")
    
    for key in state:
        if torch.is_tensor(state[key]) and state[key].is_floating_point():
            state[key] = state[key].to(target_dtype)
    
    debug.end_timer(f"{model_type.lower()}_dtype_convert", f"{model_type} weights converted to {target_dtype}")
    return state


def _log_weight_stats(state: Dict[str, torch.Tensor], used_meta: bool, model_type: str, debug: Optional['Debug'] = None) -> None:
    """Log statistics about loaded weights."""
    num_params = len(state)
    total_size_mb = sum(p.nelement() * p.element_size() for p in state.values()) / (1024 * 1024)
    action = "Materializing" if used_meta else "Applying"
    debug.log(f"{action} {model_type}: {num_params} parameters, {total_size_mb:.2f}MB total", 
             category=model_type.lower())


def initialize_meta_buffers(model: torch.nn.Module, target_device: torch.device, debug: Optional['Debug'] = None) -> None:
    """Initialize meta buffers with timing."""
    debug.start_timer("buffer_init")
    initialized = initialize_meta_buffers_impl(model, target_device, debug)
    if initialized > 0:
        debug.log(f"Initialized {initialized} non-persistent buffers", category="success")
    debug.end_timer("buffer_init", "Buffer initialization")


def initialize_meta_buffers_impl(model: torch.nn.Module, target_device: torch.device, debug: Optional['Debug'] = None) -> int:
    """
    Initialize any buffers still on meta device after materialization.
    
    Non-persistent buffers aren't included in state_dict and remain on meta
    device after load_state_dict. This function moves them to the target device.
    
    Args:
        model: Model potentially containing meta device buffers
        target_device: Target device for initialization (torch.device object)
        debug: Debug instance for logging
        
    Returns:
        Number of buffers initialized
    """
    initialized_count = 0
    
    # Simply initialize all meta device buffers to zeros on target device
    for name, buffer in model.named_buffers():
        if buffer is not None and buffer.device.type == 'meta':
            # Get the module that owns this buffer
            module_path = name.rsplit('.', 1)[0] if '.' in name else ''
            buffer_name = name.rsplit('.', 1)[1] if '.' in name else name
            
            # Get the actual module
            if module_path:
                module = model
                for part in module_path.split('.'):
                    module = getattr(module, part)
            else:
                module = model
            
            # Create a zero tensor of the same shape on target device
            # This is safe for all non-persistent buffers (caches, dummy tensors, etc.)
            initialized_buffer = torch.zeros_like(buffer, device=target_device)
            module.register_buffer(buffer_name, initialized_buffer, persistent=False)
            initialized_count += 1
    
    return initialized_count


def _load_standard_weights(model: torch.nn.Module, state: Dict[str, torch.Tensor], 
                          used_meta: bool, model_type: str, model_type_lower: str,
                          debug: Optional['Debug'] = None) -> torch.nn.Module:
    """Load standard weights into model."""
    debug.start_timer(f"{model_type_lower}_state_apply")
    model.load_state_dict(state, strict=False, assign=True)
    
    action = "materialized" if used_meta else "applied"
    debug.end_timer(f"{model_type_lower}_state_apply", f"{model_type} weights {action}")
    
    if used_meta:
        debug.log(f"{model_type} materialized directly from meta with loaded weights", category=model_type_lower)
    else:
        debug.log(f"{model_type} weights applied", category=model_type_lower)
    
    return model


