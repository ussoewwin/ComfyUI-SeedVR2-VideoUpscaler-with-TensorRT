"""
Model Registry for SeedVR2
Central registry for model definitions, repositories, and metadata
"""

import os
from typing import List, Optional
from dataclasses import dataclass
from .constants import get_all_model_files

# Model class imports using relative imports
from ..models.dit_3b.nadit import NaDiT as NaDiT3B
from ..models.dit_7b.nadit import NaDiT as NaDiT7B
from ..models.video_vae_v3.modules.attn_video_vae import VideoAutoencoderKLWrapper

# Model classes - simple registry with clear keys
MODEL_CLASSES = {
    "dit_3b.nadit": NaDiT3B,
    "dit_7b.nadit": NaDiT7B,
    "video_vae_v3.modules.attn_video_vae": VideoAutoencoderKLWrapper,
}

@dataclass
class ModelInfo:
    """Model metadata"""
    repo: str = "numz/SeedVR2_comfyUI"
    category: str = "dit" # 'model' or 'vae'
    precision: str = "bf16" # 'int8_tensorwise_convrot', 'nvfp4', 'asym_w4a8_int8', etc.
    size: str = "3B" # '3B', '7B', etc.
    variant: Optional[str] = None # 'sharp', etc.
    subdir: Optional[str] = None # Optional remote subfolder inside the repo (e.g. 'diffusion_models')
    remote_filename: Optional[str] = None # Optional remote filename if different from local filename
    sha256: Optional[str] = None # Cached hash

# Model registry with metadata
MODEL_REGISTRY = {
    # 3B models
    # HSWQ INT8 / NVFP4 (native VRAM path; same as 7B)
    "seedvr2_3b_convrot_int8.safetensors": ModelInfo(repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8", size="3B", precision="int8_tensorwise_convrot", sha256="c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157"),
    "seedvr2_3b_nvfp4.safetensors": ModelInfo(repo="Comfy-Org/SeedVR2", subdir="diffusion_models", size="3B", precision="nvfp4", sha256="c8dea38b04d43295621726e2cd371c0d2d001006169c113aea17950f2cb2e295"),
    "seedvr2_3b_convrot_w4a8.safetensors": ModelInfo(repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8", size="3B", precision="asym_w4a8_int8"),
    
    # 7B models
    # HSWQ INT8 (int8_tensorwise + ConvRot) — native INT8 inference target (VRAM-saving path)
    "seedvr2_7b_convrot_int8.safetensors": ModelInfo(repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8", size="7B", precision="int8_tensorwise_convrot", sha256="5aa0d25fc9d35e449b659d0c9a5dcb22e2a4fa04032101b95a39da42b32c1be6"),
    "seedvr2_7b_nvfp4.safetensors": ModelInfo(repo="Comfy-Org/SeedVR2", subdir="diffusion_models", size="7B", precision="nvfp4", sha256="cc4af1a7bd5377066496f393555478323e806fa21163bdbe3409451aface9b93"),
    "seedvr2_7b_convrot_w4a8.safetensors": ModelInfo(repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8", size="7B", precision="asym_w4a8_int8"),
    
    # 7B sharp variants
    "seedvr2_7b_sharp_convrot_int8.safetensors": ModelInfo(repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8", size="7B", precision="int8_tensorwise_convrot", variant="sharp", sha256="db48be2f1cc7e36b01a2aa529810f5d9c6a971edd29be225cf1b0eb18d51c366"),
    "seedvr2_7b_sharp_nvfp4.safetensors": ModelInfo(repo="Comfy-Org/SeedVR2", subdir="diffusion_models", size="7B", precision="nvfp4", variant="sharp", sha256="80d57af7722f5a5bd4c01d2ab2688f2bf05e552e59d3d3287257de709db10397"),
    "seedvr2_7b_sharp_convrot_w4a8.safetensors": ModelInfo(repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8", size="7B", precision="asym_w4a8_int8", variant="sharp"),
    
    # VAE models
    "ema_vae_fp16.safetensors": ModelInfo(category="vae", precision="fp16", sha256="20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"),
}

# Aliases for backward compatibility or alternate naming
MODEL_ALIASES = {
    "seedvr2_3b_w4a8.safetensors": "seedvr2_3b_convrot_w4a8.safetensors",
    "seedvr2_7b_w4a8.safetensors": "seedvr2_7b_convrot_w4a8.safetensors",
    "seedvr2_7b_sharp_w4a8.safetensors": "seedvr2_7b_sharp_convrot_w4a8.safetensors",
}

def resolve_model_alias(model_name: str) -> str:
    """Resolve model name alias to canonical name in registry"""
    return MODEL_ALIASES.get(model_name, model_name)

def get_model_info(model_name: str) -> Optional[ModelInfo]:
    """Get ModelInfo for a model name, resolving aliases if necessary"""
    canonical_name = resolve_model_alias(model_name)
    return MODEL_REGISTRY.get(canonical_name)

# Configuration constants
DEFAULT_DIT = "seedvr2_7b_convrot_int8.safetensors"
DEFAULT_VAE = "ema_vae_fp16.safetensors"

def get_default_models(category: str) -> List[str]:
    """Get list of default models"""
    return [name for name, info in MODEL_REGISTRY.items() if info.category == category]

def get_model_repo(model_name: str) -> str:
    """Get repository for a specific model"""
    info = get_model_info(model_name)
    return info.repo if info else ModelInfo().repo

def resolve_dit_config_folder(dit_model: str) -> str:
    """
    Resolve configs_7b vs configs_3b from registry size and/or filename.

    Filename substring "7b"/"3b" is the historical rule. Registry size is used
    when the model is registered (including HSWQ INT8 names). Prefer explicit
    7b/3b tokens in the basename so untagged temp names do not silently pick 3B.
    """
    info = get_model_info(dit_model)
    if info is not None and info.category == "dit":
        size = (info.size or "").upper()
        if size == "7B":
            return "configs_7b"
        if size == "3B":
            return "configs_3b"

    name = dit_model.lower()
    if "7b" in name:
        return "configs_7b"
    if "3b" in name:
        return "configs_3b"
    if "1.4b" in name or "1p4b" in name or "6l" in name:
        return "configs_1p4b"
    return "configs_3b"

_UNSUPPORTED_PRECISION_TOKENS = ("fp16", "fp8", "gguf")


def _is_unsupported_precision(model_name: str) -> bool:
    """FP16, FP8 and GGUF checkpoints are no longer supported."""
    lowered = os.path.basename(model_name).lower()
    return any(token in lowered for token in _UNSUPPORTED_PRECISION_TOKENS)


def get_available_dit_models() -> List[str]:
    """Get all available DiT models including those discovered on disk"""
    model_list = get_default_models("dit")
    
    try:
        # Get all model files from all paths
        model_files = get_all_model_files()
        
        # Add files not in registry
        discovered_models = [
            filename for filename in model_files
            if filename not in MODEL_REGISTRY
            and not _is_unsupported_precision(filename)
        ]
        
        # Add discovered models to the list
        model_list.extend(sorted(discovered_models))
    except:
        pass
    
    return model_list


def get_available_distorch2_dit_models() -> List[str]:
    """DiT models the DisTorch2 loader can open: the plain list plus the checkpoints
    the plain loaders hide by precision.

    The plain DiT loaders stay ConvRot INT8 / NVFP4 / W4A8 only, so they drop names
    matching ``_is_unsupported_precision``. The DisTorch2 loader is the opposite
    case: its purpose is to host a model that does not fit in VRAM in system RAM, so
    an FP16 checkpoint is a normal input there. Registry entries keep their own
    placement, which keeps the VAE out of the DiT list.
    """
    model_list = get_available_dit_models()

    try:
        for filename in sorted(get_all_model_files()):
            if filename in MODEL_REGISTRY or filename in model_list:
                continue
            model_list.append(filename)
    except:
        pass

    return model_list

def get_available_vae_models() -> List[str]:
    """Get all available VAE models from the registry"""
    model_list = get_default_models("vae")
    return model_list
