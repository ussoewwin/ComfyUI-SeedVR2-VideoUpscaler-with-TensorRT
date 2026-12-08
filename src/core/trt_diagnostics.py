"""Explain a TensorRT RTX engine that fails to deserialize.

TensorRT serializes an engine against the runtime build that produced it, so an engine
built by one `tensorrt-rtx` version cannot be deserialized by another. Without a
diagnosis the failure surfaces as a bare "Could not deserialize <path>", and the cause
gets blamed on whichever pack was installed last.

This module reads only the engine header (64 bytes in tensorrt-rtx 1.7.x) and turns the
runtime's own validity flags into a message that names the cause and the fix.

The load path is unchanged: the caller still raises, and the text is additive.
"""

from __future__ import annotations

from pathlib import Path

# trt.EngineInvalidityDiagnostics values (bitmask) in tensorrt-rtx 1.7.x.
_DIAGNOSTIC_FLAGS = (
    ("VERSION_MISMATCH", 1),
    ("UNSUPPORTED_CC", 2),
    ("OLD_CUDA_DRIVER", 4),
    ("OLD_CUDA_RUNTIME", 8),
    ("INSUFFICIENT_GPU_MEMORY", 16),
    ("MALFORMED_ENGINE", 32),
    ("CUDA_ERROR", 64),
)

_REBUILD_HINT = (
    "rebuild the engine after every `tensorrt-rtx` version change - run the "
    "`SeedVR2 Build TensorRT VAE Engines` node (or scripts/prepare_tensorrt.py) and "
    "restart ComfyUI. TensorRT RTX engines are not portable across runtime versions, "
    "so an older .rtxplan is rejected even when the file itself is intact."
)


def _decode_flags(flags: int) -> list[str]:
    names = [name for name, bit in _DIAGNOSTIC_FLAGS if flags & bit]
    if names:
        return names
    return [str(flags)] if flags else []


def describe_engine_failure(trt, runtime, path, kind: str = "engine") -> str:
    """Return a multi-line explanation for an engine that failed to deserialize."""
    p = Path(path)
    version = getattr(trt, "__version__", "unknown")
    try:
        size = p.stat().st_size
    except OSError:
        size = -1

    lines = [
        f"  runtime: tensorrt-rtx {version}",
        f"  {kind}: {p} ({size} bytes)",
    ]

    flags: list[str] = []
    get_validity = getattr(runtime, "get_engine_validity", None)
    if callable(get_validity):
        try:
            header_size = int(getattr(runtime, "engine_header_size", 0) or 0)
            with p.open("rb") as fh:
                header = fh.read(header_size) if header_size > 0 else fh.read(4096)
            validity, diagnostics = get_validity(header)
            name = getattr(validity, "name", str(validity))
            flags = _decode_flags(int(diagnostics))
            suffix = f" ({', '.join(flags)})" if flags else ""
            lines.append(f"  validity: {name}{suffix}")
        except Exception as exc:  # a failed diagnosis must not mask the real error
            lines.append(f"  validity: unavailable ({type(exc).__name__}: {exc})")

    if "VERSION_MISMATCH" in flags:
        lines.append(
            "  cause: the engine was serialized by a different TensorRT RTX build than "
            f"the runtime now loaded ({version})."
        )
    elif flags:
        reason = ", ".join(flags).lower().replace("_", " ")
        lines.append(f"  cause: {reason}.")
    else:
        lines.append(
            "  cause: not reported by the runtime; a runtime-version mismatch is still "
            "the most common reason for this failure."
        )

    lines.append(f"  fix: {_REBUILD_HINT}")
    return "\n".join(lines)
