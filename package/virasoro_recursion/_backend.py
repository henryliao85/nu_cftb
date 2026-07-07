"""
Backend resolution for the Virasoro recursion package.

Two implementations of the same API exist:

* ``env_th``       -- Numba-CUDA kernels (needs an NVIDIA GPU); and
* ``env_th_torch`` -- pure Torch (runs on CPU or CUDA).

``resolve_backend`` picks one at runtime, following the same pattern as
``Conformal_bootstrap/package/phy_eq/cft2d_Virasoro/utils/_backend.py``.
"""

from __future__ import annotations

from typing import Any

import torch

try:
    from numba import cuda as _numba_cuda
except Exception:  # pragma: no cover - numba missing or broken install
    _numba_cuda = None


_BACKEND_NOTICE_CACHE: set[tuple[str, str, str]] = set()


def cuda_backend_available(env_cuda: Any) -> bool:
    """True iff the Numba-CUDA backend module and a CUDA GPU are usable."""
    if env_cuda is None or _numba_cuda is None:
        return False
    try:
        return torch.cuda.is_available() and _numba_cuda.is_available()
    except Exception:
        return False


def resolve_backend(
    device: str,
    *,
    env_cuda: Any,
    env_torch: Any,
) -> tuple[str, Any, str]:
    """
    Pick a runtime device and backend module.

    Returns ``(runtime_device, backend_module, backend_name)``.
    Falls back to CPU + Torch when CUDA is unavailable; a CUDA device
    with a working Numba install gets the Numba-CUDA backend, otherwise
    the Torch backend runs on the requested device.
    """
    runtime_device = str(device)
    if runtime_device.startswith("cuda") and not torch.cuda.is_available():
        runtime_device = "cpu"

    if runtime_device.startswith("cuda") and cuda_backend_available(env_cuda):
        return runtime_device, env_cuda, "CUDA/Numba"
    return runtime_device, env_torch, "Torch"


def print_backend_notice(
    requested_device: str,
    runtime_device: str,
    backend_name: str,
) -> None:
    """One-shot message per (device, backend) describing the active backend."""
    key = (requested_device, runtime_device, backend_name)
    if key in _BACKEND_NOTICE_CACHE:
        return

    if requested_device != runtime_device:
        print(
            f"[virasoro_recursion] Requested device '{requested_device}' is "
            f"unavailable; using {backend_name} backend on '{runtime_device}'."
        )
    else:
        print(
            f"[virasoro_recursion] Using {backend_name} backend "
            f"on '{runtime_device}'."
        )

    _BACKEND_NOTICE_CACHE.add(key)


__all__ = ["resolve_backend", "print_backend_notice", "cuda_backend_available"]
