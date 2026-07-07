"""
Virasoro recursion with automatic backend selection.

Two interchangeable backends implement the same API:

* ``env_th``       -- Numba-CUDA kernels (fastest; needs an NVIDIA GPU);
* ``env_th_torch`` -- pure Torch (CPU or CUDA, no Numba required).

``get_backend(device)`` returns the right module for the machine you are
on; the top-level convenience functions below auto-resolve per call, so
existing notebooks keep working everywhere:

    from package.virasoro_recursion import least_sq_std_rew_and_c_th
    r, c_mean, c_std = least_sq_std_rew_and_c_th(...)   # any machine

or, for explicit control:

    from package.virasoro_recursion import get_backend
    backend, device = get_backend("cuda")
    backend.least_sq_std_rew_and_c_th(..., device=device)
"""

from __future__ import annotations

from . import env_th_torch
from ._backend import cuda_backend_available, print_backend_notice, resolve_backend

# The Numba-CUDA backend needs a working numba; keep the package importable
# without it (e.g. on machines where numba is not installed).
try:
    from . import env_th as _env_cuda
except Exception:  # pragma: no cover
    _env_cuda = None


def get_backend(device: str = "cuda", verbose: bool = True):
    """
    Resolve the Virasoro backend for ``device``.

    Returns ``(backend_module, runtime_device)``.  The module exposes the
    common API (``least_sq_std_rew_and_c_th``, ``build_G_v_th_batch``,
    ``calculate_c_rew_th``, ``load_coeffs_packed_split``, samplers, ...).
    """
    runtime_device, backend, name = resolve_backend(
        device, env_cuda=_env_cuda, env_torch=env_th_torch
    )
    if verbose:
        print_backend_notice(device, runtime_device, name)
    return backend, runtime_device


# ---------------------------------------------------------------------------
# Backend-agnostic convenience API (backwards compatible)
# ---------------------------------------------------------------------------

# Identical in both backends and free of Numba imports:
load_coeffs_packed_split = env_th_torch.load_coeffs_packed_split
generate_gaussian_points_positive = env_th_torch.generate_gaussian_points_positive
generate_gaussian_points = env_th_torch.generate_gaussian_points
generate_uniform_points = env_th_torch.generate_uniform_points
generate_truncated_gaussian_points = env_th_torch.generate_truncated_gaussian_points


def least_sq_std_rew_and_c_th(
    theory,
    z,
    zbar,
    coeffs,
    N_lsq: int = 16,
    kmax: int = 2,
    n_states_rew: int = 2,
    kmax1: int = 10,
    device: str = "cuda",
    analytic_H: bool = False,
):
    """
    Backend-agnostic wrapper: dispatches to the Numba-CUDA implementation
    when an NVIDIA GPU is available, otherwise to the Torch one (with CPU
    fallback).  Same signature and numerics as ``env_th``.
    """
    backend, runtime_device = get_backend(device)
    return backend.least_sq_std_rew_and_c_th(
        theory,
        z,
        zbar,
        coeffs,
        N_lsq=N_lsq,
        kmax=kmax,
        n_states_rew=n_states_rew,
        kmax1=kmax1,
        device=runtime_device,
        analytic_H=analytic_H,
    )


__all__ = [
    "get_backend",
    "cuda_backend_available",
    "least_sq_std_rew_and_c_th",
    "load_coeffs_packed_split",
    "generate_gaussian_points_positive",
    "generate_gaussian_points",
    "generate_uniform_points",
    "generate_truncated_gaussian_points",
    "env_th_torch",
]
