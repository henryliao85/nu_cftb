"""
Torch-only Virasoro block utilities (Zamolodchikov recursion).

This module mirrors the public API of ``env_th`` (the Numba-CUDA backend)
but evaluates everything with plain Torch ops, so it runs on:

* CPU  -- any machine, including Apple Silicon; and
* CUDA -- the same code path, since all tensors carry their device.

Numerical conventions are kept identical to ``env_th``:

* the q-series uses H coefficients computed up to level ``kmax + 2``,
  matching the CUDA path at the default ``kmax = 2``; and
* the reward is ``r = -sum(log |c_std / c_mean|)`` over the first
  ``n_states_rew`` states, exactly as in ``env_th``.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from typing import Tuple

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

_HERE = os.path.dirname(__file__)


def set_numba_device(device: str) -> None:
    """Compatibility no-op (the Torch backend needs no Numba device)."""
    _ = device


# =============================================================================
# Elliptic K via AGM and z -> q map
# =============================================================================


def _agm_K_torch(
    m: torch.Tensor, tol: float = 1e-14, max_iter: int = 40
) -> torch.Tensor:
    """Complete elliptic integral K(m) via the AGM iteration (batched)."""
    a = torch.ones_like(m)
    b = torch.sqrt(1.0 - m)
    for _ in range(max_iter):
        next_a = 0.5 * (a + b)
        next_b = torch.sqrt(a * b)
        if torch.all(
            torch.abs(next_a - next_b) <= tol * torch.clamp(next_a.abs(), min=1.0)
        ):
            a = next_a
            break
        a = next_a
        b = next_b
    return math.pi / (2.0 * a)


def z_to_q_torch(z: torch.Tensor) -> torch.Tensor:
    """
    Map cross-ratios ``z`` in (0, 1) to elliptic nomes ``q``.

    Same definition as ``env_th.z_to_q_cuda``:
        q(z) = exp(-pi K(1 - z) / K(z))
    """
    if not isinstance(z, torch.Tensor):
        raise TypeError("z must be a torch.Tensor")
    if z.dtype not in (torch.float32, torch.float64):
        z = z.to(torch.float64)
    return torch.exp(-math.pi * _agm_K_torch(1.0 - z) / _agm_K_torch(z))


# =============================================================================
# Packed analytic coefficients (kept for API compatibility)
# =============================================================================


def load_coeffs_packed_split(
    path: str = os.path.join(_HERE, "virasoro_coeffs.json")
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the packed analytic low-level coefficients.

    Identical to ``env_th.load_coeffs_packed_split``; the Torch backend
    accepts these purely for API compatibility (it always evaluates the
    Zamolodchikov recursion directly).
    """
    with open(path) as f:
        raw = json.load(f)

    items = sorted(raw.items(), key=lambda kv: int(kv[0]))

    idx_num, val_num, ofs_num = [], [], [0]
    idx_den, val_den, ofs_den = [], [], [0]

    for _, rules in items:
        for (i, j, l), c in rules["num"]:
            idx_num.append((i, j, l))
            val_num.append(float(c))
        ofs_num.append(len(idx_num))

        for (i, j, l), c in rules["den"]:
            idx_den.append((i, j, l))
            val_den.append(float(c))
        ofs_den.append(len(idx_den))

    idx_n = np.asarray(idx_num, dtype=np.int32)
    val_n = np.asarray(val_num, dtype=np.float64)
    ofs_n = np.asarray(ofs_num, dtype=np.int32)

    idx_d = np.asarray(idx_den, dtype=np.int32)
    val_d = np.asarray(val_den, dtype=np.float64)
    ofs_d = np.asarray(ofs_den, dtype=np.int32)

    return idx_n, val_n, ofs_n, idx_d, val_d, ofs_d


# =============================================================================
# Zamolodchikov recursion in pure Torch
# =============================================================================


def _normalize_recursion_level(level: int) -> int:
    """The recursion only produces even-level coefficients."""
    if level < 0:
        raise ValueError(f"Recursion level must be non-negative, got {level}.")
    return level if level % 2 == 0 else level - 1


@lru_cache(maxsize=None)
def _factor_pairs(level: int) -> tuple[tuple[int, int], ...]:
    """All (m, n) with m * n == level."""
    return tuple((m, level // m) for m in range(1, level + 1) if level % m == 0)


@lru_cache(maxsize=None)
def _all_even_pairs(level: int) -> tuple[tuple[int, int], ...]:
    """All (m, n) with m * n <= level and m * n even."""
    pairs = []
    for m in range(1, level + 1):
        for n in range(1, level // m + 1):
            if (m * n) % 2 == 0:
                pairs.append((m, n))
    return tuple(pairs)


def _lam_pq(p: int, q: int, b: torch.Tensor) -> torch.Tensor:
    """lambda_{p,q} = (p / b + q b) / 2."""
    return 0.5 * (p / b + q * b)


def _hmn(b: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """Degenerate weight h_{m,n} = (b + 1/b)^2 / 4 - lambda_{m,n}^2."""
    return 0.25 * (b + 1.0 / b) ** 2 - _lam_pq(m, n, b) ** 2


def _Ppq(
    b: torch.Tensor,
    lam_L2: torch.Tensor,
    lam_H2: torch.Tensor,
    p: int,
    q: int,
) -> torch.Tensor:
    """Building block P_{p,q} entering R_{m,n}."""
    lam2 = _lam_pq(p, q, b) ** 2
    return (lam2 - 4.0 * lam_L2) * (lam2 - 4.0 * lam_H2) * lam2 * lam2


def _denom(m: int, n: int, b: torch.Tensor) -> torch.Tensor:
    """Denominator product of R_{m,n} (excludes (0,0) and (m,n))."""
    prod = torch.ones_like(b)
    for k in range(-m + 1, m + 1):
        for l in range(-n + 1, n + 1):
            if (k == 0 and l == 0) or (k == m and l == n):
                continue
            prod = prod * (0.5 * (k / b + l * b))
    return prod


def calc_H_rec_torch(
    c_arr: torch.Tensor,
    hL_arr: torch.Tensor,
    hH_arr: torch.Tensor,
    h_arr: torch.Tensor,
    NN: int,
) -> torch.Tensor:
    """
    Compute the q-series coefficients H_k(h) via Zamolodchikov's recursion.

    Torch port of ``virasoro_rec.calc_H_rec`` with identical conventions:
    the output is indexed by ``khalf`` (level k = 2 * khalf) and the block
    series uses ``q^(2 * khalf)``.

    Parameters
    ----------
    c_arr : (Nth,)      central charges
    hL_arr, hH_arr : (Nth,)  external weights
    h_arr : (Nth, Nst)  internal weights
    NN : int            maximum level (odd values are rounded down)

    Returns
    -------
    (Nth, Nst, NN//2 + 1) real tensor; the khalf = 0 slice is 1.
    """
    NN = _normalize_recursion_level(int(NN))
    NNhalf = NN // 2

    device = c_arr.device
    Nth, Nst = h_arr.shape

    if NN == 0:
        return torch.ones((Nth, Nst, 1), dtype=torch.float64, device=device)

    c_arr = c_arr.to(torch.complex128)
    hL_arr = hL_arr.to(torch.complex128)
    hH_arr = hH_arr.to(torch.complex128)
    h_arr = h_arr.to(torch.complex128)

    # c = 1 + 6 (b + 1/b)^2  =>  b (same branch as virasoro_rec.py)
    b = torch.sqrt(c_arr - 13.0 + torch.sqrt(c_arr * c_arr - 26.0 * c_arr + 25.0)) / (
        2.0 * math.sqrt(3.0)
    )
    lam_L2 = 0.25 * (b + 1.0 / b) ** 2 - hL_arr
    lam_H2 = 0.25 * (b + 1.0 / b) ** 2 - hH_arr

    R = torch.zeros((Nth, NN + 1, NN + 1), dtype=torch.complex128, device=device)
    Hmn = torch.zeros(
        (Nth, NN + 1, NN + 1, NN + 1), dtype=torch.complex128, device=device
    )
    H = torch.zeros((Nth, Nst, NNhalf + 1), dtype=torch.complex128, device=device)
    H[..., 0] = 1.0 + 0.0j

    # ------------------------------------------------------------------
    # R_{m,n} table (same hand-coded low levels + ratio recursions as
    # calc_Rmn_kernel in virasoro_rec.py)
    # ------------------------------------------------------------------
    if NN >= 2:
        R[:, 1, 2] = 2.0 * _Ppq(b, lam_L2, lam_H2, 0, 1) / _denom(1, 2, b)
        R[:, 2, 1] = 2.0 * _Ppq(b, lam_L2, lam_H2, 1, 0) / _denom(2, 1, b)
        R[:, 2, 2] = (
            2.0
            * _Ppq(b, lam_L2, lam_H2, 1, -1)
            * _Ppq(b, lam_L2, lam_H2, 1, 1)
            / _denom(2, 2, b)
        )

    # m even, n = 1
    for m in range(4, NN + 1, 2):
        fac = (
            _Ppq(b, lam_L2, lam_H2, m - 1, 0)
            * _lam_pq(m, 1, b)
            / _lam_pq(m - 2, 1, b)
        )
        for nn in (0, 1):
            for k in (-m + 1, -m + 2, m - 1, m):
                fac = fac * (2.0 / (k / b + nn * b))
        R[:, m, 1] = R[:, m - 2, 1] * fac

    # n = 2
    for m in range(3, NN + 1):
        fac = (
            _Ppq(b, lam_L2, lam_H2, m - 1, -1)
            * _Ppq(b, lam_L2, lam_H2, m - 1, 1)
            * _lam_pq(m, 2, b)
            / _lam_pq(m - 2, 2, b)
        )
        for nn in (-1, 0, 1, 2):
            for k in (-m + 1, -m + 2, m - 1, m):
                fac = fac * (2.0 / (k / b + nn * b))
        R[:, m, 2] = R[:, m - 2, 2] * fac

    # General (m, n >= 3) with m n even
    for m in range(1, NN + 1):
        for n in range(3, NN // m + 1):
            if (m * n) & 1:
                continue
            fac = _lam_pq(m, n, b) / _lam_pq(m, n - 2, b)
            for p in range(-m + 1, m, 2):
                fac = fac * _Ppq(b, lam_L2, lam_H2, p, n - 1)
            for nn in (-n + 1, -n + 2, n - 1, n):
                for k in range(-m + 1, m + 1):
                    fac = fac * (2.0 / (k / b + nn * b))
            R[:, m, n] = R[:, m, n - 2] * fac

    # ------------------------------------------------------------------
    # H_{m,n}(k) recursion (mirrors calc_Hmn_all_k)
    # ------------------------------------------------------------------
    pairs_by_level = {level: _factor_pairs(level) for level in range(2, NN + 1, 2)}
    all_pairs = _all_even_pairs(NN)
    hmn_cache = {(m, n): _hmn(b, m, n) for (m, n) in all_pairs}

    for k in range(2, NN + 1, 2):
        for m, n in all_pairs:
            sum_val = torch.zeros(Nth, dtype=torch.complex128, device=device)
            denom_mn = hmn_cache[(m, n)] + (m * n)
            for i in range(2, k + 1, 2):
                for ml, nl in pairs_by_level[i]:
                    denom_val = denom_mn - hmn_cache[(ml, nl)]
                    term = R[:, ml, nl] / denom_val
                    if i != k:
                        term = term * Hmn[:, k - i, ml, nl]
                    sum_val = sum_val + term
            Hmn[:, k, m, n] = sum_val

    # ------------------------------------------------------------------
    # H_k(h) from R and Hmn (mirrors calc_H_kernel)
    # ------------------------------------------------------------------
    for khalf in range(1, NNhalf + 1):
        k = 2 * khalf
        sum_val = torch.zeros((Nth, Nst), dtype=torch.complex128, device=device)
        for i in range(2, k + 1, 2):
            for ml, nl in pairs_by_level[i]:
                denom_val = h_arr - hmn_cache[(ml, nl)].unsqueeze(1)
                term = R[:, ml, nl].unsqueeze(1) / denom_val
                if i != k:
                    term = term * Hmn[:, k - i, ml, nl].unsqueeze(1)
                sum_val = sum_val + term
        H[:, :, khalf] = sum_val

    return H.real


# =============================================================================
# Block table in the z-parametrisation
# =============================================================================


def theta3_trunc_torch(q: torch.Tensor, kmax: int) -> torch.Tensor:
    """Truncated Jacobi theta_3(q) = 1 + 2 sum_{n=1..kmax} q^(n^2)."""
    if kmax <= 0:
        return torch.ones_like(q)
    n = torch.arange(1, kmax + 1, device=q.device, dtype=q.dtype)
    return 1.0 + 2.0 * torch.sum(q.unsqueeze(0).pow((n * n).unsqueeze(1)), dim=0)


def _build_block_table(
    h_all: torch.Tensor,
    z_part: torch.Tensor,
    c: torch.Tensor,
    hext: torch.Tensor,
    kmax: int,
    kmax1: int,
) -> torch.Tensor:
    """
    Evaluate the Virasoro block table for a batch of z-values.

    Mirrors ``block_table_kernel`` in ``env_th``: H is computed via
    ``calc_H_rec_torch(..., kmax + 2)`` and *all* resulting coefficients
    enter the series with q^(2 * khalf) -- identical to the CUDA path at
    the default ``kmax = 2``.

    Returns (Nth, Nst, Nz) table of block values.
    """
    q_part = z_to_q_torch(z_part)
    Harr = calc_H_rec_torch(c, hext, hext, h_all, kmax + 2)

    levels = torch.arange(Harr.size(-1), device=h_all.device, dtype=h_all.dtype)
    q_pows = q_part.unsqueeze(0).pow((2.0 * levels).unsqueeze(1))
    series = torch.einsum("tpk,kz->tpz", Harr, q_pows)

    t3 = theta3_trunc_torch(q_part, kmax1)
    c_col = c.unsqueeze(1)
    hext_col = hext.unsqueeze(1)

    exp_pref = (1.0 - c_col) / 24.0 + h_all      # (Nth, Nst)
    exp_z = (c_col - 1.0) / 24.0 - 2.0 * hext_col
    exp_th = (c_col - 1.0) / 2.0 - 16.0 * hext_col

    pref = (
        torch.pow(torch.full_like(exp_pref, 16.0), exp_pref).unsqueeze(-1)
        * torch.pow(q_part.unsqueeze(0).unsqueeze(0), exp_pref.unsqueeze(-1))
        * torch.pow((1.0 - z_part).unsqueeze(0).unsqueeze(0), exp_z.unsqueeze(-1))
        * torch.pow(z_part.unsqueeze(0).unsqueeze(0), exp_z.unsqueeze(-1))
        * torch.pow(t3.unsqueeze(0).unsqueeze(0), exp_th.unsqueeze(-1))
    )
    return series * pref


# =============================================================================
# Build G(h, z) and v(z) for a batch of theories
# =============================================================================


def build_G_v_th_batch(
    h_mat: torch.Tensor,
    z: torch.Tensor,
    zbar: torch.Tensor,
    c: torch.Tensor,
    hext: torch.Tensor,
    idx_n: np.ndarray,
    val_n: np.ndarray,
    ofs_n: np.ndarray,
    idx_d: np.ndarray,
    val_d: np.ndarray,
    ofs_d: np.ndarray,
    kmax: int = 10,
    kmax1: int = 10,
    analytic_H: bool = False,
):
    """
    Construct the block matrix G and the vector v for a batch of theories.

    Same signature and output convention as ``env_th.build_G_v_th_batch``.
    The packed analytic coefficients / ``analytic_H`` are accepted only for
    API compatibility: the Torch backend always runs the recursion.

    Returns
    -------
    G_phys : (Nth, Nz, Nst)  block matrix, identity row removed
    v      : (Nth, Nz)       vector from the h = 0 (identity) row
    """
    _ = (idx_n, val_n, ofs_n, idx_d, val_d, ofs_d, analytic_H)

    Nth, p = h_mat.size()
    assert len(c) == Nth
    assert len(hext) == Nth
    assert z.size() == zbar.size()
    Nz = z.size(0)

    # Prepend the identity block (h = 0), giving p + 1 states in total
    h_all = torch.cat(
        [torch.zeros((Nth, 1), device=h_mat.device, dtype=h_mat.dtype), h_mat], dim=1
    )

    z1m = 1.0 - z
    zbar1m = 1.0 - zbar

    # Order matches env_th: [z, 1-z, zbar, 1-zbar]
    z_all = torch.cat([z, z1m, zbar, zbar1m], dim=0)
    tbl = _build_block_table(h_all, z_all, c, hext, kmax, kmax1)

    tbl_z = tbl[:, :, : 2 * Nz]     # blocks at (z, 1-z)
    tbl_zb = tbl[:, :, 2 * Nz :]    # blocks at (zbar, 1-zbar)

    # Crossing combination: F(z) F(zbar) - F(1-z) F(1-zbar)
    prod = (
        tbl_z[:, :, :Nz] * tbl_zb[:, :, :Nz]
        - tbl_z[:, :, Nz:] * tbl_zb[:, :, Nz:]
    )

    v = -prod[:, 0, :]                      # identity row -> v(z)
    G_phys = prod[:, 1:, :].permute(0, 2, 1)  # (Nth, Nz, Nst)
    return G_phys, v


# =============================================================================
# LSQ solve for OPE coefficients and residuals over z-batches
# =============================================================================


def calculate_c_rew_th(
    h: torch.Tensor,
    z: torch.Tensor,
    zbar: torch.Tensor,
    hext: torch.Tensor,
    c: torch.Tensor,
    coeffs,
    N_lsq: int = 20,
    kmax: int = 2,
    kmax1: int = 10,
    device: str = "cpu",
    analytic_H: bool = False,
):
    """
    Solve for OPE coefficients per z-batch by least squares.

    Same semantics as ``env_th.calculate_c_rew_th``; ``device`` only sets
    where the LSQ solve happens (default CPU for the Torch backend).

    Returns
    -------
    c_sol    : (N_stat, N_th, N_state)
    residual : (N_stat, N_th)
    """
    idx_n, val_n, ofs_n, idx_d, val_d, ofs_d = coeffs
    N_z = len(z)
    N_th = len(h)
    assert len(c) == N_th
    assert len(hext) == N_th
    assert N_z % N_lsq == 0, "N_z should be integer times N_lsq"
    N_stat = N_z // N_lsq

    N_state = len(h[0])
    G, v = build_G_v_th_batch(
        h, z, zbar, c, hext,
        idx_n, val_n, ofs_n, idx_d, val_d, ofs_d,
        kmax=kmax, kmax1=kmax1, analytic_H=analytic_H,
    )

    G = G.to(device)
    G = G.view((N_th, N_stat, N_lsq, N_state)).permute(1, 0, 2, 3)

    v = v.to(device)
    v = v.reshape((N_th, N_stat, N_lsq)).permute(1, 0, 2)

    c_sol = torch.linalg.lstsq(G, v).solution        # (N_stat, N_th, N_state)
    Gc = torch.einsum("sgzn,sgn->sgz", G, c_sol)
    residual_vector = Gc - v
    residual = torch.einsum("sgz,sgz->sg", residual_vector, residual_vector)

    return c_sol, residual


# =============================================================================
# High-level reward: stability of OPE coefficients across z-batches
# =============================================================================


def least_sq_std_rew_and_c_th(
    theory: torch.Tensor,
    z: torch.Tensor,
    zbar: torch.Tensor,
    coeffs,
    N_lsq: int = 16,
    kmax: int = 2,
    n_states_rew: int = 2,
    kmax1: int = 10,
    device: str = "cpu",
    analytic_H: bool = False,
):
    """
    Reward from the relative std of OPE coefficients across z-batches.

    Numerically identical to ``env_th.least_sq_std_rew_and_c_th``:

        r = -sum_{n < n_states_rew} log | c_std_n / c_mean_n |

    Returns
    -------
    r      : (N_th,)
    c_mean : (N_th, N_state)
    c_std  : (N_th, N_state)
    """
    h = theory[:, :-2]
    c_val = theory[:, -2]
    hext = theory[:, -1]

    cs, _ = calculate_c_rew_th(
        h, z, zbar, hext, c_val, coeffs,
        N_lsq, kmax, kmax1, device=device, analytic_H=analytic_H,
    )

    c_mean = torch.mean(cs, 0)   # (N_th, N_state)
    c_std = torch.std(cs, 0)     # (N_th, N_state)

    r_stat = c_std / c_mean
    r = -torch.sum(torch.log(torch.abs(r_stat[:, 0:n_states_rew])), dim=1)

    return r, c_mean, c_std


# =============================================================================
# z-sampling utilities (device-agnostic, same API as env_th)
# =============================================================================


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_gaussian_points_positive(
    n: int,
    mean: float = 0.5,
    std: float = 0.1,
    device: torch.device | str | None = None,
):
    """Sample n points ~ N(mean, std^2), clamped into (0.01, 0.99)."""
    device = torch.device(device) if device is not None else _default_device()
    x = torch.clamp(
        torch.normal(mean, std, size=(n,), device=device, dtype=torch.float64),
        0.01, 0.99,
    )
    y = torch.clamp(
        torch.normal(mean, std, size=(n,), device=device, dtype=torch.float64),
        0.01, 0.99,
    )
    return x, y


def generate_gaussian_points(
    n: int,
    std: float = 0.1,
    device: torch.device | str | None = None,
):
    """Centred Gaussian sampler (alias, matches env_th)."""
    return generate_gaussian_points_positive(n, mean=0.5, std=std, device=device)


def generate_uniform_points(
    n: int,
    low: float = 0.01,
    high: float = 0.99,
    device: torch.device | str | None = None,
):
    """Sample n points uniformly in [low, high] for both z and zbar."""
    device = torch.device(device) if device is not None else _default_device()
    z = torch.empty(n, device=device, dtype=torch.float64).uniform_(low, high)
    zbar = torch.empty(n, device=device, dtype=torch.float64).uniform_(low, high)
    return z, zbar


def generate_truncated_gaussian_points(
    n: int,
    std: float = 0.1,
    low: float = 0.01,
    device: torch.device | str | None = None,
):
    """Gaussian sample clamped into [low, 1 - low]."""
    device = torch.device(device) if device is not None else _default_device()
    upper = 1.0 - low
    x = torch.clamp(
        torch.normal(0.5, std, size=(n,), device=device, dtype=torch.float64),
        low, upper,
    )
    y = torch.clamp(
        torch.normal(0.5, std, size=(n,), device=device, dtype=torch.float64),
        low, upper,
    )
    return x, y
