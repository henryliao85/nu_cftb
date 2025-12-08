"""
High-level environment utilities for Virasoro recursion on the GPU.

This module glues together three pieces of functionality:

* loading the packed Virasoro recursion coefficients from a JSON file;
* CUDA kernels (via Numba) to evaluate Virasoro blocks and build the
  matrices entering the bootstrap equations; and
* a small, high-level interface that turns batches of spectra into a
  "reward" measuring how stable the OPE coefficients are across
  different z-batches.

All numerics are double precision by default and designed to play
nicely with PyTorch tensors on the GPU.
"""

from __future__ import annotations

import json
import math
import os
from typing import Tuple

import numpy as np
import torch
from numba import cuda

from .virasoro_rec import calc_H_rec

# =============================================================================
# Global configuration
# =============================================================================

# Use float64 everywhere by default (HPC / numerics-friendly).
torch.set_default_dtype(torch.float64)


# =============================================================================
# CUDA device selection helper
# =============================================================================


def set_numba_device(device: str) -> None:
    """
    Select the Numba CUDA device from a string like ``"cuda:0"``.

    Parameters
    ----------
    device :
        Either ``"cuda"`` (interpreted as ``"cuda:0"``) or
        ``"cuda:<index>"``.

    Raises
    ------
    ValueError
        If the string is malformed or the index is not an integer.
    """
    if device == "cuda":
        cuda.select_device(0)
    else:
        prefix = "cuda:"
        if not device.startswith(prefix):
            raise ValueError(
                f"Invalid device string {device!r}, expected format 'cuda:N'"
            )
        idx_str = device[len(prefix) :]
        try:
            idx = int(idx_str)
        except ValueError:
            raise ValueError(f"Invalid CUDA index {idx_str!r} in {device!r}")
        cuda.select_device(idx)


# =============================================================================
# Elliptic K via AGM and z → q map (for block parametrisation)
# =============================================================================


@cuda.jit(device=True, inline=True)
def _agm_K(m: float) -> float:
    """
    Compute the complete elliptic integral K(m) via the AGM method.

    This is a small device helper used inside the z → q kernel.
    """
    tol = 1e-14
    a = 1.0
    b = math.sqrt(1.0 - m)
    it = 0
    # Quadratic convergence; 40 iterations is overkill but safe.
    while abs(a - b) > tol * a and it < 40:
        tmp = 0.5 * (a + b)
        b = math.sqrt(a * b)
        a = tmp
        it += 1
    return math.pi / (2.0 * a)


# 1D CUDA kernel: each thread maps one z → q.
@cuda.jit
def z_to_q_kernel(z, q):
    i = cuda.grid(1)
    if i < z.size:
        # Standard definition of the nome in terms of elliptic K
        q[i] = math.exp(-math.pi * _agm_K(1.0 - z[i]) / _agm_K(z[i]))


def z_to_q_cuda(t: torch.Tensor) -> torch.Tensor:
    """
    Map cross-ratios ``z`` to nomes ``q`` on the GPU.

    Parameters
    ----------
    t :
        CUDA tensor, dtype float32 or float64.  Elements should lie in
        the open interval (0, 1).

    Returns
    -------
    torch.Tensor
        CUDA tensor of the same shape, containing q(z).
    """
    assert t.is_cuda, "Input must be on CUDA device"
    assert t.dtype in (torch.float32, torch.float64)

    z_nb = cuda.as_cuda_array(t)

    # Allocate output on device (Numba array)
    out_nb = cuda.device_array(z_nb.shape, dtype=z_nb.dtype)

    # Launch 1D kernel
    TPB = 16
    blocks = (z_nb.size + TPB - 1) // TPB
    z_to_q_kernel[blocks, TPB](z_nb, out_nb)

    # Wrap Numba device array as a CUDA torch.Tensor (zero-copy when supported)
    return torch.as_tensor(out_nb)


# =============================================================================
# Load packed Virasoro coefficients (numerator / denominator polynomials)
# =============================================================================


_HERE = os.path.dirname(__file__)


def load_coeffs_packed_split(
    path: str = os.path.join(_HERE, "virasoro_coeffs.json")
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load Virasoro recursion polynomial data from JSON and pack into arrays.

    The JSON is expected to contain, for each level k, an entry of the form

    .. code-block:: json

        {
            "<k>": {
                "num": [ [[i, j, l], coeff], ... ],
                "den": [ [[i, j, l], coeff], ... ]
            },
            ...
        }

    Returns
    -------
    idx_n, val_n, ofs_n, idx_d, val_d, ofs_d :
        Packed numerator / denominator data.  For each level ``k``,
        the corresponding slice is obtained as

        * numerator: ``idx_n[ofs_n[k]:ofs_n[k+1]], val_n[ofs_n[k]:ofs_n[k+1]]``
        * denominator: ``idx_d[ofs_d[k]:ofs_d[k+1]], val_d[ofs_d[k]:ofs_d[k+1]]``
    """
    with open(path) as f:
        raw = json.load(f)

    # Sort levels by integer k
    items = sorted(raw.items(), key=lambda kv: int(kv[0]))

    idx_num, val_num, ofs_num = [], [], [0]
    idx_den, val_den, ofs_den = [], [], [0]

    for k_str, rules in items:
        # ---------- numerator ----------
        for (i, j, l), c in rules["num"]:
            idx_num.append((i, j, l))
            val_num.append(float(c))
        ofs_num.append(len(idx_num))

        # ---------- denominator ----------
        for (i, j, l), c in rules["den"]:
            idx_den.append((i, j, l))
            val_den.append(float(c))
        ofs_den.append(len(idx_den))

    # Convert to numpy arrays with stable dtypes for CUDA
    idx_n = np.asarray(idx_num, dtype=np.int32)
    val_n = np.asarray(val_num, dtype=np.float64)
    ofs_n = np.asarray(ofs_num, dtype=np.int32)

    idx_d = np.asarray(idx_den, dtype=np.int32)
    val_d = np.asarray(val_den, dtype=np.float64)
    ofs_d = np.asarray(ofs_den, dtype=np.int32)

    return idx_n, val_n, ofs_n, idx_d, val_d, ofs_d


# =============================================================================
# Build H(c, h, h_ext) table on GPU (analytic Virasoro recursion)
# =============================================================================


@cuda.jit(device=True, inline=True)
def _eval_poly_slice(idx, val, start, stop, b, h, hext):
    """
    Evaluate Σ_t val[t] * b^i * h^j * hext^l over t in [start, stop).

    ``idx`` and ``val`` are the packed polynomial data for one of
    numerator / denominator.
    """
    s = 0.0
    for t in range(start, stop):
        i = idx[t, 0]
        j = idx[t, 1]
        l = idx[t, 2]
        s += val[t] * math.pow(b, i) * math.pow(h, j) * math.pow(hext, l)
    return s


# CUDA kernel:
#   one thread computes one entry H[ith, state, k]
#   - ith   : which (c, h_ext) pair / theory
#   - state : which internal state / column in h_arr
#   - k     : level index
@cuda.jit
def _H_kernel(
    b_arr, hext_arr, h_arr, idx_n, val_n, ofs_n, idx_d, val_d, ofs_d, kmax, Htbl
):
    ith, state, k = cuda.grid(3)

    Nth, Np = h_arr.shape
    assert Nth == b_arr.size
    assert hext_arr.size == Nth
    Nk = kmax + 1

    if ith >= Nth or k >= Nk or state >= Np:
        return

    h = h_arr[ith, state]
    b_val = b_arr[ith]
    hext = hext_arr[ith]

    num = _eval_poly_slice(idx_n, val_n, ofs_n[k], ofs_n[k + 1], b_val, h, hext)
    den = _eval_poly_slice(idx_d, val_d, ofs_d[k], ofs_d[k + 1], b_val, h, hext)

    # Protect against 0/0 at some levels
    Htbl[ith, state, k] = 0.0 if (num == 0.0 and den == 0.0) else num / den


def build_H_cuda(
    c_arr: torch.Tensor,
    h_grid: torch.Tensor,
    hext_arr: torch.Tensor,
    idx_n: np.ndarray,
    val_n: np.ndarray,
    ofs_n: np.ndarray,
    idx_d: np.ndarray,
    val_d: np.ndarray,
    ofs_d: np.ndarray,
    kmax: int,
):
    """
    Build the table H[c, h, h_ext](k) on the GPU, using the closed-form
    rational polynomials encoded in the JSON.

    Parameters
    ----------
    c_arr :
        Tensor of shape ``(N_th,)`` with the central charge of each theory.
    h_grid :
        Tensor of shape ``(N_th, N_state)`` with the internal weights.
    hext_arr :
        Tensor of shape ``(N_th,)`` with the external weights.
    idx_n, val_n, ofs_n, idx_d, val_d, ofs_d :
        Polynomial data from :func:`load_coeffs_packed_split`.
    kmax :
        Maximum Virasoro level to compute.

    Returns
    -------
    H_d :
        Numba device array of shape ``(N_th, N_state, kmax+1)`` with H
        coefficients.
    """
    # Compute Liouville b from c via c = 1 + 6 (b + 1/b)^2
    inner = torch.sqrt(c_arr * c_arr - 26.0 * c_arr + 25.0)
    b_val = cuda.as_cuda_array(
        torch.sqrt(-(c_arr - 13.0 + inner)) / (2.0 * math.sqrt(3.0))
    )

    # Zero-copy views of torch Tensors as Numba arrays
    h_grid_nb = cuda.as_cuda_array(h_grid)
    hext_nb = cuda.as_cuda_array(hext_arr)
    Nth, p = h_grid_nb.shape

    # Copy polynomial data to device
    h_d = cuda.to_device(h_grid_nb)
    idx_n_d, val_n_d, ofs_n_d = map(cuda.to_device, (idx_n, val_n, ofs_n))
    idx_d_d, val_d_d, ofs_d_d = map(cuda.to_device, (idx_d, val_d, ofs_d))

    # Output H table: (Nth, N_state, kmax+1)
    H_d = cuda.device_array((Nth, p, kmax + 1), dtype=np.float64)

    # 3D launch: (ith, state, k)
    TPB1 = (8, 8, 2)  # threads per block along (ith, state, k)
    blocks1 = (
        math.ceil(Nth / TPB1[0]),
        math.ceil(p / TPB1[1]),
        math.ceil((kmax + 1) / TPB1[2]),
    )

    _H_kernel[blocks1, TPB1](
        b_val,
        hext_nb,
        h_d,
        idx_n_d,
        val_n_d,
        ofs_n_d,
        idx_d_d,
        val_d_d,
        ofs_d_d,
        kmax,
        H_d,
    )
    cuda.synchronize()
    return H_d


# =============================================================================
# Theta function truncation and block table kernel
# =============================================================================


@cuda.jit(device=True, inline=True)
def theta3_trunc(q, kmax: int) -> float:
    """
    Truncated Jacobi theta_3(q) = 1 + 2 Σ_{n>=1} q^{n^2} up to n ≈ kmax.
    """
    s = 1.0
    for n in range(kmax):
        s += 2.0 * math.pow(q, (n + 1) * (n + 1))
    return s


# Main kernel that evaluates the Virasoro block in the z-parametrisation
# for all (theory, state, z) combinations and stores it in ``out_z``.
@cuda.jit
def block_table_kernel(
    q_all,
    z_all,  # (N_z_tot,)
    h_vals,  # (N_th, N_state)
    Harr,  # (N_th, N_state, kmax+1)
    hext_arr,
    c_arr,
    kmax,
    kmax1,
    out_z,  # (N_th, N_state, N_z_tot)
):
    iz, state, ith = cuda.grid(3)
    Nth, Np, _ = Harr.shape
    Nz = q_all.size
    assert z_all.size == Nz

    if ith >= Nth or state >= Np or iz >= Nz:
        return

    q = q_all[iz]
    z = z_all[iz]
    h = h_vals[ith, state]
    c = c_arr[ith]
    hext = hext_arr[ith]

    # Σ_k H_k q^{2k}
    qsq, qpow, series = q * q, 1.0, 0.0
    for k in range(kmax + 1):
        if k:
            qpow *= qsq
        series += Harr[ith, state, k] * qpow

    # Prefactor from the mapping to the torus
    t3 = theta3_trunc(q, kmax1)
    exp_pref = (1.0 - c) / 24.0 + h
    exp_z = (c - 1.0) / 24.0 - 2.0 * hext
    exp_th = (c - 1.0) / 2.0 - 16.0 * hext

    pref = (
        math.pow(16.0, exp_pref)
        * math.pow(q, exp_pref)
        * math.pow(1.0 - z, exp_z)
        * math.pow(z, exp_z)
        * math.pow(t3, exp_th)
    )

    out_z[ith, state, iz] = series * pref


# Combine (+z, -z) sheets into G and extract the "identity row" as v(z).
@cuda.jit
def make_G_v_kernel_th(table_z, table_zb, Nz, G, v):
    """
    Combine blocks evaluated at (z, 1-z) and (z̄, 1-z̄) into the matrix
    ``G`` and the vector ``v`` used in the LSQ solve.

    Parameters
    ----------
    table_z, table_zb :
        Arrays of shape ``(N_th, N_state, 2*N_z)`` containing block
        values on the different sheets.
    Nz :
        Number of physical z-points.
    G :
        Output G matrix in "transposed" form, shape ``(N_state+1, N_th, N_z)``.
    v :
        Output vector ``v(z)`` built from the h=0 row, shape
        ``(N_th, N_z)``.
    """
    i0z, i0h, i0th = cuda.grid(3)
    stride_z, stride_h, stride_th = cuda.gridsize(3)
    Nth, Nh, Nqp = table_z.shape

    for iz in range(i0z, Nz, stride_z):
        iz1 = iz + Nz
        for ih in range(i0h, Nh, stride_h):
            for ith in range(i0th, Nth, stride_th):
                prod = (
                    table_z[ith, ih, iz] * table_zb[ith, ih, iz]
                    - table_z[ith, ih, iz1] * table_zb[ith, ih, iz1]
                )
                G[ih, ith, iz] = prod
                if ih == 0:  # h = 0 row → defines v(z)
                    v[ith, iz] = -prod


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

    Parameters
    ----------
    h_mat :
        Tensor of shape ``(N_th, N_state)`` with the internal weights.
    z, zbar :
        Tensors of shape ``(N_z,)`` with the (real parts of) cross-ratios.
    c :
        Tensor of shape ``(N_th,)`` with central charges.
    hext :
        Tensor of shape ``(N_th,)`` with external weights.
    idx_n, val_n, ofs_n, idx_d, val_d, ofs_d :
        Polynomial data from :func:`load_coeffs_packed_split`.
    kmax :
        Maximum Virasoro level for recursion.
    kmax1 :
        Truncation for :func:`theta3_trunc`.
    analytic_H :
        If ``True`` and ``kmax`` is small, use :func:`build_H_cuda`;
        otherwise fall back to the purely recursive
        :func:`calc_H_rec`.

    Returns
    -------
    G_phys :
        Tensor of shape ``(N_th, N_z, N_state)`` with the block matrix
        evaluated at all z, without the identity row.
    v :
        Tensor of shape ``(N_th, N_z)`` with the vector built from the
        h=0 block row.
    """
    Nth, p = h_mat.size()
    assert len(c) == Nth
    assert len(hext) == Nth
    assert z.size() == zbar.size()
    Nz = z.size(0)

    # Add h=0 row at the front (identity block), so we have p+1 states total
    h_all = torch.cat(
        [torch.zeros((Nth, 1), device=h_mat.device, dtype=h_mat.dtype), h_mat], dim=1
    )  # (N_th, p+1)

    # Also evaluate at z, z̄, 1-z, 1-z̄
    z1m = 1 - z
    zbar1m = 1 - zbar

    qqbar_all = z_to_q_cuda(torch.cat((z, zbar, z1m, zbar1m)))
    q = qqbar_all[0:Nz]
    qbar = qqbar_all[Nz : 2 * Nz]
    q1mz = qqbar_all[2 * Nz : 3 * Nz]
    qbar1mz = qqbar_all[3 * Nz :]

    # Stack all nomes and corresponding z's
    q_all = torch.cat([q, q1mz, qbar, qbar1mz], dim=0)
    z_all = torch.cat([z, z1m, zbar, zbar1m], dim=0)

    Nz_tot = len(z_all)  # total number of q's

    # Build H either from analytic formula or via recursive calc_H_rec
    if kmax <= 4 and analytic_H:
        Harr = build_H_cuda(
            c, h_all, hext, idx_n, val_n, ofs_n, idx_d, val_d, ofs_d, kmax
        )
    else:
        # Note: calc_H_rec expects (c, hext, hext, h_all, kmax_eff)
        Harr = calc_H_rec(c, hext, hext, h_all, kmax + 2)

    # Zero-copy conversion to Numba device arrays
    h_d = cuda.as_cuda_array(h_all)
    hext_d = cuda.as_cuda_array(hext)
    c_d = cuda.as_cuda_array(c)

    qs_d = cuda.as_cuda_array(q_all)
    zs_d = cuda.as_cuda_array(z_all)

    H_d = cuda.as_cuda_array(Harr)
    tbl_z = cuda.device_array((Nth, p + 1, Nz_tot), np.float64)

    # Launch block_table_kernel on (z, state, theory)
    TPB1 = (2, 8, 8)  # threads per block along (iz, state, ith)
    blocks1 = (
        math.ceil(Nz_tot / TPB1[0]),
        math.ceil((p + 1) / TPB1[1]),
        math.ceil(Nth / TPB1[2]),
    )

    block_table_kernel[blocks1, TPB1](
        qs_d, zs_d, h_d, H_d, hext_d, c_d, kmax, kmax1, tbl_z
    )
    cuda.synchronize()

    # Split table into front (z,z̄) vs back (1-z,1-z̄) pieces
    G_big = cuda.device_array((p + 1, Nth, Nz), np.float64)
    v_d = cuda.device_array((Nth, Nz), np.float64)

    tbl_zb = tbl_z[:, :, 2 * Nz :]
    tbl_z_front = tbl_z[:, :, : 2 * Nz]

    make_G_v_kernel_th[blocks1, TPB1](tbl_z_front, tbl_zb, np.int32(Nz), G_big, v_d)
    cuda.synchronize()

    # Back to torch tensors
    G_all = torch.as_tensor(G_big)  # shape: (p+1, N_th, N_z)
    v = torch.as_tensor(v_d)  # shape: (N_th, N_z)

    # Discard the identity row (h=0), reshape to (N_th, N_z, p)
    G_phys = G_all[1:].permute(1, 2, 0)  # (N_th, N_z, p)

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
    device: str = "cuda",
    analytic_H: bool = False,
):
    """
    Solve for OPE coefficients c_{n,state} by least squares over batches
    of z, and compute residuals.

    Parameters
    ----------
    h :
        Tensor of shape ``(N_th, N_state)`` with internal weights.
    z, zbar :
        Tensors of shape ``(N_z,)`` with the (real parts of) cross-ratios.
    hext :
        Tensor of shape ``(N_th,)`` with external weights.
    c :
        Tensor of shape ``(N_th,)`` with central charges.
    coeffs :
        Tuple ``(idx_n, val_n, ofs_n, idx_d, val_d, ofs_d)`` from
        :func:`load_coeffs_packed_split`.
    N_lsq :
        Number of z-points per least-squares batch (N_z must be multiple of this).
    kmax, kmax1 :
        Truncation parameters (levels, theta3 truncation).
    device :
        Torch device string for final tensors (``"cuda"`` or ``"cpu"``).
    analytic_H :
        Whether to use analytic H when possible.

    Returns
    -------
    c_sol :
        Tensor of shape ``(N_stat, N_th, N_state)`` with LSQ solutions
        per z-batch, where ``N_stat = N_z / N_lsq``.
    residual :
        Tensor of shape ``(N_stat, N_th)`` with residual norms per batch
        and theory.
    """
    idx_n, val_n, ofs_n, idx_d, val_d, ofs_d = coeffs
    N_z = len(z)
    N_th = len(h)
    assert len(c) == N_th
    assert len(hext) == N_th
    assert N_z % N_lsq == 0, "N_z should be integer times N_lsq"
    N_stat = N_z // N_lsq  # number of z-batches

    N_state = len(h[0])
    G, v = build_G_v_th_batch(
        h,
        z,
        zbar,
        c,
        hext,
        idx_n,
        val_n,
        ofs_n,
        idx_d,
        val_d,
        ofs_d,
        kmax=kmax,
        kmax1=kmax1,
        analytic_H=analytic_H,
    )

    # Arrange G into shape (N_stat, N_th, N_lsq, N_state)
    G = torch.as_tensor(G, device=device)
    G = G.view((N_th, N_stat, N_lsq, N_state)).permute(
        1, 0, 2, 3
    )  # (N_stat, N_th, N_lsq, N_state)

    # v has shape (N_th, N_z) → reshape consistent with G
    v = torch.as_tensor(v, device=device)
    v = v.reshape((N_th, N_stat, N_lsq)).permute(1, 0, 2)  # (N_stat, N_th, N_lsq)

    # Solve per (batch, theory) the LSQ problem G c ≈ v.
    c_sol = torch.linalg.lstsq(G, v).solution  # (N_stat, N_th, N_state)

    # Predicted values G · c
    Gc = torch.einsum("sgzn,sgn->sgz", G, c_sol)

    # Residuals per z, then sum over z
    residual_vector = Gc - v  # (N_stat, N_th, N_lsq)
    residual = torch.einsum(
        "sgz,sgz->sg", residual_vector, residual_vector
    )  # (N_stat, N_th)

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
    device: str = "cuda",
    analytic_H: bool = False,
):
    """
    Compute a reward based on the relative standard deviation of OPE
    coefficients over different z-batches.

    Parameters
    ----------
    theory :
        Tensor of shape ``(N_th, N_state + 2)``.  The last two columns
        are ``(c, h_ext)``; the preceding columns are internal weights.
    z, zbar :
        Tensors of shape ``(N_z,)`` with the (real parts of) cross-ratios
        for the LSQ.
    coeffs :
        Tuple from :func:`load_coeffs_packed_split`.
    N_lsq :
        Number of z-points per LSQ batch.
    kmax, kmax1 :
        Truncation parameters.
    n_states_rew :
        Number of lowest states to include in the reward.
    device :
        Torch device string.
    analytic_H :
        Whether to use analytic H when available.

    Returns
    -------
    r :
        Tensor of shape ``(N_th,)`` with the reward per theory (more
        positive → more stable OPE coefficients).
    c_mean :
        Tensor of shape ``(N_th, N_state)`` with mean OPE coefficients
        over z-batches.
    c_std :
        Tensor of shape ``(N_th, N_state)`` with standard deviations of
        OPE coefficients over z-batches.
    """
    set_numba_device(device)

    # Split theory matrix into (h's, c, h_ext)
    h = theory[:, :-2]
    c_val = theory[:, -2]
    hext = theory[:, -1]

    # Solve LSQ for c_n and get batch-wise residuals
    cs, _ = calculate_c_rew_th(
        h,
        z,
        zbar,
        hext,
        c_val,
        coeffs,
        N_lsq,
        kmax,
        kmax1,
        device=device,
        analytic_H=analytic_H,
    )

    # Average / std over batches (axis 0)
    c_mean = torch.mean(cs, 0)  # [N_th, N_state]
    c_std = torch.std(cs, 0)  # [N_th, N_state]

    # Relative std for first few states
    r_stat = c_std / c_mean  # [N_th, N_state]
    r = -torch.sum(torch.log(torch.abs(r_stat[:, 0:n_states_rew])), dim=1)  # [N_th]

    return r, c_mean, c_std


# =============================================================================
# Utility: sample z points in (0, 1) × (0, 1) via clipped Gaussian
# =============================================================================


def generate_gaussian_points_positive(
    n: int,
    mean: float = 0.5,
    std: float = 0.1,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
):
    """
    Sample ``n`` points (x, y) ~ N(mean, std^2) and clamp them into (0.01, 0.99).

    This is useful for generating random cross-ratios z = x + i y that
    stay away from the boundaries.

    Parameters
    ----------
    n :
        Number of points to sample.
    mean :
        Mean of the Gaussian.
    std :
        Standard deviation of the Gaussian.
    device :
        Device for the returned tensors.

    Returns
    -------
    x, y :
        1D CUDA/CPU tensors of length ``n`` with values in [0.01, 0.99].
    """
    x = torch.clamp(
        torch.normal(mean=mean, std=std, size=(n,), device=device, dtype=torch.float64),
        0.01,
        0.99,
    )
    y = torch.clamp(
        torch.normal(mean=mean, std=std, size=(n,), device=device, dtype=torch.float64),
        0.01,
        0.99,
    )
    return x, y


# Convenience wrappers used by the minimal-model utilities
# --------------------------------------------------------


def generate_gaussian_points(
    n: int,
    std: float = 0.1,
    device: torch.device | str = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
):
    """
    Backwards-compatible alias for a centred Gaussian sampler.

    Returns
    -------
    z, zbar :
        Two 1D tensors of length ``n``; in practice we just sample
        the real and imaginary parts independently.
    """
    if isinstance(device, str):
        device = torch.device(device)
    return generate_gaussian_points_positive(n, mean=0.5, std=std, device=device)


def generate_uniform_points(
    n: int,
    low: float = 0.01,
    high: float = 0.99,
    device: torch.device | str = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
):
    """
    Sample ``n`` points uniformly in ``[low, high]`` for both z and z̄.
    """
    if isinstance(device, str):
        device = torch.device(device)
    z = torch.empty(n, device=device, dtype=torch.float64).uniform_(low, high)
    zbar = torch.empty(n, device=device, dtype=torch.float64).uniform_(low, high)
    return z, zbar


def generate_truncated_gaussian_points(
    n: int,
    std: float = 0.1,
    low: float = 0.01,
    device: torch.device | str = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
):
    """
    Sample from a Gaussian and clamp into ``[low, 1-low]`` in both
    directions.  This mirrors the original behaviour used in the
    minimal-model scans.
    """
    if isinstance(device, str):
        device = torch.device(device)
    upper = 1.0 - low
    x = torch.clamp(
        torch.normal(0.5, std, size=(n,), device=device, dtype=torch.float64),
        low,
        upper,
    )
    y = torch.clamp(
        torch.normal(0.5, std, size=(n,), device=device, dtype=torch.float64),
        low,
        upper,
    )
    return x, y
