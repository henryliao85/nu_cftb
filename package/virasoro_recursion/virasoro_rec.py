"""
Virasoro recursion (Numba-CUDA + PyTorch)

This module exposes a single high-level function:

    calc_H_rec(c_arr, hL_arr, hH_arr, h_arr, NN, print_time=False)

which computes the Virasoro block coefficients H_k(h) up to level NN
using Zamolodchikov's recursion, on the GPU.

All other functions are internal helpers / CUDA kernels.
"""

import math
import os
import time

import numpy as np
import torch
from numba import cuda


# Folder containing this file, used to locate the precomputed .npy data
_HERE = os.path.dirname(__file__)


# ============================================================================
#  Device helpers: λ_{p,q}, h_{m,n}, denominators etc.
# ============================================================================


@cuda.jit(device=True, inline=True)
def denom(m, n, b):
    """
    Product in the denominator of R_{m,n}.

    prod = ∏_{k,l} ½ (k / b + l b)
    over (k,l) in [-m+1..m] × [-n+1..n],
    excluding (k,l) = (0,0) and (k,l) = (m,n).

    All of this is done in complex arithmetic (0j).
    """
    prod = 1 + 0j  # complex unity
    for k in range(-m + 1, m + 1):
        for l in range(-n + 1, n + 1):
            if (k == 0 and l == 0) or (k == m and l == n):
                continue
            prod *= 0.5 * (k / b + l * b)
    return prod


@cuda.jit(device=True, inline=True)
def lam_pq(p, q, b):
    """
    λ_{p,q} = ½ (p / b + q b).
    """
    return 0.5 * (p / b + q * b)


@cuda.jit(device=True, inline=True)
def Ppq(b, lam_L2, lam_H2, p, q):
    """
    Building block P_{p,q} entering R_{m,n}.

    Depends on λ_{p,q}, λ_L^2, λ_H^2.
    """
    lam2 = lam_pq(p, q, b) ** 2
    return (lam2 - 4 * lam_L2) * (lam2 - 4 * lam_H2) * lam2 * lam2


@cuda.jit(device=True, inline=True)
def hmn(b, m, n):
    """
    Degenerate weight h_{m,n}(b) :

        h_{m,n} = ¼ (b + 1/b)^2 - λ_{m,n}^2
    """
    return 0.25 * (b + 1 / b) ** 2 - lam_pq(m, n, b) ** 2


# ============================================================================
#  Kernel: compute R_{m,n}(c, h_L, h_H, b) table
# ============================================================================


@cuda.jit
def calc_Rmn_kernel(NN, lam_L2_arr, lam_H2_arr, b_arr, R):
    """
    Fill R[th, m, n] for all theories th and (m,n) up to level NN.

    Parameters
    ----------
    NN : int
        Max level (even).
    lam_L2_arr, lam_H2_arr, b_arr : 1D device arrays, length Nth
    R : device array, shape (Nth, NN+1, NN+1), complex128
        Output table of R_{m,n}.
    """
    Nth = b_arr.size
    i = cuda.grid(1)
    if i >= Nth:
        return

    b = b_arr[i]
    lam_L2 = lam_L2_arr[i]
    lam_H2 = lam_H2_arr[i]

    # Hand-coded low levels (same as original code)
    R[i, 1, 2] = 2 * Ppq(b, lam_L2, lam_H2, 0, 1) / denom(1, 2, b)
    R[i, 2, 1] = 2 * Ppq(b, lam_L2, lam_H2, 1, 0) / denom(2, 1, b)
    R[i, 2, 2] = (
        2
        * Ppq(b, lam_L2, lam_H2, 1, -1)
        * Ppq(b, lam_L2, lam_H2, 1, 1)
        / denom(2, 2, b)
    )

    # m even, n = 1
    for m in range(4, NN + 1, 2):
        fac = Ppq(b, lam_L2, lam_H2, m - 1, 0) * lam_pq(m, 1, b) / lam_pq(m - 2, 1, b)
        for nn in (0, 1):
            for k in (-m + 1, -m + 2, m - 1, m):
                fac *= 2 / (k / b + nn * b)
        R[i, m, 1] = R[i, m - 2, 1] * fac

    # n = 2
    for m in range(3, NN + 1):
        fac = (
            Ppq(b, lam_L2, lam_H2, m - 1, -1)
            * Ppq(b, lam_L2, lam_H2, m - 1, 1)
            * lam_pq(m, 2, b)
            / lam_pq(m - 2, 2, b)
        )
        for nn in (-1, 0, 1, 2):
            for k in (-m + 1, -m + 2, m - 1, m):
                fac *= 2 / (k / b + nn * b)
        R[i, m, 2] = R[i, m - 2, 2] * fac

    # General (m, n ≥ 3) with mn even
    for m in range(1, NN + 1):
        for n in range(3, NN // m + 1):
            if (m * n) & 1:
                continue  # skip odd mn
            fac = lam_pq(m, n, b) / lam_pq(m, n - 2, b)
            for p in range(-m + 1, m, 2):
                fac *= Ppq(b, lam_L2, lam_H2, p, n - 1)
            for nn in (-n + 1, -n + 2, n - 1, n):
                for k in range(-m + 1, m + 1):
                    fac *= 2 / (k / b + nn * b)
            R[i, m, n] = R[i, m, n - 2] * fac


# ============================================================================
#  Precomputed combinatorics for (m,n) pairs: FACTORS / COUNTS / ALL_MN
# ============================================================================

# These arrays encode, for each even level k:
#   - which (m,n) pairs satisfy m n = k
#   - how many such pairs there are
#
# They are precomputed offline and stored as .npy files.

FACTORS_CONST = np.load(os.path.join(_HERE, "precalculated_data", "factors.npy"))
COUNTS_CONST = np.load(os.path.join(_HERE, "precalculated_data", "counts.npy"))

ALL_MN = np.load(
    os.path.join(_HERE, "precalculated_data", "mn_pairs.npy")
)  # shape (tot_mn, 2)
ALL_COUNTS = np.load(
    os.path.join(_HERE, "precalculated_data", "mn_counts.npy")
)  # shape (max_k_half,)

# Number of (m,n) pairs for the *maximal* NN supported by the data.
# Used to size the CUDA thread block in calc_Hmn_all_k.
mn_map_np = np.load(os.path.join(_HERE, "precalculated_data", "mn_map.npy"))
tot_mn, _ = mn_map_np.shape


@cuda.jit(device=True, inline=False)
def get_mn(k):
    """
    For a given even k, return:
      - count of (m,n) with m n = k
      - a view of their (m,n) pairs

    Both are pulled from small constant arrays FACTORS_CONST and COUNTS_CONST.
    """
    factors = cuda.const.array_like(FACTORS_CONST)
    counts = cuda.const.array_like(COUNTS_CONST)
    return counts[k // 2 - 1], factors[k // 2 - 1]


# ============================================================================
#  Kernel: recursive computation of H_{m,n}(k) for all (m,n)
# ============================================================================


@cuda.jit(fastmath=True)
def calc_Hmn_all_k(b_arr, NN, R, Hmn):
    """
    Compute H_{m,n}(k) for all (m,n) with m n ≤ NN, for all even k ≤ NN.

    Launch config:
        - One block per theory (th = blockIdx.x)
        - One thread per (m,n) pair (tid = threadIdx.x)
      where the list of (m,n) for the chosen NN comes from ALL_MN / ALL_COUNTS.

    Inside each block:
        - We loop over k = 2, 4, ..., NN
        - Each thread updates Hmn[th, k, m, n] using already-computed
          Hmn[th, k - i, ...] values, with a barrier (syncthreads) between k's.
    """
    # Small lookup table, truncated to NN//2 entries
    all_factors = cuda.const.array_like(ALL_MN[: NN // 2])
    all_counts = ALL_COUNTS[NN // 2 - 1]

    th = cuda.blockIdx.x  # which theory
    tid = cuda.threadIdx.x  # which (m,n) entry

    if th >= b_arr.size:
        return

    active = tid < all_counts  # only first all_counts threads are used

    if active:
        m = all_factors[tid, 0]
        n = all_factors[tid, 1]
        b = b_arr[th]

    # We assume Hmn[th, 0, ...] = 0 has been set outside
    # Now fill Hmn[th, k, m, n] for k = 2, 4, ..., NN
    for k in range(2, NN + 1, 2):
        sum_val = 0.0 + 0j

        if active:
            # recursion over i = 2,4,...,k
            for i in range(2, k + 1, 2):
                count_l, factor_l = get_mn(i)
                for l in range(count_l):
                    ml = factor_l[l, 0]
                    nl = factor_l[l, 1]
                    denom_val = hmn(b, m, n) + m * n - hmn(b, ml, nl)

                    if i == k:
                        sum_val += R[th, ml, nl] / denom_val
                    else:
                        sum_val += R[th, ml, nl] / denom_val * Hmn[th, k - i, ml, nl]

            Hmn[th, k, m, n] = sum_val

        # Synchronise within the block so that Hmn[th, k, ...] is fully written
        # before we move on to k+2 (which depends on it).
        cuda.syncthreads()


# ============================================================================
#  Kernel: build H_k(h) from H_{m,n}(k) and R_{m,n}
# ============================================================================


@cuda.jit(fastmath=True)
def calc_H_kernel(b_arr, NNhalf, R, Hmn, H, h_arr):
    """
    Compute H_k(h) for each theory and state:

        H_k(h) = Σ_{m,n} R_{m,n} * F_{m,n,k}(h)

    where F_{m,n,k} are the recursion factors built from Hmn.

    Parameters
    ----------
    b_arr : device array, shape (Nth,)
    NNhalf : int
        Max k/2, i.e. NNhalf = NN // 2.
    R : device array, shape (Nth, NN+1, NN+1)
    Hmn : device array, shape (Nth, NN+1, NN+1, NN+1)
    H : device array, shape (Nth, Nst, NNhalf+1)
        Output: H[th, st, khalf] where k = 2*khalf.
        We assume H[..., 0] = 1+0j has been set outside.
    h_arr : device array, shape (Nth, Nst)
        Internal weights h for each theory and state.
    """
    Nth, Nst = h_arr.shape

    st, th, khalf = cuda.grid(3)
    if th >= Nth or khalf > NNhalf or st >= Nst:
        return

    k = 2 * khalf
    b = b_arr[th]
    h = h_arr[th, st]

    if k == 0:
        # Already set to 1+0j on the host; we just enforce it here as well.
        H[th, st, 0] = 1.0 + 0j
        return

    sum_val = 0.0 + 0j

    # Recursion over i = 2,4,...,k
    for i in range(2, k + 1, 2):
        count, factor = get_mn(i)
        for l in range(count):
            ml = factor[l, 0]
            nl = factor[l, 1]
            denom_val = h - hmn(b, ml, nl)

            if i == k:
                sum_val += R[th, ml, nl] / denom_val
            else:
                sum_val += R[th, ml, nl] / denom_val * Hmn[th, k - i, ml, nl]

    H[th, st, khalf] = sum_val


# ============================================================================
#  Public API: calc_H_rec
# ============================================================================


def calc_H_rec(c_arr, hL_arr, hH_arr, h_arr, NN, print_time: bool = False):
    """
    Compute Virasoro recursion coefficients H_k(h) up to level NN.

    This is the *recursive* (non-analytic) computation used when
    build_H_cuda is not available or when we want to go to higher kmax.

    Parameters
    ----------
    c_arr : torch.Tensor, shape (Nth,)
        Central charge for each theory.
    hL_arr : torch.Tensor, shape (Nth,)
        Left/external weight.
    hH_arr : torch.Tensor, shape (Nth,)
        Right/external weight.
    h_arr : torch.Tensor, shape (Nth, Nst)
        Internal weights for each theory (rows) and state (columns).
    NN : int
        Maximum Virasoro level. Must be even.
    print_time : bool, optional
        If True, print kernel timings in milliseconds.

    Returns
    -------
    H_real : torch.Tensor, shape (Nth, Nst, NN//2 + 1), real-valued
        H_real[th, st, khalf] corresponds to level k = 2*khalf.
        (The k=0 slice is identically 1.)
    """
    assert NN & 1 == 0, "NN must be even"
    NNhalf = NN // 2

    # Ensure everything is complex128 and stay on the same device as c_arr.
    c_arr = c_arr.to(torch.complex128)
    hL_arr = hL_arr.to(torch.complex128)
    hH_arr = hH_arr.to(torch.complex128)
    h_arr = h_arr.to(torch.complex128)

    device = c_arr.device
    Nth, Nst = h_arr.shape

    # ------------------------------------------------------------------
    # Liouville parameter b (complex), then λ_L^2, λ_H^2
    # ------------------------------------------------------------------
    # c = 1 + 6(b + 1/b)^2 ⇒ solve for b (branch choice as in original code)
    b = torch.sqrt(c_arr - 13 + torch.sqrt(c_arr * c_arr - 26 * c_arr + 25)) / (
        2 * math.sqrt(3)
    )
    lam_L2 = 0.25 * (b + 1 / b) ** 2 - hL_arr
    lam_H2 = 0.25 * (b + 1 / b) ** 2 - hH_arr

    # ------------------------------------------------------------------
    # Allocate R_{m,n}, H_{m,n}(k), and H_k(h)
    # ------------------------------------------------------------------
    R = torch.zeros((Nth, NN + 1, NN + 1), dtype=torch.complex128, device=device)
    Hmn = torch.zeros(
        (Nth, NN + 1, NN + 1, NN + 1), dtype=torch.complex128, device=device
    )
    H = torch.zeros((Nth, Nst, NNhalf + 1), dtype=torch.complex128, device=device)
    H[..., 0] = 1 + 0j  # k=0 slice

    # ------------------------------------------------------------------
    # Convert to Numba device arrays (zero-copy views)
    # ------------------------------------------------------------------
    R_nb = cuda.as_cuda_array(R)
    Hmn_nb = cuda.as_cuda_array(Hmn)
    H_nb = cuda.as_cuda_array(H)
    lam_L2_nb = cuda.as_cuda_array(lam_L2)
    lam_H2_nb = cuda.as_cuda_array(lam_H2)
    b_nb = cuda.as_cuda_array(b)
    h_nb = cuda.as_cuda_array(h_arr)

    # ------------------------------------------------------------------
    # 1) Compute R_{m,n} for all theories
    # ------------------------------------------------------------------
    TPB = 64
    blocks = math.ceil(Nth / TPB)

    start = time.time()
    calc_Rmn_kernel[blocks, TPB](NN, lam_L2_nb, lam_H2_nb, b_nb, R_nb)
    cuda.synchronize()
    if print_time:
        print(f"Rmn kernel time: {(time.time() - start) * 1000:.2f} ms")

    # ------------------------------------------------------------------
    # 2) Compute H_{m,n}(k) via recursion (one block per theory)
    # ------------------------------------------------------------------
    threads = tot_mn  # one thread per (m,n) pair
    blocks = Nth  # one block per theory

    start = time.time()
    calc_Hmn_all_k[blocks, threads](b_nb, NN, R_nb, Hmn_nb)
    cuda.synchronize()
    if print_time:
        print(f"Hmn kernel time: {(time.time() - start) * 1000:.2f} ms")

    # ------------------------------------------------------------------
    # 3) Build H_k(h) from R and Hmn
    # ------------------------------------------------------------------
    TPB1 = (2, 16, 16)  # (st, th, khalf)
    blocks1 = (
        math.ceil(Nst / TPB1[0]),
        math.ceil(Nth / TPB1[1]),
        math.ceil((NNhalf + 1) / TPB1[2]),
    )

    start = time.time()
    calc_H_kernel[blocks1, TPB1](b_nb, NNhalf, R_nb, Hmn_nb, H_nb, h_nb)
    cuda.synchronize()
    if print_time:
        print(f"H kernel time: {(time.time() - start) * 1000:.2f} ms")

    # Return the real part as a Torch tensor (same format as before)
    return torch.as_tensor(H).real
