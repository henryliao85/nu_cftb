"""
Minimal-model utilities and plotting helpers.

This module provides two main pieces of functionality:

1.  A small helper class :class:`Minimal_model` which enumerates 2D
    Virasoro minimal models in a chosen region of parameter space
    (internal weight ``h_int``, central charge ``c`` and external
    weight ``h_ext``), and (optionally) evaluates a Virasoro–block
    based reward for each spectrum.

2.  A :class:`Plotting` helper with a couple of convenience routines
    for visualising candidate spectra and minimal-model spectra in 2D
    or 3D using Matplotlib.

The reward is computed via least-squares stability of OPE coefficients
using the functions exposed in :mod:`virasoro_recursion.env_th`.
"""

from __future__ import annotations

import math
import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union, Literal

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import itertools

from .virasoro_recursion.env_th import (
    least_sq_std_rew_and_c_th,
    load_coeffs_packed_split,
    generate_gaussian_points,
    generate_uniform_points,
    generate_truncated_gaussian_points,
)

# Pre-load the packed Virasoro recursion coefficients once at import time.
coeffs = load_coeffs_packed_split()


# ============================================================================
# Configuration dataclasses
# ============================================================================


@dataclass
class RewardArgs:
    """
    Configuration for evaluating the Virasoro LSQ-based reward.

    Attributes
    ----------
    recur :
        Maximum recursion level (kmax) used in the Virasoro block
        evaluation for the reward.
    N_lsq :
        Number of z-points per least-squares batch.
    n_states_rew :
        Number of lowest-lying internal states included in the reward.
    z_method :
        How to sample the cross-ratios z (choices: "uniform",
        "gaussian", "truncated gaussian").
    n_z :
        Total number of z points used.
    std_z :
        Standard deviation for Gaussian sampling methods.
    low :
        Lower cut-off used for the truncated Gaussian sampling
        (values are clamped into [low, 1-low]).
    device :
        Torch device on which all tensors are allocated.
    dtype :
        Torch dtype for spectra and z sampling.
    """

    recur: int = 10
    N_lsq: int = 20
    n_states_rew: int = 3
    z_method: Literal["uniform", "gaussian", "truncated gaussian"] = "gaussian"
    n_z: int = 400
    std_z: float = 0.1
    low: float = 0.1
    device: Optional[torch.device] = (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    dtype: Optional[torch.dtype] = torch.float64


@dataclass
class SpectralRanges_Args:
    """
    Simple container for the scan ranges in (h_int, c, h_ext).

    All attributes are (min, max) pairs.  A small sanity check is
    performed in :meth:`__post_init__`.
    """

    hint_range: Tuple[float, float]
    c_range: Tuple[float, float]
    hext_range: Tuple[float, float]

    def __post_init__(self) -> None:
        for name, (lo, hi) in {
            "hint_range": self.hint_range,
            "c_range": self.c_range,
            "hext_range": self.hext_range,
        }.items():
            if lo > hi:
                raise ValueError(
                    f"{name}: lower bound must be <= upper bound, got {lo} > {hi}"
                )


# ============================================================================
# Minimal-model utilities
# ============================================================================


class Minimal_model_utils:
    """
    Static helpers for minimal-model data: central charge, conformal
    weights, fusion rules, and basic reward evaluation.
    """

    # ------------------------------------------------------------------ #
    # Basic minimal-model formulae                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def calc_central(p: int, q: int) -> float:
        """
        Central charge for the (p, q) minimal model:

            c = 1 - 6 (p - q)^2 / (p q)
        """
        return 1.0 - 6.0 * (p - q) * (p - q) / (p * q)

    @staticmethod
    def calc_h(r, s, p: int, q: int):
        """
        Kac formula for conformal weights:

            h_{r,s} = ((r p - s q)^2 - (p - q)^2) / (4 p q)

        Parameters can be scalars or NumPy arrays.
        """
        return ((r * p - s * q) ** 2 - (p - q) ** 2) / (4 * p * q)

    @staticmethod
    def fusion_rule(
        r: np.ndarray,
        s: np.ndarray,
        p: int,
        q: int,
        num_internal: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the set of internal conformal weights that appear in the
        fusion of primaries labelled by (r_i, s_i) for a (p, q) minimal
        model.

        Parameters
        ----------
        r, s :
            1D arrays of equal length.  Each pair (r[i], s[i]) labels a
            primary.
        p, q :
            Minimal-model integers.
        num_internal :
            If given, we only keep those fusions whose number of
            internal primaries matches ``num_internal + 1`` (including
            the identity, which is later removed).

        Returns
        -------
        h_int_list :
            Array of shape (N_keep, N_internal) with internal h's,
            identity removed and sorted along the internal index.
        rs_list :
            Array of shape (N_keep, 2) with the corresponding (r, s).
        """
        assert (
            r.shape == s.shape and r.ndim == 1
        ), "r, s have to be 1D arrays of the same shape"

        r_max = np.minimum(2 * r - 1, 2 * q - 2 * r - 1)
        s_max = np.minimum(2 * s - 1, 2 * p - 2 * s - 1)
        n_r = ((r_max - 1) // 2) + 1
        n_s = ((s_max - 1) // 2) + 1
        total_candidates = n_r * n_s

        if num_internal is not None:
            mask = total_candidates == num_internal + 1
        else:
            mask = np.ones_like(total_candidates, dtype=bool)

        keep_idx = np.flatnonzero(mask)

        h_int_list: List[List[float]] = []
        rs_list: List[np.ndarray] = []
        for i in keep_idx:
            rp = np.arange(1, r_max[i] + 1, 2)
            sp = np.arange(1, s_max[i] + 1, 2)
            rr, ss = np.meshgrid(rp, sp, indexing="ij")
            h = Minimal_model_utils.calc_h(rr, ss, p, q)
            mask_nonzero = h != 0  # remove identity
            h, rr, ss = h[mask_nonzero], rr[mask_nonzero], ss[mask_nonzero]
            rs_pair = np.array([r[i], s[i]])
            h_int_list.append(sorted(h))
            rs_list.append(rs_pair)

        return np.array(h_int_list), np.array(rs_list)

    # ------------------------------------------------------------------ #
    # Reward evaluation                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def base_reward_c_e_i(
        x: torch.Tensor, args: RewardArgs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate the Virasoro LSQ reward for a batch of spectra.

        Parameters
        ----------
        x :
            Tensor of shape ``(B, D)`` or ``(D,)``.  The last two entries
            are interpreted as ``(c, h_ext)``; everything before that is
            treated as internal weights.
        args :
            Reward / sampling configuration.

        Returns
        -------
        Rf :
            Tensor of shape ``(B,)`` with the reward per spectrum.
        c_mean :
            Tensor of shape ``(B, N_state)`` with mean OPE coefficients.
        """
        # Make sure we always work with a batch dimension.
        if x.dim() == 1:
            x = x.unsqueeze(0)

        B, D = x.shape
        num_params = D - 2  # all but (c, h_ext)

        # Assemble theory tensor expected by least_sq_std_rew_and_c_th:
        # [ internal h's ... | c | h_ext ]
        S = torch.empty((B, D), device=args.device, dtype=args.dtype)
        S[:, :num_params] = x[:, :num_params]
        S[:, num_params] = x[:, -2]  # central charge
        S[:, num_params + 1] = x[:, -1]  # external weight

        # Sample z, z̄ according to the chosen strategy.
        if args.z_method == "uniform":
            z, zbar = generate_uniform_points(args.n_z, device=args.device)
        elif args.z_method == "gaussian":
            z, zbar = generate_gaussian_points(
                args.n_z, std=args.std_z, device=args.device
            )
        elif args.z_method == "truncated gaussian":
            z, zbar = generate_truncated_gaussian_points(
                args.n_z, std=args.std_z, low=args.low, device=args.device
            )
        else:
            raise ValueError(
                "Unknown z sampling method "
                f"{args.z_method!r}; use 'uniform', 'gaussian' or 'truncated gaussian'."
            )

        # LSQ-based reward + average OPE coefficients
        Rf, c_mean, _ = least_sq_std_rew_and_c_th(
            S,
            z,
            zbar,
            coeffs,
            N_lsq=args.N_lsq,
            kmax=args.recur,
            kmax1=args.recur,
            n_states_rew=args.n_states_rew,
            device=str(args.device),
        )

        # If for some reason the LSQ failed and produced NaNs, clamp
        # them to a very bad reward so they are ignored downstream.
        nan_mask = torch.isnan(Rf)
        if nan_mask.any():
            Rf = torch.where(nan_mask, torch.full_like(Rf, -1e4), Rf)

        return Rf, c_mean


    # ------------------------------------------------------------------ #
    # Small helpers on DataFrames                                       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def merge_data_list(df: Union[pd.DataFrame, List[pd.DataFrame]]) -> pd.DataFrame:
        """
        Merge either a single DataFrame, or a list of
        ``{"data": DataFrame}`` dictionaries as used by the plotting
        helpers.
        """
        if isinstance(df, list):
            df_collection = [d["data"] for d in df]
            df_complete = pd.concat(df_collection, axis=0)
        else:
            df_complete = df
        return df_complete

    def get_bound(
        self,
        df: Union[pd.DataFrame, List[pd.DataFrame]],
        reward_thred: float,
        view: Literal["df", "dict"] = "df",
    ) -> Union[pd.DataFrame, Dict[str, Tuple[float, float]]]:
        """
        Given one or more DataFrames containing spectra and a minimum
        reward threshold, compute the min / max of the spectral
        parameters over the surviving rows.

        Parameters
        ----------
        df :
            Either a single DataFrame or a list of ``{"data": df}``
            dictionaries.
        reward_thred :
            Only rows with ``reward >= reward_thred`` are kept.
        view :
            If "df", return a DataFrame with columns "min" and "max";
            otherwise return a dict mapping each spectral column to
            (min, max).

        Returns
        -------
        bound_df :
            DataFrame or dict with the bounds for each spectral column.
        """
        df_complete = self.merge_data_list(df)
        df_complete = filter_data_by_rew(
            df_complete, min_val=reward_thred, max_val=df_complete["reward"].max()
        )

        # Skip the (p, q, r, s) index columns and the reward column.
        cols = df_complete.columns[4:-1]
        min_val = df_complete[cols].min()
        max_val = df_complete[cols].max()

        if view == "df":
            bound_df = pd.DataFrame({"min": min_val, "max": max_val})
        else:
            bound_df = {
                f"{col}": (float(min_val[col]), float(max_val[col])) for col in cols
            }
        return bound_df


class Minimal_model(Minimal_model_utils):
    """
    Thin wrapper around :class:`Minimal_model_utils` that keeps a
    default set of spectral ranges and exposes higher-level methods for
    scanning minimal models.
    """

    def __init__(self, ranges: SpectralRanges_Args):
        self.ranges = ranges

    # ------------------------------------------------------------------ #
    # Grid scan in (h_int, c, h_ext)                                    #
    # ------------------------------------------------------------------ #

    def grid_reward(
        self,
        grid_num: int,
        reward_args: RewardArgs,
        ranges: Optional[SpectralRanges_Args] = None,
    ) -> pd.DataFrame:
        """
        Evaluate the reward on a simple rectangular grid in the
        (h_int, c, h_ext) space.

        Returns a DataFrame with columns::

            p, q, r, s, h_int_0, c, h_ext, reward
        """
        if ranges is None:
            ranges = self.ranges

        hint_collect = np.linspace(ranges.hint_range[0], ranges.hint_range[1], grid_num)
        c_collect = np.linspace(ranges.c_range[0], ranges.c_range[1], grid_num)
        hext_collect = np.linspace(ranges.hext_range[0], ranges.hext_range[1], grid_num)

        H, C, He = np.meshgrid(hint_collect, c_collect, hext_collect, indexing="ij")
        grid = np.column_stack((H.ravel(), C.ravel(), He.ravel())).tolist()

        spec_tensor = torch.tensor(
            grid, device=reward_args.device, dtype=reward_args.dtype
        )
        all_reward: List[torch.Tensor] = []
        batch_size = min(2048, spec_tensor.shape[0])

        num_truncation = 1
        for batch in range(0, spec_tensor.shape[0], batch_size):
            Rf, _ = Minimal_model.base_reward_c_e_i(
                spec_tensor[batch : batch + batch_size], args=reward_args
            )
            normalization_factor = min(num_truncation, reward_args.n_states_rew)
            batch_reward_tensor = (Rf / normalization_factor).unsqueeze(1)
            all_reward.append(batch_reward_tensor)

        reward_tensor = torch.cat(all_reward, dim=0)
        spec_reward = torch.cat([spec_tensor, reward_tensor], dim=1)
        collect_spec = spec_reward.detach().cpu().numpy().tolist()

        cols = [f"h_int_{i}" for i in range(num_truncation)] + ["c", "h_ext", "reward"]
        df_spec = pd.DataFrame(collect_spec, columns=cols)

        df_idx = pd.DataFrame(
            0, index=range(len(df_spec)), columns=["p", "q", "r", "s"]
        )
        return pd.concat([df_idx, df_spec], axis=1)

    # ------------------------------------------------------------------ #
    # Full minimal-model enumeration in a region                        #
    # ------------------------------------------------------------------ #

    def num_of_full_minimal_model(
        self,
        ranges: Optional[SpectralRanges_Args] = None,
        num_internal: int = 1,
        num_truncation: Optional[int] = None,
        p_min: int = 2,
        p_max: int = 20,
        reward_args: Optional[RewardArgs] = None,
        deviation: Optional[Dict[str, float]] = None,
        unitary_only: bool = False,
    ) -> Union[pd.DataFrame, str]:
        """
        Enumerate minimal models within the given ranges and (optionally)
        evaluate the reward.

        Parameters
        ----------
        ranges :
            Spectral ranges in (h_int, c, h_ext).  If None, uses the
            range passed at construction.
        num_internal :
            Required number of internal primaries appearing in the
            fusion (excluding the identity).
        num_truncation :
            How many internal weights to explicitly keep as h_int_0,
            ..., h_int_{num_truncation-1}.  Defaults to
            ``num_internal``.
        p_min, p_max :
            Range of (p, q) integers to scan.
        reward_args :
            If not None, evaluate the LSQ reward for each spectrum and
            append it as a column.
        deviation :
            Small shifts to apply to (h_int, c, h_ext) to move away from
            exact minimal-model values.
        unitary_only :
            If True, restrict to the unitary series q = p-1.

        Returns
        -------
        df :
            DataFrame with columns::

                p, q, r, s, h_int_0, ..., h_int_{num_truncation-1}, c, h_ext, reward

            If no spectra lie in the requested region, returns the
            string "No spectrum in your given region.".
        """
        ranges = ranges or self.ranges
        collect_spec: List[List[float]] = []
        minimal_model_idx: List[Tuple[int, int, int, int]] = []

        if num_truncation is None:
            num_truncation = num_internal

        if deviation is None:
            deviation = {"hint": 0.0, "c": 1e-5, "hext": 0.0}

        # Candidate (p, q) pairs.
        pq_pairs = [
            (p, q)
            for p in range(p_min, p_max)
            for q in range(p_min, p)
            if (
                math.gcd(p, q) == 1  # coprime
                and (not unitary_only or q == p - 1)
                and (
                    ranges.c_range[0]
                    <= Minimal_model.calc_central(p, q)
                    <= ranges.c_range[1]
                )
            )
        ]

        for p, q in pq_pairs:
            # All (r, s) in the Kac table.
            r_vals = np.arange(1, q, 1)
            s_vals = np.arange(1, p, 1)
            rr, ss = np.meshgrid(r_vals, s_vals, indexing="ij")

            # Remove Kac duplicates.
            mask = (rr < (q - rr)) | ((rr == (q - rr)) & (ss <= (p - ss)))
            rr, ss = rr[mask], ss[mask]

            # Filter by external h range.
            h_ext = Minimal_model.calc_h(rr, ss, p, q)
            mask_hext = (h_ext >= ranges.hext_range[0]) & (
                h_ext <= ranges.hext_range[1]
            )
            rr, ss, h_ext = rr[mask_hext], ss[mask_hext], h_ext[mask_hext]
            if rr.size == 0:
                continue

            # Fusion-rule filter and internal h range.
            h_int, pqrs_pair = Minimal_model.fusion_rule(
                rr, ss, p, q, num_internal=num_internal
            )
            if h_int.size == 0:
                continue
            mask_hint = (h_int[:, 0] >= ranges.hint_range[0]) & (
                h_int[:, 0] <= ranges.hint_range[1]
            )
            h_int, pqrs_pair = h_int[mask_hint], pqrs_pair[mask_hint]
            if h_int.size == 0:
                continue

            h_ext = Minimal_model.calc_h(pqrs_pair[:, 0], pqrs_pair[:, 1], p, q)

            # Store the valid minimal models.
            c_val = float(Minimal_model.calc_central(p, q) + deviation["c"])
            block = np.hstack(
                [
                    h_int[:, :num_truncation] + deviation["hint"],
                    c_val * np.ones((h_int.shape[0], 1)),
                    h_ext[:, np.newaxis] + deviation["hext"],
                ]
            ).tolist()
            collect_spec.extend(block)

            idx_block = [(p, q, int(r_), int(s_)) for r_, s_ in pqrs_pair]
            minimal_model_idx.extend(idx_block)

        if len(collect_spec) == 0:
            return "No spectrum in your given region."

        # Optional reward evaluation
        if reward_args is not None:
            spec_tensor = torch.tensor(
                collect_spec, device=reward_args.device, dtype=reward_args.dtype
            )
            all_reward: List[torch.Tensor] = []
            batch_size = min(2048, spec_tensor.shape[0])

            for batch in range(0, spec_tensor.shape[0], batch_size):
                Rf, _ = Minimal_model.base_reward_c_e_i(
                    spec_tensor[batch : batch + batch_size], args=reward_args
                )
                normalization_factor = min(num_truncation, reward_args.n_states_rew)
                batch_reward_tensor = (Rf / normalization_factor).unsqueeze(1)
                all_reward.append(batch_reward_tensor)

            reward_tensor = torch.cat(all_reward, dim=0)
            spec_reward = torch.cat([spec_tensor, reward_tensor], dim=1)
            collect_spec = spec_reward.detach().cpu().numpy().tolist()
        else:
            # If we don't compute the reward, append None.
            collect_spec = [spec + [None] for spec in collect_spec]

        cols = [f"h_int_{i}" for i in range(num_truncation)] + ["c", "h_ext", "reward"]
        df_spec = pd.DataFrame(collect_spec, columns=cols)
        df_idx = pd.DataFrame(minimal_model_idx, columns=["p", "q", "r", "s"])

        return pd.concat([df_idx, df_spec], axis=1)

    # ------------------------------------------------------------------ #
    # Convenience wrappers for multi-internal scans                      #
    # ------------------------------------------------------------------ #

    def get_non_zero_int_idx(
        self,
        max_internals: int,
        min_internals: int = 1,
        ranges: Optional[SpectralRanges_Args] = None,
        p_min: int = 2,
        p_max: int = 20,
        deviation: Optional[Dict[str, float]] = None,
        unitary_only: bool = False,
    ) -> List[int]:
        """
        Return all internal multiplicities ``i`` in
        ``[min_internals, max_internals)`` for which there exists at
        least one minimal model in the requested region.
        """
        nonzero_idx = [
            i
            for i in range(min_internals, max_internals)
            if not isinstance(
                self.num_of_full_minimal_model(
                    ranges,
                    num_internal=i,
                    p_min=p_min,
                    p_max=p_max,
                    reward_args=None,
                    deviation=deviation,
                    unitary_only=unitary_only,
                ),
                str,
            )
        ]
        return nonzero_idx

    def get_multi_processes(
        self,
        non_zero_idx: List[int],
        ranges: Optional[SpectralRanges_Args] = None,
        num_truncation: Optional[int] = 1,
        p_min: int = 2,
        p_max: int = 20,
        reward_args: Optional[RewardArgs] = None,
        deviation: Optional[Dict[str, float]] = None,
        unitary_only: bool = False,
    ) -> List[Dict[str, pd.DataFrame]]:
        """
        For each value of ``num_internal`` in ``non_zero_idx``, build a
        DataFrame of minimal models truncated to ``num_truncation``
        internal weights.

        Returns a list of dictionaries with keys "data" and "label".
        """
        df_list: List[pd.DataFrame] = []

        non_zero_idx = [idx for idx in non_zero_idx if idx >= (num_truncation or 1)]

        for idx in non_zero_idx:
            df = self.num_of_full_minimal_model(
                ranges,
                num_internal=idx,
                num_truncation=num_truncation,
                p_min=p_min,
                p_max=p_max,
                deviation=deviation,
                reward_args=reward_args,
                unitary_only=unitary_only,
            )
            df_list.append(df)

        data_dict = [
            {
                "data": df_list[data_idx],
                "label": f"({num_truncation}/{non_zero_idx[data_idx]}) state Data",
            }
            for data_idx in range(len(non_zero_idx))
        ]
        return data_dict

    # ------------------------------------------------------------------ #
    # DataFrame utilities                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def merge_df_by_label(
        df_list: List[Dict[str, pd.DataFrame]],
    ) -> List[Dict[str, pd.DataFrame]]:
        """
        Merge multiple labelled DataFrames and then de-duplicate rows
        with the same (label, p, q, r, s).  The result is split back
        into a list of ``{"label": str, "data": DataFrame}`` entries.
        """
        merged = pd.concat(
            [item["data"].assign(label=item["label"]) for item in df_list],
            ignore_index=True,
            sort=False,
        )

        needed = {"label", "p", "q", "r", "s"}
        missing = needed - set(merged.columns)
        if missing:
            raise ValueError(f"Missing required columns in merged DataFrame: {missing}")

        dedup = merged.drop_duplicates(
            subset=["label", "p", "q", "r", "s"], keep="first", ignore_index=True
        )

        out: List[Dict[str, pd.DataFrame]] = []
        for label, g in dedup.groupby("label", sort=False):
            out.append(
                {"label": label, "data": g.drop(columns="label").reset_index(drop=True)}
            )
        return out

    @staticmethod
    def filter_by_range(
        df_list: Union[Dict[str, pd.DataFrame], List[Dict[str, pd.DataFrame]]],
        hint_range: Optional[Tuple[float, float]] = None,
        c_range: Optional[Tuple[float, float]] = None,
        hext_range: Optional[Tuple[float, float]] = None,
    ) -> Union[Dict[str, pd.DataFrame], List[Dict[str, pd.DataFrame]]]:
        """
        Filter one or more labelled DataFrames in place by ranges on
        h_ext, c and h_int_0.  The structure of the input (dict vs
        list of dicts) is preserved.
        """

        def filtering(df: pd.DataFrame) -> pd.DataFrame:
            cond = pd.Series(True, index=df.index)

            if hext_range is not None:
                cond &= (df["h_ext"] >= hext_range[0]) & (df["h_ext"] <= hext_range[1])
            if c_range is not None:
                cond &= (df["c"] >= c_range[0]) & (df["c"] <= c_range[1])
            if hint_range is not None:
                cond &= (df["h_int_0"] >= hint_range[0]) & (
                    df["h_int_0"] <= hint_range[1]
                )

            return df[cond]

        new_df_list = copy.deepcopy(df_list)
        if isinstance(df_list, list):
            for df_idx in range(len(df_list)):
                new_df_list[df_idx]["data"] = filtering(df_list[df_idx]["data"])
            return new_df_list
        else:
            new_df_list["data"] = filtering(df_list["data"])
            return new_df_list


# ============================================================================
# Data processing helpers
# ============================================================================


def filter_data_by_rew(
    df: pd.DataFrame, min_val: float = 0.0, max_val: Optional[float] = None
) -> pd.DataFrame:
    """
    Filter rows in a DataFrame by reward, keeping only

    * ``reward >= min_val`` when ``max_val`` is None; or
    * ``min_val <= reward <= max_val`` otherwise.
    """
    if max_val is None:
        return df[df["reward"] >= min_val]
    else:
        return df[(df["reward"] >= min_val) & (df["reward"] <= max_val)]


# ============================================================================
# Plotting
# ============================================================================


@dataclass
class PlotArgs:
    """
    Plot appearance knobs.

    alpha :
        Global transparency for scatter plots.
    sizes :
        Marker sizes per dataset when compare=True.
    marker_size :
        Default marker size when ``compare=False``.
    """

    alpha: float = 0.7
    sizes: Optional[List[float]] = None
    marker_size: int = 20


class Plotting:
    """
    Collection of plotting helpers for spectral data.

    All methods expect a ``data_dicts`` argument with entries of the
    form::

        {"data": DataFrame, "label": "legend label", "Marker": "o" (optional)}

    where each DataFrame has columns

        h_int_0, h_int_1, ..., c, h_ext, reward
    """

    # ------------------------------------------------------------------ #
    # 3D plot in (h_int_0, c, h_ext) space                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_3d_spectra(
        data_dicts: List[Dict[str, pd.DataFrame]],
        plot_args: PlotArgs,
        compare: bool = False,
        use_colorbar: bool = True,
        custom_colorbar: Optional[Tuple[float, float]] = None,
        reward_filter: Optional[float] = None,
        title_name: str = "3D Spectrum Plot",
    ) -> None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")

        cmap = plt.cm.viridis
        sc = None

        # Shared colour scale if required.
        if use_colorbar:
            all_rewards = np.concatenate(
                [d["data"]["reward"].dropna().to_numpy() for d in data_dicts]
            )
            vmin, vmax = np.min(all_rewards), np.max(all_rewards)
            if vmin < 0:
                vmin = 0

        if custom_colorbar is not None:
            vmin, vmax = custom_colorbar
            if vmax <= vmin:
                raise ValueError("vmax should be greater than vmin")

        # Marker sizes
        if not compare:
            sizes = [plot_args.marker_size] * len(data_dicts)
        else:
            sizes = (
                plot_args.sizes
                if plot_args.sizes is not None
                else np.linspace(100, 10, len(data_dicts))
            )

        for d, s in zip(data_dicts, sizes):
            df = (
                d["data"]
                if reward_filter is None
                else filter_data_by_rew(d["data"], min_val=reward_filter)
            )
            hint = df["h_int_0"].to_numpy()
            c_target = df["c"].to_numpy()
            hext = df["h_ext"].to_numpy()
            reward = df["reward"].to_numpy()

            marker = d.get("Marker", "o")

            if use_colorbar:
                sc = ax.scatter(
                    hint,
                    c_target,
                    hext,
                    c=reward,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    alpha=plot_args.alpha,
                    s=s,
                    marker=marker,
                    label=d["label"],
                )
            else:
                ax.scatter(
                    hint,
                    c_target,
                    hext,
                    alpha=plot_args.alpha,
                    s=s,
                    marker=marker,
                    label=d["label"],
                )

        ax.set_xlabel(r"$h_{\mathrm{int}}$")
        ax.set_ylabel(r"$c$")
        ax.set_zlabel(r"$h_{\mathrm{ext}}$")
        ax.set_title(title_name)
        ax.legend()

        if use_colorbar and sc is not None:
            cbar = fig.colorbar(sc, ax=ax, pad=0.1, shrink=0.6)
            cbar.set_label("Reward")

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------ #
    # 2D projections                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_results(
        data_dicts: List[Dict[str, pd.DataFrame]],
        plot_args: PlotArgs,
        compare: bool = False,
        use_colorbar: bool = True,
        reward_filter: Optional[float] = None,
    ) -> None:
        """
        Plot three 2D projections of the spectral data:

            (h_int_0, c), (h_int_0, h_ext), (c, h_ext)

        Each dataset in ``data_dicts`` becomes a layer in the three
        subplots.
        """

        def scatter(
            ax,
            x,
            y,
            label,
            s,
            marker,
            reward=None,
        ):
            if use_colorbar:
                return ax.scatter(
                    x,
                    y,
                    c=reward,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    label=label,
                    alpha=plot_args.alpha,
                    s=s,
                    marker=marker,
                )
            else:
                return ax.scatter(
                    x, y, label=label, alpha=plot_args.alpha, s=s, marker=marker
                )

        fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        cmap = plt.cm.viridis
        sc = None

        # Shared colour scale
        if use_colorbar:
            all_rewards = np.concatenate(
                [d["data"]["reward"].dropna().to_numpy() for d in data_dicts]
            )
            vmin, vmax = np.min(all_rewards), np.max(all_rewards)
            if vmin < 0 and vmax >= 0:
                vmin = 0

        if not compare:
            sizes = [plot_args.marker_size] * len(data_dicts)
        else:
            sizes = (
                plot_args.sizes
                if plot_args.sizes is not None
                else np.linspace(100, 10, len(data_dicts))
            )

        for d, s in zip(data_dicts, sizes):
            df = (
                d["data"]
                if reward_filter is None
                else filter_data_by_rew(d["data"], min_val=reward_filter)
            )
            hint = df["h_int_0"].to_numpy()
            c_target = df["c"].to_numpy()
            hext = df["h_ext"].to_numpy()
            reward = df["reward"].to_numpy()
            marker = d.get("Marker", "o")

            sc = scatter(
                axes[0],
                hint,
                c_target,
                label=d["label"],
                reward=reward,
                s=s,
                marker=marker,
            )
            scatter(
                axes[1],
                hint,
                hext,
                label=d["label"],
                reward=reward,
                s=s,
                marker=marker,
            )
            scatter(
                axes[2],
                c_target,
                hext,
                label=d["label"],
                reward=reward,
                s=s,
                marker=marker,
            )

        axes[0].set_xlabel("h internal")
        axes[0].set_ylabel("Central Charge")
        axes[0].set_title("c vs h_int")
        axes[0].legend()

        axes[1].set_xlabel("h internal")
        axes[1].set_ylabel("h external")
        axes[1].set_title("h_ext vs h_int")

        axes[2].set_xlabel("Central Charge")
        axes[2].set_ylabel("h external")
        axes[2].set_title("h_ext vs c")

        if use_colorbar and sc is not None:
            cbar = fig.colorbar(
                sc, ax=axes, orientation="vertical", fraction=0.02, pad=0.02
            )
            cbar.set_label("Reward")

        plt.show()

    # ------------------------------------------------------------------ #
    # Extended plotting with higher h_int_i                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def plot_results_w_hints(
        data_dicts: List[Dict[str, pd.DataFrame]],
        plot_args: PlotArgs,
        compare: bool = False,
        use_colorbar: bool = True,
        reward_filter: Optional[float] = None,
        title: Optional[str] = None,
    ) -> None:
        """
        As :meth:`plot_results`, but also includes extra panels
        correlating h_int_0 with higher truncation levels h_int_1,
        h_int_2, ... when present in the DataFrames.
        """

        def scatter(
            ax,
            x,
            y,
            label,
            s,
            marker,
            reward=None,
            color=None,
        ):
            if use_colorbar:
                return ax.scatter(
                    x,
                    y,
                    c=reward,
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    label=label,
                    alpha=plot_args.alpha,
                    s=s,
                    marker=marker,
                )
            else:
                return ax.scatter(
                    x,
                    y,
                    color=color,
                    label=label,
                    alpha=plot_args.alpha,
                    s=s,
                    marker=marker,
                )

        # Determine how many h_int_i columns we have.
        sample_df = data_dicts[-1]["data"]
        hint_cols = [col for col in sample_df.columns if col.startswith("h_int_")]
        n_hint = len(hint_cols)

        n_main = 3
        n_extra = n_hint - 1
        n_total = n_main + max(n_extra, 0)

        ncols = max(n_main, max(n_extra, 0))
        nrows = 2 if n_extra > 0 else 1

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(6 * ncols, 5 * nrows), constrained_layout=True
        )
        axes = np.array(axes).reshape(nrows, ncols)
        cmap = plt.cm.viridis
        sc = None

        # Colourbar normalisation
        if use_colorbar:
            all_rewards = np.concatenate(
                [d["data"]["reward"].dropna().to_numpy() for d in data_dicts]
            )
            vmin, vmax = np.min(all_rewards), np.max(all_rewards)
            if vmin < 0 and vmax >= 0:
                vmin = 0

        if not compare:
            sizes = [plot_args.marker_size] * len(data_dicts)
        else:
            sizes = (
                plot_args.sizes
                if plot_args.sizes is not None
                else np.linspace(100, 10, len(data_dicts))
            )

        # Colour cycles: one set for "minimal model" curves, one for scatter.
        plot_colors = plt.cm.tab10.colors[:5]
        scatter_colors = plt.cm.tab10.colors[5:]
        plot_color_cycle = itertools.cycle(plot_colors)
        scatter_color_cycle = itertools.cycle(scatter_colors)

        for d, s in zip(data_dicts, sizes):
            df = (
                d["data"]
                if reward_filter is None
                else filter_data_by_rew(d["data"], min_val=reward_filter)
            )

            reward = df["reward"].to_numpy()
            hint0 = df["h_int_0"].to_numpy()
            c_target = df["c"].to_numpy()
            hext = df["h_ext"].to_numpy()
            marker = d.get("Marker", "o")
            label = d["label"]

            # Minimal-model data: draw smooth-ish lines in h_int_0.
            if "minimal model" in label:
                sort_idx = np.argsort(hint0)
                hint0, c_target, hext = (
                    hint0[sort_idx],
                    c_target[sort_idx],
                    hext[sort_idx],
                )

                color = next(plot_color_cycle)
                if len(hint0) > 1:
                    axes[0, 0].plot(hint0, c_target, label=label, lw=2.0, color=color)
                    axes[0, 1].plot(hint0, hext, label=label, lw=2.0, color=color)
                    axes[0, 2].plot(c_target, hext, label=label, lw=2.0, color=color)
                    for i, col in enumerate(hint_cols[1:]):
                        if i >= ncols:
                            break
                        hint_i = df[col].to_numpy()[sort_idx]
                        axes[1, i].plot(hint0, hint_i, label=label, lw=2.0, color=color)
                else:
                    # Fallback to a single marker.
                    axes[0, 0].scatter(
                        hint0,
                        c_target,
                        color=color,
                        label=label,
                        s=80,
                        marker="x",
                        zorder=5,
                    )
                    axes[0, 1].scatter(
                        hint0,
                        hext,
                        color=color,
                        label=label,
                        s=80,
                        marker="x",
                        zorder=5,
                    )
                    axes[0, 2].scatter(
                        c_target,
                        hext,
                        color=color,
                        label=label,
                        s=80,
                        marker="x",
                        zorder=5,
                    )
                    for i, col in enumerate(hint_cols[1:]):
                        if i >= ncols:
                            break
                        hint_i = df[col].to_numpy()[sort_idx]
                        axes[1, i].scatter(
                            hint0,
                            hint_i,
                            color=color,
                            label=label,
                            s=80,
                            marker="x",
                            zorder=5,
                        )
            else:
                # Other data sets: scatter points, possibly colour-coded by reward.
                color = next(scatter_color_cycle)
                sc = scatter(
                    axes[0, 0],
                    hint0,
                    c_target,
                    label=label,
                    reward=reward,
                    s=s,
                    marker=marker,
                    color=color,
                )
                scatter(
                    axes[0, 1],
                    hint0,
                    hext,
                    label=label,
                    reward=reward,
                    s=s,
                    marker=marker,
                    color=color,
                )
                scatter(
                    axes[0, 2],
                    c_target,
                    hext,
                    label=label,
                    reward=reward,
                    s=s,
                    marker=marker,
                    color=color,
                )

                for i, col in enumerate(hint_cols[1:]):
                    if i >= ncols:
                        break
                    hint_i = df[col].to_numpy()
                    scatter(
                        axes[1, i],
                        hint0,
                        hint_i,
                        label=label,
                        reward=reward,
                        s=s,
                        marker=marker,
                        color=color,
                    )

        # Labels and titles
        axes[0, 0].set_xlabel("h_int_0")
        axes[0, 0].set_ylabel("Central Charge (c)")
        axes[0, 0].set_title("c vs h_int_0")

        axes[0, 1].set_xlabel("h_int_0")
        axes[0, 1].set_ylabel("h_ext")
        axes[0, 1].set_title("h_ext vs h_int_0")

        axes[0, 2].set_xlabel("c")
        axes[0, 2].set_ylabel("h_ext")
        axes[0, 2].set_title("h_ext vs c")

        for j, col in enumerate(hint_cols[1:]):
            if j < ncols:
                axes[1, j].set_xlabel("h_int_0")
                axes[1, j].set_ylabel(col)
                axes[1, j].set_title(f"{col} vs h_int_0")

        # Turn off empty subplots.
        for i in range(nrows):
            for j in range(ncols):
                if (i == 1 and j >= n_extra) or (i == 0 and j >= n_main):
                    axes[i, j].axis("off")

        # Colourbar
        if use_colorbar and sc is not None:
            cbar = fig.colorbar(
                sc, ax=axes, orientation="vertical", fraction=0.02, pad=0.02
            )
            cbar.set_label("Reward")

        # Global legend (collect unique labels from all axes).
        handles, labels = [], []
        for ax in axes.flatten():
            hlist, llist = ax.get_legend_handles_labels()
            for h, l in zip(hlist, llist):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)

        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.15),
            frameon=False,
            ncol=1,
            fontsize=12,
            handlelength=2.5,
            handletextpad=0.6,
        )

        fig.suptitle(title or "", fontsize=18, y=1.02)
        plt.subplots_adjust(bottom=0.25)
        plt.show()
