"""Antoni (2007) 1/3-Binary Fast Kurtogram and full-rate complex bandpass extraction."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve, hilbert, lfilter

from rotordsp._backend import Backend, get_rust_module, resolve_backend
from rotordsp.types import KurtogramResult

__all__ = ["extract_kurtogram_band", "fast_kurtogram"]


def _lowpass_fir(numtaps: int, fc_norm: float, *, window: str = "hamming") -> NDArray[np.float64]:
    """Closed-form linear-phase windowed-sinc lowpass prototype (normalized frequency in (0, 0.5)).

    Uses an explicit analytical formula so Python (Tier 1) and Rust (Tier 2) produce
    identical filter coefficients to machine precision.
    """
    idx = np.arange(numtaps, dtype=np.float64)
    center = 0.5 * float(numtaps - 1)
    m = idx - center
    # numpy.sinc(x) = sin(pi * x) / (pi * x)
    h = 2.0 * fc_norm * np.sinc(2.0 * fc_norm * m)
    if numtaps > 1:
        phase = 2.0 * math.pi * idx / float(numtaps - 1)
        if window == "hamming":
            w = 0.54 - 0.46 * np.cos(phase)
        elif window == "hann":
            w = 0.5 - 0.5 * np.cos(phase)
        else:
            raise ValueError(f"Unsupported window {window!r}.")
        h = h * w
    h_sum = float(np.sum(h))
    if abs(h_sum) > 1e-30:
        h = h / h_sum
    return np.ascontiguousarray(h, dtype=np.float64)


def _build_prototypes(
    filter_length: int,
) -> tuple[
    NDArray[np.complex128],
    NDArray[np.complex128],
    tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]],
]:
    """Build quasi-analytic dyadic (1/2) and ternary (1/3) complex FIR filterbanks."""
    n = np.arange(filter_length, dtype=np.float64)

    # Dyadic prototype: bw = 0.25 (fc = 0.125), modulated to [0, 0.25] and [0.25, 0.5]
    h_proto = _lowpass_fir(filter_length, 0.125, window="hamming")
    h_low = h_proto * np.exp(1j * 2.0 * math.pi * 0.125 * n)
    h_high = h_proto * np.exp(1j * 2.0 * math.pi * 0.375 * n)

    # Ternary prototype: passband width 1/6 (half-width fc = 1/12), modulated to 1/12, 3/12, 5/12
    g_proto = _lowpass_fir(filter_length, 1.0 / 12.0, window="hamming")
    g_0 = g_proto * np.exp(1j * 2.0 * math.pi * (1.0 / 12.0) * n)
    g_1 = g_proto * np.exp(1j * 2.0 * math.pi * (3.0 / 12.0) * n)
    g_2 = g_proto * np.exp(1j * 2.0 * math.pi * (5.0 / 12.0) * n)

    return (
        np.ascontiguousarray(h_low, dtype=np.complex128),
        np.ascontiguousarray(h_high, dtype=np.complex128),
        (
            np.ascontiguousarray(g_0, dtype=np.complex128),
            np.ascontiguousarray(g_1, dtype=np.complex128),
            np.ascontiguousarray(g_2, dtype=np.complex128),
        ),
    )


def _filter_decimate_trim(
    c: NDArray[np.complex128],
    b: NDArray[np.complex128],
    decim: int,
    trim: int,
    *,
    alt_sign: bool = False,
) -> NDArray[np.complex128]:
    """Filter complex signal ``c`` with FIR ``b``, decimate, optionally shift by 0.5, and trim."""
    filtered = np.asarray(lfilter(b, [1.0], c), dtype=np.complex128)
    decimated = filtered[::decim]
    if alt_sign:
        # Multiply sample m by (-1)^m to shift [-0.5, 0] -> [0, +0.5] without reversal
        signs = np.where((np.arange(decimated.size) & 1) == 0, 1.0, -1.0)
        decimated = decimated * signs
    if decimated.size <= trim:
        return np.empty(0, dtype=np.complex128)
    return np.ascontiguousarray(decimated[trim:], dtype=np.complex128)


def _complex_spectral_kurtosis(c: NDArray[np.complex128], *, remove_mean: bool = False) -> float:
    """Compute circular complex spectral kurtosis ``E[|c|^4] / E[|c|^2]^2 - 2``."""
    if c.size < 4:
        return float("nan")
    work = c - np.mean(c) if remove_mean else c
    p = work.real * work.real + work.imag * work.imag
    mean_p = float(np.mean(p))
    if mean_p <= 1e-30:
        return 0.0
    mean_p2 = float(np.mean(p * p))
    return float(mean_p2 / (mean_p * mean_p + 1e-30) - 2.0)


def extract_kurtogram_band(
    samples: NDArray[np.float64],
    fs: float,
    center_freq: float,
    bandwidth: float,
    filter_order: int = 128,
    backend: Backend = "auto",
) -> NDArray[np.complex128]:
    """Extract the full-rate zero-phase complex bandpass analytic signal for a Kurtogram band.

    Produces a length-``N`` complex analytic envelope at the original sampling
    rate ``fs``, 1-to-1 sample-aligned with ``samples`` for downstream
    Envelope-Then-COT processing.

    Parameters
    ----------
    samples:
        1D finite real input signal (length ``N >= 4``).
    fs:
        Sampling frequency in Hz (or ``1.0`` for normalized frequency).
    center_freq:
        Target band center frequency in the same units as ``fs``, in ``[0, fs/2]``.
    bandwidth:
        Target band width in the same units as ``fs`` (> 0).
    filter_order:
        FIR filter order (even integer >= 4; default ``128`` -> 129 symmetric taps).
    """
    arr = np.ascontiguousarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 4:
        raise ValueError(f"samples must be a 1D array with at least 4 points, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples must contain only finite values.")
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs!r}.")
    if not math.isfinite(center_freq) or not (0.0 <= center_freq <= 0.5 * fs):
        raise ValueError(f"center_freq must be in [0, fs/2], got {center_freq!r} for fs={fs}.")
    if not math.isfinite(bandwidth) or bandwidth <= 0.0:
        raise ValueError(f"bandwidth must be finite and > 0, got {bandwidth!r}.")
    if isinstance(filter_order, bool) or not isinstance(filter_order, int) or filter_order < 4:
        raise ValueError(f"filter_order must be an integer >= 4, got {filter_order!r}.")

    resolved = resolve_backend(backend, function_name="extract_kurtogram_band")
    if resolved == "rust":
        rs_mod = get_rust_module()
        assert rs_mod is not None
        return np.ascontiguousarray(
            rs_mod.extract_kurtogram_band(
                arr, float(fs), float(center_freq), float(bandwidth), int(filter_order)
            ),
            dtype=np.complex128,
        )

    n = arr.size
    x = arr - float(np.mean(arr))

    # Full-band (Level 0) shortcut: exact Hilbert analytic signal
    if bandwidth >= 0.499 * fs:
        return np.ascontiguousarray(hilbert(x), dtype=np.complex128)

    # Clamp [f_lo, f_hi] strictly inside [0, 0.5 * fs]
    f_lo = max(0.0, center_freq - 0.5 * bandwidth)
    f_hi = min(0.5 * fs, center_freq + 0.5 * bandwidth)
    if f_hi <= f_lo:
        return np.zeros(n, dtype=np.complex128)

    fc = 0.5 * (f_lo + f_hi)
    half_bw_norm = min(max(0.5 * (f_hi - f_lo) / fs, 1e-6), 0.49)

    # Odd symmetric FIR length so group delay is an exact integer (zero-phase)
    eff_order = min(filter_order, max(4, (n - 2) // 2))
    if eff_order % 2 == 1:
        eff_order += 1
    numtaps = eff_order + 1
    half = eff_order // 2

    h = _lowpass_fir(numtaps, half_bw_norm, window="hann")

    # Demodulate to baseband -> reflect-padded symmetric FIR lowpass -> remodulate x2
    t_idx = np.arange(n, dtype=np.float64)
    carrier = np.exp(-1j * 2.0 * math.pi * (fc / fs) * t_idx)
    x_bb = x * carrier
    padded = np.pad(x_bb, (half, half), mode="reflect")
    filtered_bb = np.asarray(fftconvolve(padded, h, mode="valid"), dtype=np.complex128)
    # Restore analytic signal carrier and factor of 2 for positive-frequency energy
    analytic = 2.0 * filtered_bb * np.conj(carrier)
    return np.ascontiguousarray(analytic[:n], dtype=np.complex128)


def fast_kurtogram(
    samples: NDArray[np.float64],
    fs: float = 1.0,
    max_level: int = 6,
    filter_length: int = 16,
    backend: Backend = "auto",
) -> KurtogramResult:
    """Compute the Antoni (2007) 1/3-Binary Fast Kurtogram.

    Evaluates circular complex spectral kurtosis across the 1/3-binary tree
    levels ``[0.0, 1.0, 1.6, 2.0, 2.6, ..., max_level]``, trims FIR startup
    transients before kurtosis estimation, and extracts both the winning raw
    decimated tree-node signal (``node_analytic``) and the full-rate zero-phase
    complex analytic envelope (``filtered_analytic``).

    Parameters
    ----------
    samples:
        1D real finite vibration signal (length >= 64).
    fs:
        Sampling frequency in Hz (default ``1.0`` for normalized frequency).
    max_level:
        Maximum dyadic tree depth (>= 0; default ``6``).
    filter_length:
        Number of FIR taps in the dyadic/ternary filterbank prototypes (>= 4).
    backend:
        Execution backend (``"auto"``, ``"rust"``, or ``"python"``).
    """
    arr = np.ascontiguousarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 64:
        raise ValueError(f"samples must be a 1D array with at least 64 points, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples must contain only finite values.")
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs!r}.")
    if isinstance(max_level, bool) or not isinstance(max_level, int) or max_level < 0:
        raise ValueError(f"max_level must be an integer >= 0, got {max_level!r}.")
    if isinstance(filter_length, bool) or not isinstance(filter_length, int) or filter_length < 4:
        raise ValueError(f"filter_length must be an integer >= 4, got {filter_length!r}.")

    resolved = resolve_backend(backend, function_name="fast_kurtogram")
    if resolved == "rust":
        rs_mod = get_rust_module()
        assert rs_mod is not None
        (
            kmap_rs,
            levels_rs,
            best_level_rs,
            best_cf_rs,
            best_bw_rs,
            max_kurt_rs,
            node_analytic_rs,
        ) = rs_mod.fast_kurtogram(arr, float(fs), int(max_level), int(filter_length))
        filtered_full = extract_kurtogram_band(
            arr,
            fs=float(fs),
            center_freq=float(best_cf_rs),
            bandwidth=float(best_bw_rs),
            backend="rust",
        )
        return KurtogramResult(
            kurtosis_map=np.ascontiguousarray(kmap_rs, dtype=np.float64),
            levels=np.ascontiguousarray(levels_rs, dtype=np.float64),
            best_level=float(best_level_rs),
            best_center_freq=float(best_cf_rs),
            best_bandwidth=float(best_bw_rs),
            max_kurtosis=float(max_kurt_rs),
            filtered_analytic=filtered_full,
            node_analytic=np.ascontiguousarray(node_analytic_rs, dtype=np.complex128),
        )

    x = arr - float(np.mean(arr))
    z0 = np.ascontiguousarray(hilbert(x), dtype=np.complex128)
    h_low, h_high, (g_0, g_1, g_2) = _build_prototypes(filter_length)

    min_branch_len = 4 * filter_length

    # Collect (level_value, list_of_kurtoses, list_of_node_arrays)
    level_entries: list[tuple[float, list[float], list[NDArray[np.complex128]]]] = []

    k0 = _complex_spectral_kurtosis(z0, remove_mean=True)
    level_entries.append((0.0, [k0], [z0]))

    current_nodes: list[NDArray[np.complex128]] = [z0]

    for k in range(max_level):
        # Dyadic split: level k -> level k + 1 (2^(k+1) bands)
        next_dyadic_nodes: list[NDArray[np.complex128]] = []
        dyadic_kurts: list[float] = []
        any_dyadic_valid = False

        for idx_parent, node in enumerate(current_nodes):
            if node.size < min_branch_len:
                empty = np.empty(0, dtype=np.complex128)
                next_dyadic_nodes.extend([empty, empty])
                dyadic_kurts.extend([float("nan"), float("nan")])
                continue

            c_low = _filter_decimate_trim(node, h_low, 2, filter_length, alt_sign=False)
            c_high = _filter_decimate_trim(node, h_high, 2, filter_length, alt_sign=True)
            next_dyadic_nodes.append(c_low)
            next_dyadic_nodes.append(c_high)

            k_lo = _complex_spectral_kurtosis(c_low, remove_mean=(idx_parent == 0))
            k_hi = _complex_spectral_kurtosis(c_high, remove_mean=False)
            dyadic_kurts.append(k_lo)
            dyadic_kurts.append(k_hi)
            if not math.isnan(k_lo) or not math.isnan(k_hi):
                any_dyadic_valid = True

        if not any_dyadic_valid:
            break

        level_entries.append((float(k + 1), dyadic_kurts, next_dyadic_nodes))

        # Ternary 1/3-split of integer level k -> level round(k + log2(3), 1) = k + 1.6
        # Only emitted when k <= max_level - 2 (so k + 1.6 < max_level)
        if k <= max_level - 2:
            ternary_nodes: list[NDArray[np.complex128]] = []
            ternary_kurts: list[float] = []
            any_ternary_valid = False

            for idx_parent, node in enumerate(current_nodes):
                if node.size < min_branch_len:
                    empty = np.empty(0, dtype=np.complex128)
                    ternary_nodes.extend([empty, empty, empty])
                    ternary_kurts.extend([float("nan"), float("nan"), float("nan")])
                    continue

                c0 = _filter_decimate_trim(node, g_0, 3, filter_length, alt_sign=False)
                c1 = _filter_decimate_trim(node, g_1, 3, filter_length, alt_sign=True)
                c2 = _filter_decimate_trim(node, g_2, 3, filter_length, alt_sign=False)
                ternary_nodes.extend([c0, c1, c2])

                k_0 = _complex_spectral_kurtosis(c0, remove_mean=(idx_parent == 0))
                k_1 = _complex_spectral_kurtosis(c1, remove_mean=False)
                k_2 = _complex_spectral_kurtosis(c2, remove_mean=False)
                ternary_kurts.extend([k_0, k_1, k_2])
                if not (math.isnan(k_0) and math.isnan(k_1) and math.isnan(k_2)):
                    any_ternary_valid = True

            if any_ternary_valid:
                tern_level = round(float(k) + math.log2(3.0), 1)
                level_entries.append((tern_level, ternary_kurts, ternary_nodes))

        current_nodes = next_dyadic_nodes

    # Assemble NaN-padded 2D kurtosis_map and select global maximum node
    n_levels = len(level_entries)
    max_bands = max(len(entry[1]) for entry in level_entries)
    kmap = np.full((n_levels, max_bands), np.nan, dtype=np.float64)
    levels_arr = np.empty(n_levels, dtype=np.float64)

    best_k = -math.inf
    best_lvl = 0.0
    best_cf = 0.25 * fs
    best_bw = 0.5 * fs
    best_node = z0

    for row, (lvl_val, kurts, nodes) in enumerate(level_entries):
        levels_arr[row] = lvl_val
        n_bands = len(kurts)
        bw = (0.5 * fs) / float(n_bands)
        for col, k_val in enumerate(kurts):
            kmap[row, col] = k_val
            if not math.isnan(k_val) and k_val > best_k and nodes[col].size > 0:
                best_k = k_val
                best_lvl = lvl_val
                best_bw = bw
                best_cf = (float(col) + 0.5) * bw
                best_node = nodes[col]

    if not math.isfinite(best_k):
        best_k = 0.0

    filtered_full = extract_kurtogram_band(
        arr, fs=fs, center_freq=best_cf, bandwidth=best_bw, backend="python"
    )

    return KurtogramResult(
        kurtosis_map=kmap,
        levels=levels_arr,
        best_level=best_lvl,
        best_center_freq=best_cf,
        best_bandwidth=best_bw,
        max_kurtosis=best_k,
        filtered_analytic=filtered_full,
        node_analytic=best_node,
    )
