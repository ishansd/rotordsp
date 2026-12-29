"""Second-generation multi-order Vold-Kalman Filter (Vold et al. 1997)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded, solveh_banded

from rotordsp._backend import Backend, get_rust_module, resolve_backend
from rotordsp.types import SpeedProfile, VibrationSignal, VoldKalmanResult

__all__ = ["vold_kalman_filter"]


def _diff_stencil(filter_poles: Literal[1, 2, 3]) -> NDArray[np.float64]:
    """Return finite-difference operator coefficients D_p for pole order p in {1, 2, 3}."""
    if filter_poles == 1:
        return np.array([1.0, -1.0], dtype=np.float64)
    if filter_poles == 2:
        return np.array([1.0, -2.0, 1.0], dtype=np.float64)
    if filter_poles == 3:
        return np.array([1.0, -3.0, 3.0, -1.0], dtype=np.float64)
    raise ValueError(f"filter_poles must be 1, 2, or 3, got {filter_poles!r}.")


def _weighting_r(bw_hz: float, fs: float, filter_poles: Literal[1, 2, 3]) -> float:
    """Compute VKF structural smoothness weight ``r`` from desired 3 dB bandwidth [Hz]."""
    if not math.isfinite(bw_hz) or bw_hz <= 0.0:
        raise ValueError(f"bandwidth_hz must be finite and > 0, got {bw_hz!r}.")
    phi_bw = max(math.pi * bw_hz / fs, 1e-7)
    denom_base = max(2.0 - 2.0 * math.cos(phi_bw), 1e-18)
    denom = denom_base**filter_poles
    return math.sqrt((math.sqrt(2.0) - 1.0) / denom)


def _solve_vkf_kkt_python(
    y: NDArray[np.float64],
    phases: NDArray[np.float64],
    r_weights: NDArray[np.float64],
    filter_poles: Literal[1, 2, 3],
) -> NDArray[np.complex128]:
    """Solve ill-conditioned high-pole VKF via the un-squared banded KKT system.

    Introduces auxiliary variables ``v_k = r_k * D_p a_k`` so the matrix scales
    as ``O(r_k)`` instead of ``O(r_k^2)``, preserving float64 precision for
    narrowband 3-pole filters where ``r_k^2 > 1e12``.

    Interleaved unknown order per sample ``n``:
    ``[a_0(n), ..., a_{M-1}(n), v_0(n), ..., v_{M-1}(n)]`` (stride ``2 * M``).
    """
    m_total, n = phases.shape
    p = int(filter_poles)
    d_coeffs = _diff_stencil(filter_poles)
    stride = 2 * m_total
    dim = stride * n
    # Bandwidth: a_k(n) couples to v_k(n - p .. n) and v_k(n) couples to a_k(n .. n + p)
    kl = p * stride + m_total
    ku = p * stride + m_total

    carriers = np.exp(1j * phases)
    ab = np.zeros((kl + ku + 1, dim), dtype=np.complex128)
    rhs = np.zeros(dim, dtype=np.complex128)

    def _add_band(
        row_idx: NDArray[np.int64], col_idx: NDArray[np.int64], vals: NDArray[np.complex128] | float
    ) -> None:
        ab[ku + row_idx - col_idx, col_idx] += vals

    t_all = np.arange(n, dtype=np.int64)
    # 1. Data block (a, a): H_data = A^H A, RHS = A^H y
    for k in range(m_total):
        idx_k = t_all * stride + k
        c_k = carriers[k]
        _add_band(idx_k, idx_k, 1.0 + 1e-12)
        rhs[idx_k] = np.conj(c_k) * y
        for l_idx in range(k + 1, m_total):
            idx_l = t_all * stride + l_idx
            cross = np.conj(carriers[l_idx]) * c_k
            _add_band(idx_l, idx_k, cross)
            _add_band(idx_k, idx_l, np.conj(cross))

    # 2. Auxiliary block (v, v): -I
    for k in range(m_total):
        idx_v = t_all * stride + m_total + k
        _add_band(idx_v, idx_v, -1.0)

    # 3. Coupling blocks: r_k * D_p (row v_s, col a_{s+q}) and r_k * D_p^T (row a_{s+q}, col v_s)
    n_rows = n - p
    if n_rows > 0:
        s_idx = np.arange(n_rows, dtype=np.int64)
        for k in range(m_total):
            rk = float(r_weights[k])
            row_v = s_idx * stride + m_total + k
            for q in range(p + 1):
                val = rk * float(d_coeffs[q])
                col_a = (s_idx + q) * stride + k
                _add_band(row_v, col_a, val)
                _add_band(col_a, row_v, val)

    sol = np.asarray(
        solve_banded((kl, ku), ab, rhs, overwrite_ab=True, overwrite_b=True),
        dtype=np.complex128,
    )
    envelopes = sol.reshape(n, stride)[:, :m_total].T
    return np.ascontiguousarray(envelopes, dtype=np.complex128)


def _solve_vkf_python(
    y: NDArray[np.float64],
    phases: NDArray[np.float64],
    r_weights: NDArray[np.float64],
    filter_poles: Literal[1, 2, 3],
) -> NDArray[np.complex128]:
    """Assemble and solve the interleaved banded Hermitian SPD VKF normal equations.

    Uses direct lower-banded Cholesky (``solveh_banded``) when well-conditioned
    (``max(r_weights) <= 1e6``) and automatically switches to the un-squared
    banded KKT system (``solve_banded``) for narrowband high-pole systems where
    ``r^2`` would exceed float64 dynamic range.
    """
    if float(np.max(r_weights)) > 1e6:
        return _solve_vkf_kkt_python(y, phases, r_weights, filter_poles)

    m_total, n = phases.shape
    p = int(filter_poles)
    d_coeffs = _diff_stencil(filter_poles)
    dim = m_total * n
    kd = p * m_total

    # Complex carrier phasors c_k(n) = exp(j * phase_k(n))
    carriers = np.exp(1j * phases)

    # Lower-banded storage: ab[row_offset, col] = H[col + row_offset, col]
    ab = np.zeros((kd + 1, dim), dtype=np.complex128)
    rhs = np.empty(dim, dtype=np.complex128)

    # 1. Data-equation block: A^H A (strictly block-diagonal per time sample n) and A^H y
    # Small Tikhonov floor 1e-12 ensures strict SPD even for near-collinear carriers
    for k in range(m_total):
        c_k = carriers[k]
        ab[0, k::m_total] = 1.0 + 1e-12
        rhs[k::m_total] = np.conj(c_k) * y
        for l_idx in range(k + 1, m_total):
            # H[n*M + l, n*M + k] = conj(c_l(n)) * c_k(n), lower-band offset = l - k
            ab[l_idx - k, k::m_total] = np.conj(carriers[l_idx]) * c_k

    # 2. Structural smoothness blocks: r_k^2 * (D_p^T D_p) along each order k
    # Each row s in [0, N - p) of D_p contributes d[a] * d[b] to (s + a, s + b) for a >= b
    n_rows = n - p
    if n_rows > 0:
        for a in range(p + 1):
            da = float(d_coeffs[a])
            for b in range(a + 1):
                db = float(d_coeffs[b])
                coeff = da * db
                row_off = (a - b) * m_total
                # Column time indices are j = b .. b + n_rows - 1
                for k in range(m_total):
                    weight = float(r_weights[k] * r_weights[k]) * coeff
                    col_start = b * m_total + k
                    col_stop = (b + n_rows) * m_total + k
                    ab[row_off, col_start:col_stop:m_total] += weight

    sol = np.asarray(
        solveh_banded(ab, rhs, lower=True, overwrite_ab=True, overwrite_b=True),
        dtype=np.complex128,
    )
    envelopes = sol.reshape(n, m_total).T
    return np.ascontiguousarray(envelopes, dtype=np.complex128)


def vold_kalman_filter(
    signal: VibrationSignal,
    speed: SpeedProfile,
    orders: Sequence[float],
    bandwidth_hz: float | Sequence[float] = 2.0,
    filter_poles: Literal[1, 2, 3] = 2,
    backend: Backend = "auto",
    *,
    fixed_freqs_hz: Sequence[float] = (),
) -> VoldKalmanResult:
    """Extract simultaneous (including crossing) order waveforms via 2nd-gen VKF.

    Solves the coupled Hermitian positive-definite banded normal equations
    ``(A^H A + R^2 D_p^T D_p) a = A^H y`` in ``O(N * M^3 * p^2)`` time.

    Parameters
    ----------
    signal:
        Input time-domain :class:`VibrationSignal`.
    speed:
        Instantaneous shaft angle :class:`SpeedProfile` aligned with ``signal``.
    orders:
        Non-empty sequence of shaft orders to extract (e.g. ``[1.0, 2.0, 3.0]``).
    bandwidth_hz:
        Scalar or per-order 3 dB filter bandwidth in Hz (> 0, default ``2.0``).
    filter_poles:
        Smoothness difference order ``p`` in ``{1, 2, 3}`` (default ``2``).
    backend:
        Execution backend (``"auto"``, ``"rust"``, or ``"python"``).
    fixed_freqs_hz:
        Optional fixed-frequency interference tones [Hz] (e.g. ``(100.0,)`` mains
        hum) included in the coupled simultaneous solve so crossing fixed-Hz
        components are cleanly decoupled from tracked shaft orders.
    """
    orders_tuple = tuple(float(o) for o in orders)
    if len(orders_tuple) == 0:
        raise ValueError("orders must be a non-empty sequence.")
    if not all(math.isfinite(o) for o in orders_tuple):
        raise ValueError("All orders must be finite.")
    if filter_poles not in (1, 2, 3):
        raise ValueError(f"filter_poles must be 1, 2, or 3, got {filter_poles!r}.")

    fixed_tuple = tuple(float(f) for f in fixed_freqs_hz)
    if not all(math.isfinite(f) and f >= 0.0 for f in fixed_tuple):
        raise ValueError("All fixed_freqs_hz must be finite and >= 0.")

    n_orders = len(orders_tuple)
    n_fixed = len(fixed_tuple)
    m_total = n_orders + n_fixed

    if isinstance(bandwidth_hz, (int, float)):
        bw_list = [float(bandwidth_hz)] * m_total
    else:
        bw_seq = [float(b) for b in bandwidth_hz]
        if len(bw_seq) == n_orders:
            bw_list = bw_seq + [bw_seq[0]] * n_fixed
        elif len(bw_seq) == m_total:
            bw_list = bw_seq
        else:
            raise ValueError(
                f"bandwidth_hz length ({len(bw_seq)}) must match orders ({n_orders}) "
                f"or orders + fixed_freqs_hz ({m_total})."
            )

    n = signal.n_samples
    if speed.theta_rad.size == n:
        theta = speed.theta_rad
    else:
        theta = np.ascontiguousarray(
            np.interp(signal.time_s, speed.time_s, speed.theta_rad), dtype=np.float64
        )

    phases = np.empty((m_total, n), dtype=np.float64)
    for k, ord_val in enumerate(orders_tuple):
        phases[k, :] = ord_val * theta
    if n_fixed > 0:
        t = signal.time_s
        for j, freq_hz in enumerate(fixed_tuple):
            phases[n_orders + j, :] = 2.0 * math.pi * freq_hz * t

    r_weights = np.array(
        [_weighting_r(bw, signal.fs, filter_poles) for bw in bw_list],
        dtype=np.float64,
    )

    y = signal.samples
    resolved = resolve_backend(backend, function_name="vold_kalman_solve")
    if resolved == "rust":
        rs_mod = get_rust_module()
        assert rs_mod is not None
        all_envelopes = np.ascontiguousarray(
            rs_mod.vold_kalman_solve(y, phases, r_weights, int(filter_poles)),
            dtype=np.complex128,
        )
    else:
        all_envelopes = _solve_vkf_python(y, phases, r_weights, filter_poles)

    envelopes = np.ascontiguousarray(all_envelopes[:n_orders, :], dtype=np.complex128)
    reconstructed = np.empty((n_orders, n), dtype=np.float64)
    for k, ord_val in enumerate(orders_tuple):
        carrier = np.exp(1j * phases[k, :])
        scale = 1.0 if abs(ord_val) < 1e-12 else 2.0
        reconstructed[k, :] = scale * np.real(envelopes[k, :] * carrier)

    residual = np.ascontiguousarray(y - np.sum(reconstructed, axis=0), dtype=np.float64)

    return VoldKalmanResult(
        orders=orders_tuple,
        complex_envelopes=envelopes,
        reconstructed=reconstructed,
        residual=residual,
    )
