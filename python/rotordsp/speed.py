"""Instantaneous angular speed (IAS) extraction from encoder or vibration signals."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

from rotordsp.types import SpeedProfile

__all__ = ["speed_from_encoder"]


def _detect_rising_edges_schmitt(
    sig: NDArray[np.float64],
    fs: float,
    threshold: float,
    hysteresis: float,
) -> NDArray[np.float64]:
    """Detect rising-edge timestamps [s] via vectorized Schmitt trigger + linear interpolation."""
    low_thresh = threshold - hysteresis
    high_thresh = threshold + hysteresis

    above_high = sig >= high_thresh
    below_low = sig <= low_thresh
    event_idx = np.flatnonzero(above_high | below_low)
    if event_idx.size < 2:
        return np.empty(0, dtype=np.float64)

    event_high = above_high[event_idx]
    rising_pos = np.flatnonzero((~event_high[:-1]) & event_high[1:])
    if rising_pos.size == 0:
        return np.empty(0, dtype=np.float64)

    low_indices = event_idx[rising_pos]
    high_indices = event_idx[rising_pos + 1]

    # Fast path for direct 1-sample transitions (typical for square-wave encoders)
    t_edges = np.empty(rising_pos.size, dtype=np.float64)
    adjacent = (high_indices - low_indices) == 1
    if np.any(adjacent):
        j = low_indices[adjacent]
        y0 = sig[j]
        y1 = sig[j + 1]
        denom = y1 - y0
        frac = np.where(np.abs(denom) > 1e-30, (threshold - y0) / denom, 0.5)
        frac = np.clip(frac, 0.0, 1.0)
        t_edges[adjacent] = (j + frac) / fs

    # General path for multi-sample transitions (e.g. sine or band-limited encoders)
    multi = np.flatnonzero(~adjacent)
    for k in multi:
        lo = int(low_indices[k])
        hi = int(high_indices[k])
        seg = sig[lo : hi + 1]
        cross = np.flatnonzero((seg[:-1] < threshold) & (seg[1:] >= threshold))
        j_local = int(cross[-1]) if cross.size > 0 else 0
        j_abs = lo + j_local
        y0_s = float(sig[j_abs])
        y1_s = float(sig[j_abs + 1])
        denom_s = y1_s - y0_s
        frac_s = (threshold - y0_s) / denom_s if abs(denom_s) > 1e-30 else 0.5
        frac_s = min(max(frac_s, 0.0), 1.0)
        t_edges[k] = (j_abs + frac_s) / fs

    return t_edges


def speed_from_encoder(
    encoder_signal: NDArray[np.float64],
    fs: float,
    pulses_per_rev: int = 1024,
    threshold: float | None = None,
    smoothing_s: float = 0.05,
) -> SpeedProfile:
    """Extract instantaneous shaft angle and RPM from an incremental encoder waveform.

    Uses Schmitt-trigger hysteresis (±10% of signal swing) to reject electrical
    bounce noise, linear sub-sample crossing interpolation, monotonic PCHIP
    interpolation of unwrapped shaft angle, and Savitzky-Golay RPM smoothing.

    Parameters
    ----------
    encoder_signal:
        1D uniformly sampled encoder pulse waveform.
    fs:
        Sampling frequency in Hz (> 0).
    pulses_per_rev:
        Encoder counts (rising edges) per full shaft revolution (>= 1).
    threshold:
        Optional rising-edge crossing level. If ``None``, defaults to the
        midpoint of the 5th and 95th percentiles.
    smoothing_s:
        Savitzky-Golay smoothing window duration in seconds (>= 0). Set to
        ``0.0`` to disable smoothing.
    """
    sig = np.ascontiguousarray(encoder_signal, dtype=np.float64)
    if sig.ndim != 1 or sig.size < 4:
        raise ValueError(
            f"encoder_signal must be a 1D array with at least 4 samples, got shape {sig.shape}."
        )
    if not np.all(np.isfinite(sig)):
        raise ValueError("encoder_signal must contain only finite values.")
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs!r}.")
    if (
        isinstance(pulses_per_rev, bool)
        or not isinstance(pulses_per_rev, int)
        or pulses_per_rev < 1
    ):
        raise ValueError(f"pulses_per_rev must be an integer >= 1, got {pulses_per_rev!r}.")
    if not math.isfinite(smoothing_s) or smoothing_s < 0.0:
        raise ValueError(f"smoothing_s must be finite and >= 0, got {smoothing_s!r}.")

    p5 = float(np.percentile(sig, 5.0))
    p95 = float(np.percentile(sig, 95.0))
    swing = p95 - p5
    if swing <= 1e-12:
        raise ValueError("encoder_signal has near-zero swing; cannot detect encoder pulses.")

    thresh = 0.5 * (p95 + p5) if threshold is None else float(threshold)
    if not math.isfinite(thresh):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")

    hysteresis = 0.10 * swing
    t_edges = _detect_rising_edges_schmitt(sig, fs, thresh, hysteresis)
    if t_edges.size < 3:
        raise ValueError(
            f"Insufficient encoder rising edges detected ({t_edges.size}); "
            "check threshold and signal quality."
        )

    # Ensure strictly increasing edge timestamps (guard against degenerate rounding)
    keep = np.concatenate(([True], np.diff(t_edges) > 1e-12))
    t_edges = t_edges[keep]
    if t_edges.size < 3:
        raise ValueError("Insufficient distinct encoder rising edges detected.")

    theta_edges = (2.0 * math.pi / float(pulses_per_rev)) * np.arange(
        t_edges.size, dtype=np.float64
    )
    time_s = np.arange(sig.size, dtype=np.float64) / fs

    # Monotonic PCHIP inside [t_edges[0], t_edges[-1]] + safe linear boundary extrapolation
    pchip = PchipInterpolator(t_edges, theta_edges, extrapolate=False)
    theta_rad = np.asarray(pchip(time_s), dtype=np.float64)

    # Linearly extrapolate outside first/last edge using boundary secant slopes (>= 0)
    slope_start = max(
        float((theta_edges[1] - theta_edges[0]) / (t_edges[1] - t_edges[0])),
        0.0,
    )
    slope_end = max(
        float((theta_edges[-1] - theta_edges[-2]) / (t_edges[-1] - t_edges[-2])),
        0.0,
    )
    before = time_s < t_edges[0]
    after = time_s > t_edges[-1]
    if np.any(before):
        theta_rad[before] = theta_edges[0] + slope_start * (time_s[before] - t_edges[0])
    if np.any(after):
        theta_rad[after] = theta_edges[-1] + slope_end * (time_s[after] - t_edges[-1])

    # Guard against tiny numerical non-monotonicity from floating-point rounding
    theta_rad = np.maximum.accumulate(theta_rad)

    # Instantaneous angular velocity from PCHIP derivative + boundary slopes
    dtheta_dt = np.asarray(pchip.derivative()(time_s), dtype=np.float64)
    if np.any(before):
        dtheta_dt[before] = slope_start
    if np.any(after):
        dtheta_dt[after] = slope_end
    dtheta_dt = np.maximum(dtheta_dt, 0.0)

    rpm = dtheta_dt * (60.0 / (2.0 * math.pi))

    if smoothing_s > 0.0 and sig.size >= 7:
        win = round(smoothing_s * fs)
        if win % 2 == 0:
            win += 1
        max_odd = sig.size if sig.size % 2 == 1 else sig.size - 1
        win = min(max(win, 5), max_odd)
        if win >= 5:
            rpm = np.asarray(savgol_filter(rpm, window_length=win, polyorder=2), dtype=np.float64)
            rpm = np.maximum(rpm, 0.0)

    return SpeedProfile(time_s=time_s, theta_rad=theta_rad, rpm=rpm, method="encoder")
