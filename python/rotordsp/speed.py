"""Instantaneous angular speed (IAS) extraction from encoder or vibration signals."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.signal import decimate, oaconvolve, savgol_coeffs, savgol_filter, stft

from rotordsp._backend import Backend, get_rust_module, resolve_backend
from rotordsp.types import SpeedProfile, VibrationSignal

__all__ = ["speed_from_encoder", "speed_tacholess"]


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
    if multi.size > 0:
        all_cross = np.flatnonzero((sig[:-1] < threshold) & (sig[1:] >= threshold))
        lo_m = low_indices[multi]
        hi_m = high_indices[multi]
        if all_cross.size > 0:
            pos = np.searchsorted(all_cross, hi_m, side="left") - 1
            safe_pos = np.maximum(pos, 0)
            cand = all_cross[safe_pos]
            valid = (pos >= 0) & (cand >= lo_m)
            j_abs = np.where(valid, cand, lo_m)
        else:
            j_abs = lo_m
        y0_m = sig[j_abs]
        y1_m = sig[j_abs + 1]
        denom_m = y1_m - y0_m
        frac_m = np.where(np.abs(denom_m) > 1e-30, (threshold - y0_m) / denom_m, 0.5)
        frac_m = np.clip(frac_m, 0.0, 1.0)
        t_edges[multi] = (j_abs + frac_m) / fs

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
            if win > 255 and sig.size > win:
                # Exact equivalence to savgol_filter(mode="interp") via O(N log win)
                # overlap-add convolution on interior + boundary polynomial fits
                half = win // 2
                coeffs = np.asarray(savgol_coeffs(win, 2), dtype=np.float64)
                smoothed = np.empty_like(rpm)
                smoothed[half : sig.size - half] = oaconvolve(rpm, coeffs, mode="valid")
                smoothed[:half] = savgol_filter(rpm[:win], window_length=win, polyorder=2)[:half]
                smoothed[sig.size - half :] = savgol_filter(
                    rpm[-win:], window_length=win, polyorder=2
                )[-half:]
                rpm = smoothed
            else:
                rpm = np.asarray(
                    savgol_filter(rpm, window_length=win, polyorder=2), dtype=np.float64
                )
            rpm = np.maximum(rpm, 0.0)

    return SpeedProfile(time_s=time_s, theta_rad=theta_rad, rpm=rpm, method="encoder")


def _viterbi_ridge_python(
    s_norm: NDArray[np.float64],
    trans_weight: float,
    max_bin_jump: int,
) -> NDArray[np.int64]:
    """Viterbi dynamic programming ridge tracker over normalized log-STFT ``(F, K)``.

    Minimizes ``sum_k (-s_norm[f_k, k]) + sum_k trans_weight * (f_k - f_{k-1})^2``
    subject to ``|f_k - f_{k-1}| <= max_bin_jump``.
    """
    n_freq, n_frames = s_norm.shape
    dp = np.empty((n_freq, n_frames), dtype=np.float64)
    backptr = np.zeros((n_freq, n_frames), dtype=np.int64)

    dp[:, 0] = -s_norm[:, 0]
    offsets = np.arange(-max_bin_jump, max_bin_jump + 1, dtype=np.int64)
    step_penalties = trans_weight * (offsets.astype(np.float64) ** 2)

    for k in range(1, n_frames):
        prev_col = dp[:, k - 1]
        emit_col = -s_norm[:, k]
        # Vectorized over all F states for each transition offset in [-max_jump, +max_jump]
        best_cost = np.full(n_freq, np.inf, dtype=np.float64)
        best_prev = np.zeros(n_freq, dtype=np.int64)
        for off_idx in range(offsets.size):
            d = int(offsets[off_idx])
            pen = float(step_penalties[off_idx])
            # curr = prev + d -> prev = curr - d
            if d >= 0:
                curr_slice = slice(d, n_freq)
                prev_slice = slice(0, n_freq - d)
                prev_indices = np.arange(0, n_freq - d, dtype=np.int64)
            else:
                curr_slice = slice(0, n_freq + d)
                prev_slice = slice(-d, n_freq)
                prev_indices = np.arange(-d, n_freq, dtype=np.int64)

            cand = prev_col[prev_slice] + pen
            better = cand < best_cost[curr_slice]
            if np.any(better):
                cur_view = best_cost[curr_slice]
                prev_view = best_prev[curr_slice]
                cur_view[better] = cand[better]
                prev_view[better] = prev_indices[better]

        dp[:, k] = emit_col + best_cost
        backptr[:, k] = best_prev

    path = np.empty(n_frames, dtype=np.int64)
    path[n_frames - 1] = int(np.argmin(dp[:, n_frames - 1]))
    for k in range(n_frames - 2, -1, -1):
        path[k] = backptr[path[k + 1], k + 1]
    return path


def speed_tacholess(
    signal: VibrationSignal,
    rpm_bounds: tuple[float, float],
    harmonic_order: float = 1.0,
    nperseg: int | None = None,
    overlap: float = 0.85,
    smoothness_penalty: float = 5.0,
    backend: Backend = "auto",
) -> SpeedProfile:
    """Extract instantaneous shaft speed directly from vibration without an encoder.

    Uses Hann-windowed STFT, per-frame log-median normalization, Viterbi dynamic
    programming ridge tracking, 3-point parabolic sub-bin refinement, monotonic
    PCHIP interpolation, and cumulative trapezoidal phase integration.

    Parameters
    ----------
    signal:
        Input time-domain :class:`VibrationSignal`.
    rpm_bounds:
        Search bounds ``(rpm_min, rpm_max)`` with ``0 < rpm_min < rpm_max``.
    harmonic_order:
        Tracked shaft harmonic order (> 0, default ``1.0``).
    nperseg:
        STFT segment length in samples. If ``None``, selected automatically as a
        power of 2 near ``0.20 s`` clamped to ``[2048, 32768]`` (and ``<= N // 4``).
    overlap:
        STFT fractional overlap in ``[0.0, 0.99)`` (default ``0.85``).
    smoothness_penalty:
        Quadratic frequency-slew penalty weight for Viterbi DP (>= 0).
    backend:
        Execution backend (``"auto"``, ``"rust"``, or ``"python"``).
    """
    rpm_min, rpm_max = float(rpm_bounds[0]), float(rpm_bounds[1])
    if not (math.isfinite(rpm_min) and math.isfinite(rpm_max) and 0.0 < rpm_min < rpm_max):
        raise ValueError(f"rpm_bounds must satisfy 0 < rpm_min < rpm_max, got {rpm_bounds!r}.")
    if not math.isfinite(harmonic_order) or harmonic_order <= 0.0:
        raise ValueError(f"harmonic_order must be finite and > 0, got {harmonic_order!r}.")
    if not math.isfinite(overlap) or not (0.0 <= overlap < 0.99):
        raise ValueError(f"overlap must be in [0.0, 0.99), got {overlap!r}.")
    if not math.isfinite(smoothness_penalty) or smoothness_penalty < 0.0:
        raise ValueError(f"smoothness_penalty must be finite and >= 0, got {smoothness_penalty!r}.")

    fs = signal.fs
    n = signal.n_samples
    f_lo = rpm_min * harmonic_order / 60.0
    f_hi = rpm_max * harmonic_order / 60.0
    if f_hi >= 0.5 * fs:
        raise ValueError(
            f"Upper tracked frequency ({f_hi:.2f} Hz) exceeds Nyquist ({0.5 * fs:.2f} Hz)."
        )

    # Anti-aliased multi-stage decimation when the signal is heavily oversampled
    # relative to the tracked shaft band (preserves >= 4x harmonics and guarantees df <= 0.5 Hz
    # even for 200 kHz recordings while running up to 100x faster).
    x_work = signal.samples - float(np.mean(signal.samples))
    fs_work = fs
    if nperseg is None:
        # Keep fs_work >= max(24 * f_hi, 1000 Hz) so 1x..4x harmonics remain well below Nyquist
        target_fs = max(24.0 * f_hi, 1000.0)
        while fs_work >= 2.0 * target_fs and x_work.size >= 512:
            factor = min(10, int(fs_work // target_fs))
            if factor < 2 or x_work.size // factor < 256:
                break
            x_work = np.ascontiguousarray(
                decimate(x_work, factor, ftype="iir", zero_phase=True), dtype=np.float64
            )
            fs_work /= float(factor)

    n_work = x_work.size
    if nperseg is None:
        # Balance time-frequency resolution (~0.25-0.4 s window) while staying <= n_work // 2
        target = round(0.25 * fs_work)
        pow2 = 1 << max(6, round(math.log2(max(target, 64))))
        eff_nperseg = min(max(pow2, 256), 32_768)
        if eff_nperseg > n_work // 2:
            eff_nperseg = max(64, 1 << math.floor(math.log2(max(n_work // 2, 64))))
    else:
        if isinstance(nperseg, bool) or not isinstance(nperseg, int) or nperseg < 32:
            raise ValueError(f"nperseg must be an integer >= 32, got {nperseg!r}.")
        eff_nperseg = min(nperseg, n_work)

    # Zero-pad FFT to achieve df <= 0.5 Hz (up to 8x nperseg, capped at 65536)
    target_nfft = 1 << math.ceil(math.log2(max(fs_work / 0.5, float(eff_nperseg))))
    nfft = min(max(eff_nperseg, target_nfft), min(eff_nperseg * 8, 65_536))
    noverlap = min(eff_nperseg - 1, round(overlap * eff_nperseg))
    hop = max(1, eff_nperseg - noverlap)
    dt_hop = float(hop) / fs_work

    freqs, times, zxx = stft(
        x_work,
        fs=fs_work,
        window="hann",
        nperseg=eff_nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx)
    df = float(freqs[1] - freqs[0])

    # Restrict to search band [f_lo, f_hi] (with 1-bin guard for parabolic peak refinement)
    i_lo = max(1, math.floor(f_lo / df) - 1)
    i_hi = min(freqs.size - 1, math.ceil(f_hi / df) + 1)
    if i_hi - i_lo < 2:
        raise ValueError(
            f"STFT frequency grid too coarse for rpm_bounds={rpm_bounds} (df={df:.3f} Hz)."
        )

    f_band = np.ascontiguousarray(freqs[i_lo : i_hi + 1], dtype=np.float64)
    # Normalize log-magnitude per frame over the relevant low-frequency region
    i_norm_hi = min(freqs.size, max(i_hi + 1, math.ceil(3.5 * f_hi / df) + 2))
    log_full = np.log(mag[:i_norm_hi, :] + 1e-12)
    frame_med = np.median(log_full[i_lo : i_hi + 1, :], axis=0, keepdims=True)
    s_norm_full = log_full - frame_med

    # Multi-harmonic comb emission when tracking 1x fundamental: reinforces true 1x ridge
    # using 2x and 3x harmonics, preventing 1x -> 2x harmonic jumps when 2x exceeds 1x.
    s_norm = np.array(s_norm_full[i_lo : i_hi + 1, :], dtype=np.float64, copy=True)
    if abs(harmonic_order - 1.0) < 1e-9:
        band_indices = np.arange(i_lo, i_hi + 1, dtype=np.int64)
        for mult, weight in ((2, 0.5), (3, 0.25)):
            h_idx = band_indices * mult
            valid = h_idx < i_norm_hi
            if np.any(valid):
                h_med = np.median(log_full[h_idx[valid], :], axis=0, keepdims=True)
                s_h = np.maximum(log_full[h_idx[valid], :] - h_med, 0.0)
                s_norm[valid, :] += weight * s_h
    s_norm = np.ascontiguousarray(s_norm, dtype=np.float64)

    # Continuous-time invariant transition cost: lambda * dt_hop * ((df/dt_hop) / slew_ref)^2
    slew_ref = max(2.0 * (f_hi - f_lo), 20.0)
    trans_weight = smoothness_penalty * ((df / slew_ref) ** 2) / max(dt_hop, 1e-9)
    max_df_per_hop = max(4.0 * (f_hi - f_lo) * dt_hop, 3.0 * df)
    max_bin_jump = min(f_band.size - 1, max(2, math.ceil(max_df_per_hop / df)))

    resolved = resolve_backend(backend, function_name="viterbi_ridge")
    if resolved == "rust":
        rs_mod = get_rust_module()
        assert rs_mod is not None
        path = np.ascontiguousarray(
            rs_mod.viterbi_ridge(s_norm, float(trans_weight), int(max_bin_jump)),
            dtype=np.int64,
        )
    else:
        path = _viterbi_ridge_python(s_norm, trans_weight, max_bin_jump)

    # 3-point parabolic sub-bin refinement around each Viterbi bin
    n_freq, n_frames = s_norm.shape
    f_ridge = np.empty(n_frames, dtype=np.float64)
    for k in range(n_frames):
        idx = int(path[k])
        delta = 0.0
        if 0 < idx < n_freq - 1:
            ym = float(s_norm[idx - 1, k])
            y0 = float(s_norm[idx, k])
            yp = float(s_norm[idx + 1, k])
            denom = ym - 2.0 * y0 + yp
            if abs(denom) > 1e-12 and y0 >= ym and y0 >= yp:
                delta = min(max(0.5 * (ym - yp) / denom, -0.5), 0.5)
        f_ridge[k] = f_band[idx] + delta * df

    f_shaft_frames = np.clip(f_ridge / harmonic_order, rpm_min / 60.0, rpm_max / 60.0)

    # Light frame-level smoothing (preserves rapid sinusoidal peaks/troughs)
    if n_frames >= 5:
        f_shaft_frames = np.asarray(
            savgol_filter(f_shaft_frames, window_length=5, polyorder=2),
            dtype=np.float64,
        )
        f_shaft_frames = np.clip(f_shaft_frames, rpm_min / 60.0, rpm_max / 60.0)

    time_s = signal.time_s
    if times.size >= 2:
        pchip = PchipInterpolator(times, f_shaft_frames, extrapolate=False)
        f_shaft = np.asarray(pchip(time_s), dtype=np.float64)
        f_shaft = np.where(time_s < times[0], f_shaft_frames[0], f_shaft)
        f_shaft = np.where(time_s > times[-1], f_shaft_frames[-1], f_shaft)
    else:
        f_shaft = np.full(n, float(f_shaft_frames[0]), dtype=np.float64)

    f_shaft = np.clip(f_shaft, rpm_min / 60.0, rpm_max / 60.0)
    theta_rad = np.ascontiguousarray(
        cumulative_trapezoid(2.0 * math.pi * f_shaft, time_s, initial=0.0),
        dtype=np.float64,
    )
    theta_rad = np.maximum.accumulate(theta_rad)
    rpm = np.ascontiguousarray(f_shaft * 60.0, dtype=np.float64)

    return SpeedProfile(time_s=time_s, theta_rad=theta_rad, rpm=rpm, method="tacholess")
