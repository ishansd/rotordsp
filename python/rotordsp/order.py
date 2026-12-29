"""Computed Order Tracking (COT) and angular-domain resampling."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.fft import rfft, rfftfreq
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import butter, sosfiltfilt

from rotordsp._backend import Backend, resolve_backend
from rotordsp.types import OrderSignal, SpeedProfile, VibrationSignal

__all__ = ["computed_order_tracking", "rpm_order_map"]


def _sinc_interpolate(
    samples: NDArray[np.float64],
    u_indices: NDArray[np.float64],
    half_width: int = 16,
    kaiser_beta: float = 8.0,
) -> NDArray[np.float64]:
    """Windowed Whittaker-Shannon sinc interpolation at fractional sample indices."""
    n = samples.size
    m = u_indices.size
    out = np.empty(m, dtype=np.float64)
    offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)
    # Chunk to bound peak memory when m is large (e.g., 2M samples)
    chunk_size = 16_384
    norm_factor = float(np.i0(kaiser_beta))

    for start in range(0, m, chunk_size):
        stop = min(start + chunk_size, m)
        u = u_indices[start:stop]
        center = np.rint(u).astype(np.int64)
        idx = center[:, None] + offsets[None, :].astype(np.int64)
        valid = (idx >= 0) & (idx < n)
        idx_clamped = np.clip(idx, 0, n - 1)

        delta = u[:, None] - idx.astype(np.float64)
        # Kaiser window over [-half_width, half_width]
        ratio = delta / float(half_width + 1)
        inside = np.abs(ratio) < 1.0
        arg = np.where(inside, kaiser_beta * np.sqrt(np.maximum(1.0 - ratio * ratio, 0.0)), 0.0)
        win = np.where(inside, np.i0(arg) / norm_factor, 0.0)

        weights = np.sinc(delta) * win * valid
        w_sum = np.sum(weights, axis=1)
        vals = np.sum(samples[idx_clamped] * weights, axis=1)
        out[start:stop] = np.where(
            np.abs(w_sum) > 1e-12, vals / w_sum, samples[np.clip(center, 0, n - 1)]
        )

    return out


def computed_order_tracking(
    signal: VibrationSignal,
    speed: SpeedProfile,
    samples_per_rev: int = 256,
    method: Literal["cubic", "pchip", "sinc"] = "cubic",
    anti_alias: bool = True,
    backend: Backend = "auto",
) -> OrderSignal:
    """Resample a time-domain vibration signal onto a uniform shaft-angle grid.

    Parameters
    ----------
    signal:
        Input time-domain :class:`VibrationSignal`.
    speed:
        Instantaneous shaft angle & speed :class:`SpeedProfile`.
    samples_per_rev:
        Angular sampling density in samples per full shaft revolution (>= 2).
    method:
        Interpolation kernel: ``"cubic"`` (default), ``"pchip"``, or ``"sinc"``.
    anti_alias:
        If ``True``, apply a zero-phase 4th-order Butterworth lowpass filter
        before angular resampling when the angular Nyquist frequency falls below
        ``0.45 * signal.fs``.
    backend:
        Execution backend (``"auto"``, ``"rust"``, or ``"python"``).
    """
    if (
        isinstance(samples_per_rev, bool)
        or not isinstance(samples_per_rev, int)
        or samples_per_rev < 2
    ):
        raise ValueError(f"samples_per_rev must be an integer >= 2, got {samples_per_rev!r}.")
    if method not in ("cubic", "pchip", "sinc"):
        raise ValueError(
            f"Unknown interpolation method {method!r}; expected 'cubic', 'pchip', 'sinc'."
        )

    theta = speed.theta_rad
    if np.any(np.diff(theta) < -1e-9):
        raise ValueError("speed.theta_rad must be monotonically non-decreasing.")

    theta_span = float(theta[-1] - theta[0])
    if theta_span <= 0.0:
        raise ValueError("speed.theta_rad spans zero revolutions; cannot perform COT.")

    n_rev_total = theta_span / (2.0 * math.pi)
    n_out = math.floor(n_rev_total * samples_per_rev)
    if n_out < 2:
        raise ValueError(
            f"Signal spans only {n_rev_total:.4f} revolutions, insufficient for "
            f"samples_per_rev={samples_per_rev}."
        )

    # Optional zero-phase anti-aliasing lowpass prior to decimation in angle domain
    x_work = signal.samples
    if anti_alias and x_work.size > 32:
        f_min = float(np.min(speed.rpm)) / 60.0
        f_max = float(np.max(speed.rpm)) / 60.0
        f_nyq_angle_min = 0.5 * float(samples_per_rev) * f_min
        if f_min > 0.0 and f_nyq_angle_min < 0.45 * signal.fs:
            fc = min(0.45 * float(samples_per_rev) * f_max, 0.48 * signal.fs)
            wn = fc / (0.5 * signal.fs)
            if 0.0 < wn < 0.98:
                sos = butter(4, wn, btype="low", output="sos")
                x_work = np.ascontiguousarray(sosfiltfilt(sos, x_work), dtype=np.float64)

    resolved = resolve_backend(backend, function_name="cot_resample")
    if resolved == "rust" and method in ("cubic", "pchip", "sinc"):
        from rotordsp._backend import get_rust_module

        rs_mod = get_rust_module()
        assert rs_mod is not None
        resampled = np.ascontiguousarray(
            rs_mod.cot_resample(
                x_work,
                signal.fs,
                speed.time_s,
                theta,
                int(samples_per_rev),
                method,
            ),
            dtype=np.float64,
        )
        return OrderSignal(
            samples=resampled,
            samples_per_rev=float(samples_per_rev),
            n_revolutions=float(resampled.size) / float(samples_per_rev),
            theta_start_rad=float(theta[0]),
        )

    theta_grid = theta[0] + np.arange(n_out, dtype=np.float64) * (
        2.0 * math.pi / float(samples_per_rev)
    )
    t_uniform = np.interp(theta_grid, theta, speed.time_s)
    t_sig = signal.time_s
    t_uniform = np.clip(t_uniform, float(t_sig[0]), float(t_sig[-1]))

    if method == "cubic":
        interp_fn = CubicSpline(t_sig, x_work)
        resampled = np.ascontiguousarray(interp_fn(t_uniform), dtype=np.float64)
    elif method == "pchip":
        pchip_fn = PchipInterpolator(t_sig, x_work)
        resampled = np.ascontiguousarray(pchip_fn(t_uniform), dtype=np.float64)
    else:
        u_indices = t_uniform * signal.fs
        resampled = np.ascontiguousarray(_sinc_interpolate(x_work, u_indices), dtype=np.float64)

    return OrderSignal(
        samples=resampled,
        samples_per_rev=float(samples_per_rev),
        n_revolutions=float(n_out) / float(samples_per_rev),
        theta_start_rad=float(theta[0]),
    )


def rpm_order_map(
    signal: VibrationSignal,
    speed: SpeedProfile,
    max_order: float = 20.0,
    order_resolution: float = 0.1,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute a time-varying RPM-vs-Order spectrogram (waterfall order map).

    Resamples the vibration signal into the uniform shaft-angle domain via COT,
    then evaluates overlapping Hann-windowed order spectra across revolution
    windows to map order amplitude against instantaneous shaft RPM.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        ``(rpm_axis, order_axis, amplitude_map)`` where ``amplitude_map`` has
        shape ``(rpm_axis.size, order_axis.size)``.
    """
    if not math.isfinite(max_order) or max_order <= 0.0:
        raise ValueError(f"max_order must be finite and > 0, got {max_order!r}.")
    if not math.isfinite(order_resolution) or order_resolution <= 0.0:
        raise ValueError(f"order_resolution must be finite and > 0, got {order_resolution!r}.")
    if order_resolution >= max_order:
        raise ValueError("order_resolution must be strictly smaller than max_order.")

    # Pick angular sampling density comfortably above Nyquist for max_order
    spr = max(64, 1 << math.ceil(math.log2(max(4.0 * max_order, 64.0))))
    order_sig = computed_order_tracking(
        signal, speed, samples_per_rev=spr, method="cubic", anti_alias=True
    )
    x_ang = order_sig.samples
    n_ang = x_ang.size
    n_revs = order_sig.n_revolutions

    win_revs = min(max(4.0, 1.0 / order_resolution), max(2.0, 0.5 * n_revs))
    win_len = min(n_ang, max(32, round(win_revs * spr)))
    hop = max(1, win_len // 4)
    nfft = max(win_len, round(float(spr) / order_resolution))

    order_axis = np.arange(0.0, max_order + 0.5 * order_resolution, order_resolution)
    raw_orders = np.asarray(rfftfreq(nfft, d=1.0 / float(spr)), dtype=np.float64)

    win = np.hanning(win_len)
    win_sum = float(np.sum(win))

    starts = list(range(0, max(1, n_ang - win_len + 1), hop))
    n_frames = len(starts)
    rpm_axis = np.empty(n_frames, dtype=np.float64)
    amp_map = np.empty((n_frames, order_axis.size), dtype=np.float64)

    theta_step = 2.0 * math.pi / float(spr)
    for idx_f, st in enumerate(starts):
        seg = x_ang[st : st + win_len]
        if seg.size < win_len:
            seg = np.pad(seg, (0, win_len - seg.size), mode="constant")
        seg_c = (seg - float(np.mean(seg))) * win
        spec = np.abs(rfft(seg_c, n=nfft)) * (2.0 / (win_sum + 1e-30))
        spec[0] *= 0.5
        amp_map[idx_f, :] = np.interp(order_axis, raw_orders, spec)

        center_theta = order_sig.theta_start_rad + (float(st) + 0.5 * float(win_len)) * theta_step
        rpm_axis[idx_f] = float(np.interp(center_theta, speed.theta_rad, speed.rpm))

    return (
        np.ascontiguousarray(rpm_axis, dtype=np.float64),
        np.ascontiguousarray(order_axis, dtype=np.float64),
        np.ascontiguousarray(amp_map, dtype=np.float64),
    )
