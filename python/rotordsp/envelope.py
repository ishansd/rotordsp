"""Analytic envelope extraction and order/frequency-domain Squared Envelope Spectrum (SES)."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.fft import rfft, rfftfreq
from scipy.signal import hilbert

from rotordsp.types import EnvelopeSpectrum
from rotordsp.whitening import _next_5smooth

__all__ = ["squared_envelope_spectrum"]


def _rfft_amplitude_spectrum(
    sq_env: NDArray[np.float64],
    fs_or_spr: float,
    *,
    domain: Literal["order", "frequency"] = "order",
    max_axis: float | None = None,
) -> EnvelopeSpectrum:
    """Compute single-sided Hann-windowed rFFT amplitude spectrum of a squared envelope."""
    arr = np.ascontiguousarray(sq_env, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 4:
        raise ValueError(f"Input must be a 1D array with at least 4 samples, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input must contain only finite values.")
    if not math.isfinite(fs_or_spr) or fs_or_spr <= 0.0:
        raise ValueError(f"fs_or_spr must be finite and > 0, got {fs_or_spr!r}.")
    if max_axis is not None and (not math.isfinite(max_axis) or max_axis <= 0.0):
        raise ValueError(f"max_axis must be finite and > 0 when set, got {max_axis!r}.")

    n = arr.size
    n_fft = _next_5smooth(n)
    centered = arr - float(np.mean(arr))
    win = np.hanning(n)
    win_sum = float(np.sum(win))
    spec = np.abs(rfft(centered * win, n=n_fft)) * (2.0 / (win_sum + 1e-30))
    spec[0] *= 0.5
    if n_fft % 2 == 0:
        spec[-1] *= 0.5

    axis = np.asarray(rfftfreq(n_fft, d=1.0 / fs_or_spr), dtype=np.float64)
    if max_axis is not None:
        mask = axis <= max_axis
        axis = axis[mask]
        spec = spec[mask]

    return EnvelopeSpectrum(
        axis=np.ascontiguousarray(axis, dtype=np.float64),
        amplitude=np.ascontiguousarray(spec, dtype=np.float64),
        domain=domain,
    )


def squared_envelope_spectrum(
    analytic_or_real: NDArray[np.float64] | NDArray[np.complex128],
    fs_or_spr: float,
    domain: Literal["order", "frequency"] = "order",
    max_axis: float | None = None,
) -> EnvelopeSpectrum:
    """Compute the Squared Envelope Spectrum (SES) in the order or frequency domain.

    Parameters
    ----------
    analytic_or_real:
        Complex analytic signal ``z`` (from which ``|z|^2`` is taken directly)
        or real bandpass waveform ``x`` (converted via ``hilbert(x)`` first).
    fs_or_spr:
        Sampling rate in Hz (when ``domain="frequency"``) or samples per shaft
        revolution (when ``domain="order"``).
    domain:
        Output spectrum axis domain: ``"order"`` (default) or ``"frequency"``.
    max_axis:
        Optional upper cutoff along the output axis.
    """
    arr = np.asarray(analytic_or_real)
    if arr.ndim != 1 or arr.size < 4:
        raise ValueError(
            f"analytic_or_real must be a 1D array with at least 4 samples, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("analytic_or_real must contain only finite values.")

    if np.iscomplexobj(arr):
        z = np.ascontiguousarray(arr, dtype=np.complex128)
        sq_env = z.real * z.real + z.imag * z.imag
    else:
        x = np.ascontiguousarray(arr, dtype=np.float64)
        z = np.asarray(hilbert(x), dtype=np.complex128)
        sq_env = z.real * z.real + z.imag * z.imag

    return _rfft_amplitude_spectrum(sq_env, fs_or_spr, domain=domain, max_axis=max_axis)
