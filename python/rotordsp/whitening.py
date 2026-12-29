"""Pre-whitening and deterministic component suppression (CPW and TSA)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, rfft

from rotordsp._backend import Backend, get_rust_module, resolve_backend
from rotordsp.types import OrderSignal

__all__ = ["cepstrum_prewhiten", "tsa_residual"]


def _next_5smooth(n: int) -> int:
    """Return the smallest 5-smooth integer (2^a * 3^b * 5^c) >= n.

    Shared by both Python and Rust backends so zero-padded FFT lengths are
    identical for prime/non-smooth lengths.
    """
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            # Find smallest power of 2 such that p2 * p35 >= n
            q = (n + p35 - 1) // p35
            p2 = 1 << (q - 1).bit_length() if q > 1 else 1
            cand = p2 * p35
            if cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    return best


def cepstrum_prewhiten(
    samples: NDArray[np.float64],
    eps_rel: float = 1e-12,
    backend: Backend = "auto",
) -> NDArray[np.float64]:
    """Apply Borghesani (2013) Cepstrum Pre-Whitening (CPW).

    Normalizes the Fourier spectrum magnitude to unity while preserving phase:
    ``ifft(X / (|X| + eps_rel * max(|X|)))``. Strongly suppresses narrowband
    deterministic gear-mesh and shaft harmonics while preserving broadband
    bearing impact modulations.

    Parameters
    ----------
    samples:
        1D real finite input waveform.
    eps_rel:
        Relative magnitude floor preventing division by zero (> 0).
    backend:
        Execution backend (``"auto"``, ``"rust"``, or ``"python"``).
    """
    arr = np.ascontiguousarray(samples, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"samples must be a 1D array with at least 2 points, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples must contain only finite values.")
    if not math.isfinite(eps_rel) or eps_rel <= 0.0:
        raise ValueError(f"eps_rel must be finite and > 0, got {eps_rel!r}.")

    resolved = resolve_backend(backend, function_name="cepstrum_prewhiten")
    if resolved == "rust":
        rs_mod = get_rust_module()
        assert rs_mod is not None
        return np.ascontiguousarray(
            rs_mod.cepstrum_prewhiten(arr, float(eps_rel)), dtype=np.float64
        )

    n = arr.size
    x = arr - float(np.mean(arr))
    n_fft = _next_5smooth(n)
    spec = rfft(x, n=n_fft)
    mag = np.abs(spec)
    max_mag = float(np.max(mag))
    if max_mag <= 0.0:
        return np.zeros(n, dtype=np.float64)

    floor = eps_rel * max_mag
    whitened_spec = spec / (mag + floor)
    out = irfft(whitened_spec, n=n_fft)[:n]
    return np.ascontiguousarray(out, dtype=np.float64)


def tsa_residual(
    order_signal: OrderSignal,
    backend: Backend = "auto",
) -> OrderSignal:
    """Compute the order-domain Time Synchronous Average (TSA) residual.

    Averages complete shaft revolutions point-by-point and subtracts the
    synchronous mean to strip shaft-locked periodic components (imbalance,
    gear mesh) while leaving asynchronous bearing fault impulses intact.
    """
    spr_f = order_signal.samples_per_rev
    spr = round(spr_f)
    if abs(spr_f - float(spr)) > 1e-6 or spr < 2:
        raise ValueError(f"tsa_residual requires an integer samples_per_rev >= 2, got {spr_f}.")

    n = order_signal.samples.size
    n_complete = n // spr
    if n_complete < 2:
        raise ValueError(
            f"tsa_residual requires at least 2 complete revolutions; got {n / spr:.2f}."
        )

    resolved = resolve_backend(backend, function_name="tsa_residual")
    if resolved == "rust":
        rs_mod = get_rust_module()
        assert rs_mod is not None
        res = np.ascontiguousarray(
            rs_mod.tsa_residual(order_signal.samples, int(spr)), dtype=np.float64
        )
        return OrderSignal(
            samples=res,
            samples_per_rev=order_signal.samples_per_rev,
            n_revolutions=order_signal.n_revolutions,
            theta_start_rad=order_signal.theta_start_rad,
        )

    n_full = n_complete * spr
    mat = order_signal.samples[:n_full].reshape(n_complete, spr)
    tsa_mean = np.mean(mat, axis=0)

    out = np.empty_like(order_signal.samples)
    out[:n_full] = (mat - tsa_mean[None, :]).reshape(n_full)
    rem = n - n_full
    if rem > 0:
        out[n_full:] = order_signal.samples[n_full:] - tsa_mean[:rem]

    return OrderSignal(
        samples=np.ascontiguousarray(out, dtype=np.float64),
        samples_per_rev=order_signal.samples_per_rev,
        n_revolutions=order_signal.n_revolutions,
        theta_start_rad=order_signal.theta_start_rad,
    )
