"""Layer 2 quantitative tests for rotordsp.whitening (CPW and TSA residual)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.fft import rfft, rfftfreq

from rotordsp.envelope import squared_envelope_spectrum
from rotordsp.kinematics import ER16K, bearing_fault_orders
from rotordsp.order import computed_order_tracking
from rotordsp.types import OrderSignal, VibrationSignal
from rotordsp.whitening import cepstrum_prewhiten, tsa_residual
from tests.synthetic import generate_bearing_signal, generate_speed_profile


def _narrowband_peak_db(x: np.ndarray, fs: float, target_hz: float) -> float:
    n = x.size
    win = np.hanning(n)
    spec = np.abs(rfft((x - np.mean(x)) * win))
    freqs = rfftfreq(n, d=1.0 / fs)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    peak = float(np.max(spec[max(1, idx - 2) : min(spec.size, idx + 3)]))
    bg = float(np.median(spec[10:]))
    return 20.0 * math.log10((peak + 1e-30) / (bg + 1e-30))


def _order_peak_snr_db(axis: np.ndarray, amp: np.ndarray, target_order: float) -> float:
    d_ord = float(axis[1] - axis[0])
    idx = round(target_order / d_ord)
    peak = float(np.max(amp[max(2, idx - 2) : min(amp.size, idx + 3)]))
    lo = max(2, idx - round(0.8 / d_ord))
    hi = min(amp.size, idx + round(0.8 / d_ord))
    guard = max(2, round(0.08 / d_ord))
    bg_slice = np.concatenate((amp[lo : max(lo, idx - guard)], amp[min(hi, idx + guard) : hi]))
    bg = float(np.median(bg_slice))
    return 20.0 * math.log10((peak + 1e-30) / (bg + 1e-30))


def test_cpw_suppresses_gear_harmonics_and_boosts_bearing_envelope_snr() -> None:
    """Layer 2 gate: Gear suppression > 30 dB; bearing envelope SNR increases >= 10 dB."""
    fs = 50_000.0
    duration_s = 2.0
    # Constant-RPM test with strong +20 dB deterministic gear-mesh tones masking weak BPFO impulses
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=duration_s,
        fs=fs,
        speed_profile="linear_ramp",
        rpm_start=1200.0,
        rpm_end=1200.0,  # constant 20 Hz shaft so gear mesh tones are sharp in frequency
        resonance_hz=12_000.0,
        slip_jitter=0.005,
        snr_db=0.0,
        shaft_harmonics=((1.0, 6.0), (2.0, 5.0), (3.0, 4.0)),
        gear_mesh_order=25.0,  # 500 Hz, 1000 Hz
        gear_mesh_amp=20.0,  # +26 dB above bearing impulses
        seed=42,
    )
    raw = case.signal.samples
    whitened = cepstrum_prewhiten(raw, backend="python")
    assert whitened.shape == raw.shape
    assert np.all(np.isfinite(whitened))

    # 1. Gear-mesh fundamental (500 Hz) suppression relative to spectral floor > 30 dB
    gear_before_db = _narrowband_peak_db(raw, fs, 500.0)
    gear_after_db = _narrowband_peak_db(whitened, fs, 500.0)
    suppression_db = gear_before_db - gear_after_db
    assert suppression_db > 30.0, (
        f"Expected gear suppression > 30 dB, got {suppression_db:.2f} dB "
        f"(before={gear_before_db:.1f}, after={gear_after_db:.1f})"
    )

    # 2. Bearing BPFO envelope SNR increases by >= 10 dB after CPW
    bpfo_order = bearing_fault_orders(ER16K)["BPFO"]
    ses_before = squared_envelope_spectrum(raw, fs, domain="frequency", max_axis=400.0)
    ses_after = squared_envelope_spectrum(whitened, fs, domain="frequency", max_axis=400.0)
    # At 1200 RPM (20 Hz shaft), BPFO Hz = bpfo_order * 20
    bpfo_hz = bpfo_order * 20.0
    snr_before = _order_peak_snr_db(ses_before.axis / 20.0, ses_before.amplitude, bpfo_order)
    snr_after = _order_peak_snr_db(ses_after.axis / 20.0, ses_after.amplitude, bpfo_order)
    gain_db = snr_after - snr_before
    assert bpfo_hz > 0.0
    assert gain_db >= 10.0, (
        f"Expected bearing envelope SNR gain >= 10 dB, got {gain_db:.2f} dB "
        f"(before={snr_before:.1f}, after={snr_after:.1f})"
    )


def test_cpw_all_zero_and_prime_length() -> None:
    zeros = np.zeros(1009, dtype=np.float64)
    out_z = cepstrum_prewhiten(zeros, backend="python")
    assert np.all(out_z == 0.0)

    rng = np.random.Generator(np.random.PCG64(99))
    prime_sig = rng.normal(0.0, 1.0, size=1009)
    out_p = cepstrum_prewhiten(prime_sig, backend="python")
    assert out_p.size == 1009
    assert np.all(np.isfinite(out_p))


def test_tsa_residual_strips_synchronous_harmonics_preserves_asynchronous() -> None:
    fs = 20_000.0
    speed = generate_speed_profile(
        40_000, fs, profile="linear_ramp", rpm_start=900.0, rpm_end=1500.0
    )
    # Synchronous 1x + 12x gear mesh + asynchronous non-integer 3.5724x component
    sync = 5.0 * np.sin(1.0 * speed.theta_rad) + 3.0 * np.cos(12.0 * speed.theta_rad + 0.4)
    async_comp = 0.5 * np.sin(3.5724 * speed.theta_rad)
    sig = VibrationSignal(samples=sync + async_comp, fs=fs)

    order_sig = computed_order_tracking(sig, speed, samples_per_rev=128, anti_alias=True)
    res_sig = tsa_residual(order_sig, backend="python")
    assert res_sig.samples.size == order_sig.samples.size

    # Synchronous energy should drop dramatically while asynchronous 3.5724x survives
    spec_in = np.abs(rfft(order_sig.samples))
    spec_out = np.abs(rfft(res_sig.samples))
    orders = rfftfreq(order_sig.samples.size, d=1.0 / order_sig.samples_per_rev)

    idx_12 = int(np.argmin(np.abs(orders - 12.0)))
    idx_async = int(np.argmin(np.abs(orders - 3.5724)))
    assert spec_out[idx_12] < 0.02 * spec_in[idx_12]
    assert spec_out[idx_async] > 0.7 * spec_in[idx_async]


def test_tsa_residual_validation() -> None:
    osig = OrderSignal(
        samples=np.ones(100), samples_per_rev=64.0, n_revolutions=100 / 64, theta_start_rad=0.0
    )
    with pytest.raises(ValueError, match="at least 2 complete revolutions"):
        tsa_residual(osig)
