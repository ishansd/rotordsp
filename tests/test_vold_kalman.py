"""Layer 2 quantitative tests for rotordsp.vold_kalman (2nd-gen multi-order VKF)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rotordsp.order import computed_order_tracking
from rotordsp.types import VibrationSignal
from rotordsp.vold_kalman import vold_kalman_filter
from tests.synthetic import generate_speed_profile


@pytest.mark.parametrize("filter_poles", [1, 2, 3])
def test_vkf_crossing_order2_and_fixed_100hz_tone(filter_poles: int) -> None:
    """Layer 2 gate: Crossing 2x shaft order & fixed 100 Hz tone -> RMS < 3%, residual > 25 dB."""
    fs = 4_000.0
    duration_s = 2.0
    n_samples = round(duration_s * fs)

    # Shaft ramps 1800 -> 4200 RPM (30 -> 70 Hz), so 2x crosses 100 Hz at t=1.0s
    speed = generate_speed_profile(
        n_samples, fs, profile="linear_ramp", rpm_start=1800.0, rpm_end=4200.0
    )
    t = speed.time_s
    theta = speed.theta_rad

    # Smoothly varying amplitude on order 2 + strong crossing fixed 100 Hz electrical interference
    true_amp_2 = 1.5 + 0.3 * np.sin(2.0 * math.pi * 0.4 * t)
    true_order2 = true_amp_2 * np.cos(2.0 * theta + 0.25)
    fixed_100hz = 2.0 * np.cos(2.0 * math.pi * 100.0 * t + 0.7)
    sig = VibrationSignal(samples=true_order2 + fixed_100hz, fs=fs)

    res = vold_kalman_filter(
        sig,
        speed,
        orders=[2.0],
        bandwidth_hz=2.5,
        filter_poles=filter_poles,  # type: ignore[arg-type]
        backend="python",
        fixed_freqs_hz=(100.0,),
    )
    assert res.orders == (2.0,)
    assert res.complex_envelopes.shape == (1, n_samples)
    assert res.reconstructed.shape == (1, n_samples)
    assert res.residual.shape == (n_samples,)

    # Check extracted order-2 envelope RMS error away from endpoints (< 3%)
    margin = round(0.10 * n_samples)
    est_amp_2 = 2.0 * np.abs(res.complex_envelopes[0, margin:-margin])
    ref_amp_2 = true_amp_2[margin:-margin]
    rel_rms_err = float(
        np.sqrt(np.mean((est_amp_2 - ref_amp_2) ** 2)) / np.sqrt(np.mean(ref_amp_2**2))
    )
    assert rel_rms_err < 0.03, (
        f"Expected order-2 envelope RMS error < 3% for p={filter_poles}, "
        f"got {rel_rms_err * 100:.3f}%"
    )

    # Check residual suppresses order-2 energy by > 25 dB while leaving fixed 100 Hz intact
    # Compare remaining order-2 component (residual - fixed_100hz) vs true_order2 in order domain
    ord_in = computed_order_tracking(
        VibrationSignal(samples=true_order2, fs=fs), speed, samples_per_rev=64, anti_alias=True
    )
    ord_rem = computed_order_tracking(
        VibrationSignal(samples=res.residual - fixed_100hz, fs=fs),
        speed,
        samples_per_rev=64,
        anti_alias=True,
    )
    n_ord = ord_in.samples.size
    win = np.hanning(n_ord)
    spec_in = np.abs(np.fft.rfft(ord_in.samples * win))
    spec_rem = np.abs(np.fft.rfft(ord_rem.samples * win))
    orders_ax = np.fft.rfftfreq(n_ord, d=1.0 / ord_in.samples_per_rev)
    idx_2 = int(np.argmin(np.abs(orders_ax - 2.0)))
    peak_in = float(np.max(spec_in[idx_2 - 2 : idx_2 + 3]))
    peak_rem = float(np.max(spec_rem[idx_2 - 2 : idx_2 + 3]))
    suppression_db = 20.0 * math.log10((peak_in + 1e-30) / (peak_rem + 1e-30))
    assert suppression_db > 25.0, (
        f"Expected order-2 suppression > 25 dB for p={filter_poles}, got {suppression_db:.2f} dB"
    )
    # Also verify residual matches fixed_100hz cleanly away from endpoints
    res_err = float(
        np.sqrt(np.mean((res.residual[margin:-margin] - fixed_100hz[margin:-margin]) ** 2))
        / np.sqrt(np.mean(fixed_100hz[margin:-margin] ** 2))
    )
    assert res_err < 0.03


def test_vkf_simultaneous_multi_order_extraction() -> None:
    """Verify simultaneous extraction of [1.0, 2.0, 3.0] orders with accurate residual."""
    fs = 4_000.0
    n_samples = round(1.5 * fs)
    speed = generate_speed_profile(
        n_samples, fs, profile="up_down", rpm_start=900.0, rpm_end=2400.0
    )
    theta = speed.theta_rad
    x1 = 1.0 * np.cos(1.0 * theta + 0.1)
    x2 = 2.0 * np.cos(2.0 * theta - 0.4)
    x3 = 0.8 * np.cos(3.0 * theta + 1.2)
    sig = VibrationSignal(samples=x1 + x2 + x3, fs=fs)

    res = vold_kalman_filter(
        sig, speed, orders=[1.0, 2.0, 3.0], bandwidth_hz=[2.0, 3.0, 3.0], filter_poles=2
    )
    margin = round(0.10 * n_samples)
    assert np.sqrt(np.mean((res.reconstructed[0, margin:-margin] - x1[margin:-margin]) ** 2)) < 0.03
    assert np.sqrt(np.mean((res.reconstructed[1, margin:-margin] - x2[margin:-margin]) ** 2)) < 0.05
    assert np.sqrt(np.mean((res.reconstructed[2, margin:-margin] - x3[margin:-margin]) ** 2)) < 0.03
    assert np.sqrt(np.mean(res.residual[margin:-margin] ** 2)) < 0.06


def test_vkf_validation_guards() -> None:
    speed = generate_speed_profile(512, 2_000.0, rpm_start=600.0, rpm_end=1200.0)
    sig = VibrationSignal(samples=np.zeros(512), fs=2_000.0)
    with pytest.raises(ValueError, match="non-empty"):
        vold_kalman_filter(sig, speed, orders=[])
    with pytest.raises(ValueError, match="filter_poles"):
        vold_kalman_filter(sig, speed, orders=[1.0], filter_poles=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bandwidth_hz"):
        vold_kalman_filter(sig, speed, orders=[1.0, 2.0], bandwidth_hz=[1.0, 2.0, 3.0])
