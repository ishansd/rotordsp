"""Layer 2 quantitative tests for rotordsp.order (Computed Order Tracking)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.fft import rfft, rfftfreq

from rotordsp.order import computed_order_tracking, rpm_order_map
from rotordsp.types import VibrationSignal
from tests.synthetic import generate_speed_profile


@pytest.mark.parametrize("method", ["cubic", "pchip", "sinc"])
def test_cot_variable_rpm_3rd_order_sinusoid(method: str) -> None:
    """Layer 2 gate: Order-3 peak FWHM < 2 bins; peak-to-sidelobe ratio > 25 dB."""
    fs = 20_000.0
    duration_s = 2.0
    n_samples = round(duration_s * fs)
    spr = 128

    speed = generate_speed_profile(
        n_samples, fs, profile="linear_ramp", rpm_start=600.0, rpm_end=1800.0
    )
    # Pure 3rd-order variable-frequency sinusoid (smears wildly in time-domain FFT)
    x = np.cos(3.0 * speed.theta_rad)
    sig = VibrationSignal(samples=x, fs=fs)

    order_sig = computed_order_tracking(
        sig,
        speed,
        samples_per_rev=spr,
        method=method,
        anti_alias=True,
        backend="python",  # type: ignore[arg-type]
    )
    assert order_sig.samples_per_rev == float(spr)
    assert order_sig.n_revolutions > 35.0

    # Windowed order spectrum
    n_ord = order_sig.samples.size
    win = np.hanning(n_ord)
    spec = np.abs(rfft(order_sig.samples * win))
    orders = rfftfreq(n_ord, d=1.0 / order_sig.samples_per_rev)

    peak_idx = int(np.argmax(spec))
    peak_order = float(orders[peak_idx])
    peak_val = float(spec[peak_idx])
    assert peak_order == pytest.approx(3.0, abs=0.03)

    # Full-width at half-maximum (FWHM) in bins
    half_max = 0.5 * peak_val
    above = np.flatnonzero(spec >= half_max)
    fwhm_bins = int(above[-1] - above[0]) if above.size > 1 else 0
    assert fwhm_bins <= 2, f"Expected FWHM <= 2 bins for {method}, got {fwhm_bins}"

    # Peak-to-sidelobe ratio excluding +/- 4 bins around main lobe
    sidelobe_mask = np.ones(spec.size, dtype=bool)
    sidelobe_mask[max(0, peak_idx - 4) : min(spec.size, peak_idx + 5)] = False
    max_sidelobe = float(np.max(spec[sidelobe_mask]))
    pslr_db = 20.0 * np.log10((peak_val + 1e-30) / (max_sidelobe + 1e-30))
    assert pslr_db > 25.0, f"Expected PSLR > 25 dB for {method}, got {pslr_db:.2f} dB"


def test_cot_validation_guards() -> None:
    fs = 10_000.0
    speed = generate_speed_profile(10_000, fs, rpm_start=600.0, rpm_end=1200.0)
    sig = VibrationSignal(samples=np.zeros(10_000), fs=fs)

    with pytest.raises(ValueError, match="samples_per_rev"):
        computed_order_tracking(sig, speed, samples_per_rev=1)
    with pytest.raises(ValueError, match="method"):
        computed_order_tracking(sig, speed, method="nearest")  # type: ignore[arg-type]


def test_rpm_order_map_tracks_constant_orders() -> None:
    """M3 gate: rpm_order_map cleanly resolves shaft orders across an RPM sweep."""
    fs = 10_000.0
    n_samples = round(3.0 * fs)
    speed = generate_speed_profile(
        n_samples, fs, profile="linear_ramp", rpm_start=600.0, rpm_end=1800.0
    )
    x = 2.0 * np.cos(2.0 * speed.theta_rad) + 1.2 * np.cos(5.0 * speed.theta_rad + 0.3)
    sig = VibrationSignal(samples=x, fs=fs)

    rpm_axis, order_axis, amp_map = rpm_order_map(sig, speed, max_order=10.0, order_resolution=0.1)
    assert rpm_axis.ndim == 1 and rpm_axis.size >= 5
    assert order_axis.ndim == 1 and float(order_axis[-1]) == pytest.approx(10.0, abs=0.1)
    assert amp_map.shape == (rpm_axis.size, order_axis.size)
    assert float(rpm_axis[-1]) > float(rpm_axis[0])

    # Every RPM frame should peak at order 2.0 with ~2.0 amplitude, and have strong 5.0 peak
    mean_spec = np.mean(amp_map, axis=0)
    idx_2 = int(np.argmin(np.abs(order_axis - 2.0)))
    idx_5 = int(np.argmin(np.abs(order_axis - 5.0)))
    assert int(np.argmax(mean_spec)) == idx_2
    assert float(mean_spec[idx_2]) == pytest.approx(2.0, rel=0.15)
    assert float(mean_spec[idx_5]) == pytest.approx(1.2, rel=0.15)
