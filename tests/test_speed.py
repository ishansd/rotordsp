"""Layer 2 quantitative tests for rotordsp.speed (Encoder IAS in M1; Tacholess in M3)."""

from __future__ import annotations

import numpy as np
import pytest

from rotordsp.speed import speed_from_encoder
from tests.synthetic import generate_speed_profile, synthesize_encoder


def test_encoder_ias_ramp_with_10pct_noise() -> None:
    """Layer 2 gate: 600->1800 RPM ramp + 10% noise -> RPM RMSE < 0.2%, phase < 0.01 rad."""
    fs = 200_000.0
    duration_s = 2.0
    n_samples = round(duration_s * fs)
    ppr = 1024
    rng = np.random.Generator(np.random.PCG64(42))

    truth = generate_speed_profile(
        n_samples, fs, profile="linear_ramp", rpm_start=600.0, rpm_end=1800.0
    )
    # 5V square wave + 10% of swing Gaussian noise (std = 0.5V)
    encoder = synthesize_encoder(
        truth.theta_rad,
        pulses_per_rev=ppr,
        waveform="square",
        noise_std=0.5,
        rng=rng,
    )

    est = speed_from_encoder(encoder, fs=fs, pulses_per_rev=ppr, smoothing_s=0.05)
    assert est.method == "encoder"
    assert est.time_s.size == n_samples

    # Exclude 2% edge boundary where Savitzky-Golay touches endpoints
    margin = round(0.05 * fs)
    rpm_err = est.rpm[margin:-margin] - truth.rpm[margin:-margin]
    rel_rmse = float(np.sqrt(np.mean((rpm_err / truth.rpm[margin:-margin]) ** 2)))
    assert rel_rmse < 0.002, f"Expected RPM rel RMSE < 0.2%, got {rel_rmse * 100:.4f}%"

    # Phase error (relative to initial edge alignment offset, or absolute!)
    phase_err = np.abs(est.theta_rad[margin:-margin] - truth.theta_rad[margin:-margin])
    max_phase_err = float(np.max(phase_err))
    assert max_phase_err < 0.01, f"Expected phase error < 0.01 rad, got {max_phase_err:.5f} rad"


def test_encoder_ias_sine_waveform_up_down() -> None:
    """Verify multi-sample sine encoder edges on up-down speed sweep."""
    fs = 100_000.0
    n_samples = round(1.5 * fs)
    ppr = 256
    rng = np.random.Generator(np.random.PCG64(7))

    truth = generate_speed_profile(
        n_samples, fs, profile="up_down", rpm_start=900.0, rpm_end=2100.0
    )
    encoder = synthesize_encoder(
        truth.theta_rad,
        pulses_per_rev=ppr,
        waveform="sine",
        noise_std=0.1,
        rng=rng,
    )

    est = speed_from_encoder(encoder, fs=fs, pulses_per_rev=ppr, smoothing_s=0.03)
    margin = round(0.04 * fs)
    rel_rmse = float(
        np.sqrt(
            np.mean(
                ((est.rpm[margin:-margin] - truth.rpm[margin:-margin]) / truth.rpm[margin:-margin])
                ** 2
            )
        )
    )
    assert rel_rmse < 0.005


def test_encoder_ias_validation_guards() -> None:
    with pytest.raises(ValueError, match="swing"):
        speed_from_encoder(np.ones(1000), fs=10_000.0)
    with pytest.raises(ValueError, match="pulses_per_rev"):
        speed_from_encoder(np.sin(np.linspace(0, 100, 1000)), fs=10_000.0, pulses_per_rev=0)
    with pytest.raises(ValueError, match="finite"):
        bad = np.sin(np.linspace(0, 100, 1000))
        bad[5] = np.nan
        speed_from_encoder(bad, fs=10_000.0)
