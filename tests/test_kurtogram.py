"""Layer 2 quantitative tests for rotordsp.kurtogram (Antoni 1/3-Binary Fast Kurtogram)."""

from __future__ import annotations

import numpy as np
import pytest

from rotordsp.kinematics import ER16K
from rotordsp.kurtogram import extract_kurtogram_band, fast_kurtogram
from tests.synthetic import generate_bearing_signal


def test_kurtogram_levels_match_antoni_1_3_binary_sequence() -> None:
    rng = np.random.Generator(np.random.PCG64(10))
    x = rng.normal(0.0, 1.0, size=65_536)
    res = fast_kurtogram(x, fs=1.0, max_level=6, filter_length=16, backend="python")
    expected_levels = np.array([0.0, 1.0, 1.6, 2.0, 2.6, 3.0, 3.6, 4.0, 4.6, 5.0, 5.6, 6.0])
    assert np.allclose(res.levels, expected_levels, atol=1e-9)
    assert res.kurtosis_map.shape == (expected_levels.size, 64)
    assert res.filtered_analytic.size == x.size
    assert res.node_analytic.size > 0
    assert res.node_analytic.size <= x.size


@pytest.mark.parametrize("seed", [42, 101, 2026])
def test_kurtogram_white_gaussian_noise_has_low_kurtosis(seed: int) -> None:
    """Layer 2 gate: White Gaussian noise (N=65536) -> max_kurtosis < 0.35 across all levels."""
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.normal(0.0, 1.0, size=65_536)
    res = fast_kurtogram(x, fs=50_000.0, max_level=6, filter_length=16, backend="python")
    assert res.max_kurtosis < 0.35, (
        f"Expected Gaussian max_kurtosis < 0.35 (seed={seed}), got {res.max_kurtosis:.4f} "
        f"at level={res.best_level}, fc={res.best_center_freq:.1f} Hz"
    )


def test_kurtogram_locks_onto_12khz_resonance_at_minus_6db_snr() -> None:
    """Layer 2 gate: Planted 12 kHz damped impulses in -6 dB noise (fs=50 kHz)."""
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=2.0,
        fs=50_000.0,
        speed_profile="linear_ramp",
        rpm_start=900.0,
        rpm_end=1800.0,
        resonance_hz=12_000.0,
        damping_alpha=2200.0,
        slip_jitter=0.008,
        snr_db=-6.0,
        shaft_harmonics=(),
        gear_mesh_order=None,
        seed=42,
    )
    res = fast_kurtogram(
        case.signal.samples,
        fs=case.signal.fs,
        max_level=6,
        filter_length=16,
        backend="python",
    )
    assert abs(res.best_center_freq - 12_000.0) <= res.best_bandwidth, (
        f"Expected best_center_freq within +/- bw ({res.best_bandwidth:.1f} Hz) of 12000 Hz, "
        f"got {res.best_center_freq:.1f} Hz (level={res.best_level}, K={res.max_kurtosis:.2f})"
    )
    assert res.max_kurtosis > 3.0, f"Expected max_kurtosis > 3.0, got {res.max_kurtosis:.3f}"
    assert res.filtered_analytic.size == case.signal.n_samples


def test_extract_kurtogram_band_zero_phase_and_amplitude() -> None:
    """Verify extract_kurtogram_band preserves target tone amplitude and rejects out-of-band."""
    fs = 20_000.0
    n = 4096
    t = np.arange(n, dtype=np.float64) / fs
    in_band = 2.0 * np.cos(2.0 * np.pi * 4000.0 * t)
    out_band = 5.0 * np.cos(2.0 * np.pi * 8000.0 * t)
    z = extract_kurtogram_band(in_band + out_band, fs=fs, center_freq=4000.0, bandwidth=1500.0)
    assert z.shape == (n,)
    assert z.dtype == np.complex128
    # Away from filter edges, |z| should match in-band amplitude 2.0 and real part aligns zero-phase
    mid = slice(256, n - 256)
    assert np.mean(np.abs(z[mid])) == pytest.approx(2.0, rel=0.03)
    assert np.allclose(z[mid].real, in_band[mid], atol=0.1)


def test_kurtogram_validation_guards() -> None:
    with pytest.raises(ValueError, match="at least 64"):
        fast_kurtogram(np.zeros(32), fs=1000.0)
    with pytest.raises(ValueError, match="max_level"):
        fast_kurtogram(np.zeros(128), fs=1000.0, max_level=-1)
    with pytest.raises(ValueError, match="center_freq"):
        extract_kurtogram_band(np.zeros(128), fs=1000.0, center_freq=600.0, bandwidth=100.0)
