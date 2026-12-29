"""Strict numerical parity tests: Rust Tier 2 backend vs. Python Tier 1 reference."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rotordsp import (
    ER16K,
    VibrationSignal,
    cepstrum_prewhiten,
    computed_order_tracking,
    diagnose_bearing,
    extract_kurtogram_band,
    fast_kurtogram,
    has_rust_backend,
    speed_tacholess,
    tsa_residual,
    vold_kalman_filter,
)
from tests.synthetic import generate_bearing_signal, generate_speed_profile

pytestmark = pytest.mark.skipif(
    not has_rust_backend(),
    reason="Rust extension rotordsp._rotordsp_rs is not built",
)

RTOL = 1e-5
ATOL = 1e-7


@pytest.mark.parametrize("method", ["cubic", "pchip", "sinc"])
def test_parity_cot(method: str) -> None:
    fs = 20_000.0
    n_samples = 20_000
    speed = generate_speed_profile(
        n_samples, fs, profile="linear_ramp", rpm_start=600.0, rpm_end=1800.0
    )
    rng = np.random.Generator(np.random.PCG64(42))
    x = np.cos(3.0 * speed.theta_rad) + 0.1 * rng.normal(0.0, 1.0, size=n_samples)
    sig = VibrationSignal(samples=x, fs=fs)

    py_out = computed_order_tracking(
        sig,
        speed,
        samples_per_rev=128,
        method=method,
        anti_alias=True,
        backend="python",  # type: ignore[arg-type]
    )
    rs_out = computed_order_tracking(
        sig,
        speed,
        samples_per_rev=128,
        method=method,
        anti_alias=True,
        backend="rust",  # type: ignore[arg-type]
    )
    assert rs_out.samples.shape == py_out.samples.shape
    assert np.allclose(rs_out.samples, py_out.samples, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("n_samples", [4096, 5003, 50_000])
def test_parity_cpw(n_samples: int) -> None:
    rng = np.random.Generator(np.random.PCG64(17))
    x = rng.normal(0.0, 1.0, size=n_samples) + 3.0 * np.sin(
        2.0 * math.pi * 0.07 * np.arange(n_samples)
    )
    py_out = cepstrum_prewhiten(x, backend="python")
    rs_out = cepstrum_prewhiten(x, backend="rust")
    assert np.allclose(rs_out, py_out, rtol=RTOL, atol=ATOL)


def test_parity_tsa_residual() -> None:
    fs = 20_000.0
    speed = generate_speed_profile(30_000, fs, rpm_start=900.0, rpm_end=1500.0)
    rng = np.random.Generator(np.random.PCG64(31))
    x = 2.0 * np.sin(speed.theta_rad) + rng.normal(0.0, 0.5, size=30_000)
    order_sig = computed_order_tracking(
        VibrationSignal(samples=x, fs=fs), speed, samples_per_rev=128, backend="python"
    )
    py_res = tsa_residual(order_sig, backend="python")
    rs_res = tsa_residual(order_sig, backend="rust")
    assert np.allclose(rs_res.samples, py_res.samples, rtol=RTOL, atol=ATOL)


def test_parity_fast_kurtogram_and_band_extraction() -> None:
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=1.0,
        fs=50_000.0,
        rpm_start=900.0,
        rpm_end=1800.0,
        resonance_hz=12_000.0,
        snr_db=-6.0,
        seed=42,
    )
    x = case.signal.samples
    py_kg = fast_kurtogram(x, fs=case.signal.fs, max_level=6, filter_length=16, backend="python")
    rs_kg = fast_kurtogram(x, fs=case.signal.fs, max_level=6, filter_length=16, backend="rust")

    assert np.allclose(rs_kg.levels, py_kg.levels, rtol=RTOL, atol=ATOL)
    assert np.allclose(rs_kg.kurtosis_map, py_kg.kurtosis_map, rtol=RTOL, atol=ATOL, equal_nan=True)
    assert rs_kg.best_level == pytest.approx(py_kg.best_level, abs=1e-9)
    assert rs_kg.best_center_freq == pytest.approx(py_kg.best_center_freq, rel=RTOL, abs=ATOL)
    assert rs_kg.best_bandwidth == pytest.approx(py_kg.best_bandwidth, rel=RTOL, abs=ATOL)
    assert rs_kg.max_kurtosis == pytest.approx(py_kg.max_kurtosis, rel=RTOL, abs=ATOL)
    assert np.allclose(rs_kg.node_analytic, py_kg.node_analytic, rtol=RTOL, atol=ATOL)
    assert np.allclose(rs_kg.filtered_analytic, py_kg.filtered_analytic, rtol=RTOL, atol=ATOL)

    # Direct extract_kurtogram_band check
    py_band = extract_kurtogram_band(
        x, fs=50_000.0, center_freq=12_000.0, bandwidth=3125.0, backend="python"
    )
    rs_band = extract_kurtogram_band(
        x, fs=50_000.0, center_freq=12_000.0, bandwidth=3125.0, backend="rust"
    )
    assert np.allclose(rs_band, py_band, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("filter_poles", [1, 2, 3])
def test_parity_vold_kalman(filter_poles: int) -> None:
    fs = 4_000.0
    n_samples = 4_000
    speed = generate_speed_profile(
        n_samples, fs, profile="linear_ramp", rpm_start=1800.0, rpm_end=4200.0
    )
    t = speed.time_s
    theta = speed.theta_rad
    x = 1.5 * np.cos(2.0 * theta + 0.25) + 2.0 * np.cos(2.0 * math.pi * 100.0 * t + 0.7)
    sig = VibrationSignal(samples=x, fs=fs)

    py_res = vold_kalman_filter(
        sig,
        speed,
        orders=[2.0],
        bandwidth_hz=2.5,
        filter_poles=filter_poles,  # type: ignore[arg-type]
        backend="python",
        fixed_freqs_hz=(100.0,),
    )
    rs_res = vold_kalman_filter(
        sig,
        speed,
        orders=[2.0],
        bandwidth_hz=2.5,
        filter_poles=filter_poles,  # type: ignore[arg-type]
        backend="rust",
        fixed_freqs_hz=(100.0,),
    )
    assert np.allclose(rs_res.complex_envelopes, py_res.complex_envelopes, rtol=RTOL, atol=ATOL)
    assert np.allclose(rs_res.reconstructed, py_res.reconstructed, rtol=RTOL, atol=ATOL)
    assert np.allclose(rs_res.residual, py_res.residual, rtol=RTOL, atol=ATOL)


def test_parity_tacholess_viterbi() -> None:
    fs = 10_000.0
    n_samples = 20_000
    rng = np.random.Generator(np.random.PCG64(55))
    truth = generate_speed_profile(
        n_samples, fs, profile="sinusoidal", rpm_start=900.0, rpm_end=1800.0
    )
    x = (
        np.sin(truth.theta_rad)
        + 0.7 * np.sin(2.0 * truth.theta_rad)
        + rng.normal(0.0, 0.7, n_samples)
    )
    sig = VibrationSignal(samples=x, fs=fs)

    py_sp = speed_tacholess(sig, rpm_bounds=(700.0, 2100.0), backend="python")
    rs_sp = speed_tacholess(sig, rpm_bounds=(700.0, 2100.0), backend="rust")
    assert np.allclose(rs_sp.rpm, py_sp.rpm, rtol=RTOL, atol=ATOL)
    assert np.allclose(rs_sp.theta_rad, py_sp.theta_rad, rtol=RTOL, atol=ATOL)


def test_parity_end_to_end_diagnose_bearing() -> None:
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFI",
        duration_s=1.0,
        fs=50_000.0,
        rpm_start=900.0,
        rpm_end=1800.0,
        snr_db=-6.0,
        seed=42,
    )
    py_rep = diagnose_bearing(case.signal, ER16K, speed=case.speed, backend="python")
    rs_rep = diagnose_bearing(case.signal, ER16K, speed=case.speed, backend="rust")
    assert rs_rep.predicted_state == py_rep.predicted_state == "BPFI"
    for mode in ("BPFO", "BPFI", "BSF", "FTF"):
        assert rs_rep.scores[mode].snr_db == pytest.approx(
            py_rep.scores[mode].snr_db, rel=1e-4, abs=1e-4
        )
