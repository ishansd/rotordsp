"""Unit tests for rotordsp.kinematics, rotordsp.types, and synthetic generator."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from rotordsp import (
    BEARING_CATALOG,
    ER16K,
    N205,
    SKF_6203,
    SKF_6205_2RS,
    BearingGeometry,
    FaultDiagnosisReport,
    FaultScore,
    OrderSignal,
    SpeedProfile,
    VibrationSignal,
    bearing_fault_orders,
    gear_mesh_order,
)
from tests.synthetic import generate_bearing_signal, generate_speed_profile


def test_er16k_fault_orders_match_spec() -> None:
    """Layer 2 quantitative gate: ER16K preset calculation."""
    orders = bearing_fault_orders(ER16K)
    assert orders["BPFO"] == pytest.approx(3.5724, abs=1e-3)
    assert orders["BPFI"] == pytest.approx(5.4276, abs=1e-3)
    assert orders["BSF"] == pytest.approx(2.3225, abs=1e-3)
    assert orders["FTF"] == pytest.approx(0.3969, abs=1e-3)
    # Conservation identity: BPFO + BPFI == N_b
    assert orders["BPFO"] + orders["BPFI"] == pytest.approx(float(ER16K.n_balls), abs=1e-12)


@pytest.mark.parametrize("geom", [ER16K, SKF_6205_2RS, SKF_6203, N205])
def test_catalog_presets_physical_identities(geom: BearingGeometry) -> None:
    assert geom.name in BEARING_CATALOG
    orders = bearing_fault_orders(geom)
    assert orders["BPFO"] + orders["BPFI"] == pytest.approx(float(geom.n_balls), abs=1e-12)
    assert orders["BPFO"] == pytest.approx(geom.n_balls * orders["FTF"], abs=1e-12)
    assert 0.0 < orders["FTF"] < 0.5
    assert orders["BPFI"] > orders["BPFO"] > 0.0
    assert orders["BSF"] > 0.0


def test_contact_angle_effect_on_fault_orders() -> None:
    zero_deg = BearingGeometry(
        "test0", n_balls=10, ball_diameter_mm=8.0, pitch_diameter_mm=40.0, contact_angle_deg=0.0
    )
    angled = BearingGeometry(
        "test30", n_balls=10, ball_diameter_mm=8.0, pitch_diameter_mm=40.0, contact_angle_deg=30.0
    )
    o0 = bearing_fault_orders(zero_deg)
    o30 = bearing_fault_orders(angled)
    # Increasing contact angle reduces (d/D)*cos(phi), raising FTF and BPFO and lowering BPFI
    assert o30["FTF"] > o0["FTF"]
    assert o30["BPFO"] > o0["BPFO"]
    assert o30["BPFI"] < o0["BPFI"]


def test_gear_mesh_order_validation() -> None:
    assert gear_mesh_order(24) == 24.0
    with pytest.raises(ValueError):
        gear_mesh_order(0)
    with pytest.raises(ValueError):
        gear_mesh_order(-5)


def test_data_model_validation_guards() -> None:
    # VibrationSignal guards
    with pytest.raises(ValueError, match="at least 64"):
        VibrationSignal(samples=np.zeros(32), fs=1000.0)
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros(128)
        bad[10] = np.nan
        VibrationSignal(samples=bad, fs=1000.0)
    with pytest.raises(ValueError, match="fs"):
        VibrationSignal(samples=np.zeros(128), fs=0.0)

    # BearingGeometry guards
    with pytest.raises(ValueError, match="pitch_diameter_mm"):
        BearingGeometry("bad", n_balls=8, ball_diameter_mm=10.0, pitch_diameter_mm=10.0)
    with pytest.raises(ValueError, match="contact_angle_deg"):
        BearingGeometry(
            "bad", n_balls=8, ball_diameter_mm=5.0, pitch_diameter_mm=30.0, contact_angle_deg=90.0
        )

    # SpeedProfile monotonicity guard
    t = np.linspace(0.0, 1.0, 100)
    theta = np.linspace(0.0, 10.0, 100)
    theta_bad = theta.copy()
    theta_bad[50] -= 1.0
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        SpeedProfile(time_s=t, theta_rad=theta_bad, rpm=np.full(100, 600.0), method="synthetic")

    # OrderSignal validation & immutability
    osig = OrderSignal(
        samples=np.ones(64), samples_per_rev=32.0, n_revolutions=2.0, theta_start_rad=0.0
    )
    assert osig.samples.dtype == np.float64
    assert osig.samples.flags.c_contiguous

    # FaultDiagnosisReport JSON serialization
    score = FaultScore("BPFO", 3.5724, 3.57, 12.5, 1.0, 3, True)
    report = FaultDiagnosisReport(
        predicted_state="BPFO",
        scores={"BPFO": score},
        kurtogram_center=12000.0,
        kurtogram_bw=3125.0,
        max_kurtosis=8.2,
        mean_rpm=1350.0,
        rpm_range=(900.0, 1800.0),
    )
    serialized = json.dumps(report.to_dict())
    parsed = json.loads(serialized)
    assert parsed["predicted_state"] == "BPFO"
    assert parsed["scores"]["BPFO"]["is_detected"] is True


@pytest.mark.parametrize("profile", ["linear_ramp", "sinusoidal", "up_down"])
def test_synthetic_speed_profiles_are_consistent(profile: str) -> None:
    sp = generate_speed_profile(10_000, 10_000.0, profile=profile, rpm_start=600.0, rpm_end=1800.0)  # type: ignore[arg-type]
    # Numerical derivative of theta should match 2*pi*rpm/60
    omega_num = np.gradient(sp.theta_rad, sp.time_s)
    omega_exact = 2.0 * math.pi * sp.rpm / 60.0
    assert np.allclose(omega_num[10:-10], omega_exact[10:-10], rtol=1e-3, atol=1e-2)


def test_synthetic_bearing_signal_is_deterministic() -> None:
    c1 = generate_bearing_signal(fault_state="BPFO", duration_s=0.5, fs=20_000.0, seed=123)
    c2 = generate_bearing_signal(fault_state="BPFO", duration_s=0.5, fs=20_000.0, seed=123)
    assert np.array_equal(c1.signal.samples, c2.signal.samples)
    assert np.array_equal(c1.encoder, c2.encoder)
    assert c1.signal.n_samples == 10_000
