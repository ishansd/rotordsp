"""Layer 2 tests for rotordsp.envelope and rotordsp.diagnose."""

from __future__ import annotations

import numpy as np
import pytest

from rotordsp.diagnose import diagnose_bearing
from rotordsp.envelope import squared_envelope_spectrum
from rotordsp.kinematics import ER16K
from tests.synthetic import FaultStateKind, generate_bearing_signal


def test_squared_envelope_spectrum_real_and_complex() -> None:
    fs = 10_000.0
    t = np.arange(10_000, dtype=np.float64) / fs
    # 2000 Hz carrier modulated at 40 Hz
    x = (1.0 + 0.8 * np.cos(2.0 * np.pi * 40.0 * t)) * np.cos(2.0 * np.pi * 2000.0 * t)
    ses = squared_envelope_spectrum(x, fs, domain="frequency", max_axis=200.0)
    assert ses.domain == "frequency"
    assert float(ses.axis[-1]) <= 200.0
    # Strongest non-DC peak should be at 40 Hz
    peak_idx = 1 + int(np.argmax(ses.amplitude[1:]))
    assert float(ses.axis[peak_idx]) == pytest.approx(40.0, abs=1.5)


@pytest.mark.parametrize("fault_state", ["healthy", "BPFO", "BPFI", "BSF", "combined"])
def test_m1_diagnose_bearing_variable_rpm_without_kurtogram(fault_state: FaultStateKind) -> None:
    """M1 gate: Clean variable-RPM diagnosis on synthetic BPFO/BPFI/BSF/Healthy (no Kurtogram)."""
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state=fault_state,
        duration_s=2.0,
        fs=50_000.0,
        speed_profile="linear_ramp",
        rpm_start=900.0,
        rpm_end=1800.0,
        resonance_hz=12_000.0,
        slip_jitter=0.008,
        snr_db=3.0,  # M1 without Kurtogram; M2 drops to -6 dB with Kurtogram!
        gear_mesh_order=18.0,
        gear_mesh_amp=0.5,
        seed=42,
    )

    report = diagnose_bearing(
        case.signal,
        bearing=ER16K,
        speed=case.speed,
        samples_per_rev=512,
        use_cpw=True,
        use_kurtogram=False,
        backend="python",
    )

    summary = {
        k: (round(v.snr_db, 2), v.harmonic_hits, v.is_detected) for k, v in report.scores.items()
    }
    assert report.predicted_state == fault_state, (
        f"Expected {fault_state}, got {report.predicted_state}. Scores: {summary}"
    )
    assert report.rpm_range[0] == pytest.approx(900.0, rel=0.01)
    assert report.rpm_range[1] == pytest.approx(1800.0, rel=0.01)
    if fault_state == "BPFI":
        # BPFI has load-zone modulation -> strong +/- 1x sidebands
        assert report.scores["BPFI"].sideband_snr_db > 4.0
