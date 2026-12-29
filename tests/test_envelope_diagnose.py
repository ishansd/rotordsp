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


def test_m2_diagnose_bearing_5class_macro_f1_at_minus_6db_snr() -> None:
    """Layer 2 gate: 5-class synthetic suite (Healthy/BPFO/BPFI/BSF/Combined) at -6 dB -> F1=1.0."""
    classes: tuple[FaultStateKind, ...] = ("healthy", "BPFO", "BPFI", "BSF", "combined")
    predictions: list[str] = []

    for idx, state in enumerate(classes):
        case = generate_bearing_signal(
            bearing=ER16K,
            fault_state=state,
            combined_faults=("BPFO", "BPFI"),
            duration_s=2.0,
            fs=50_000.0,
            speed_profile="linear_ramp",
            rpm_start=900.0,
            rpm_end=1800.0,
            resonance_hz=12_000.0,
            damping_alpha=2200.0,
            slip_jitter=0.008,
            snr_db=-6.0,
            gear_mesh_order=18.0,
            gear_mesh_amp=0.5,
            seed=42 + idx,
        )
        report = diagnose_bearing(
            case.signal,
            bearing=ER16K,
            speed=case.speed,
            samples_per_rev=512,
            use_cpw=True,
            use_kurtogram=True,
            kurtogram_max_level=6,
            backend="python",
        )
        predictions.append(report.predicted_state)
        summary = {
            k: (round(v.snr_db, 2), v.harmonic_hits, v.is_detected)
            for k, v in report.scores.items()
        }
        assert report.predicted_state == state, (
            f"State {state!r} misclassified as {report.predicted_state!r} "
            f"(kg_fc={report.kurtogram_center:.1f}, kg_bw={report.kurtogram_bw:.1f}, "
            f"max_k={report.max_kurtosis:.2f}). Scores: {summary}"
        )

    # Compute exact 5-class macro-F1
    f1_scores: list[float] = []
    for cls in classes:
        tp = sum(1 for y, p in zip(classes, predictions, strict=True) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(classes, predictions, strict=True) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(classes, predictions, strict=True) if y == cls and p != cls)
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1_scores.append(f1)
    macro_f1 = float(np.mean(f1_scores))
    assert macro_f1 == 1.0


def test_m3_diagnose_bearing_tacholess_end_to_end() -> None:
    """Verify end-to-end tacholess bearing diagnosis without an encoder SpeedProfile."""
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=3.0,
        fs=50_000.0,
        speed_profile="linear_ramp",
        rpm_start=900.0,
        rpm_end=1500.0,
        resonance_hz=12_000.0,
        slip_jitter=0.008,
        snr_db=-3.0,
        shaft_harmonics=((1.0, 1.5), (2.0, 0.5)),
        gear_mesh_order=18.0,
        gear_mesh_amp=0.5,
        seed=77,
    )
    report = diagnose_bearing(
        case.signal,
        bearing=ER16K,
        speed=None,
        rpm_bounds=(700.0, 1800.0),
        samples_per_rev=512,
        use_cpw=True,
        use_kurtogram=True,
        backend="python",
    )
    assert report.predicted_state == "BPFO"
    assert report.mean_rpm == pytest.approx(1200.0, rel=0.05)


def test_diagnose_bearing_max_freq_hz_rejects_out_of_band_emi_spikes() -> None:
    """Verify max_freq_hz band-limiting rejects out-of-band EMI spikes on oversampled DAQs."""
    case = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=1.0,
        fs=100_000.0,
        speed_profile="linear_ramp",
        rpm_start=900.0,
        rpm_end=1500.0,
        resonance_hz=8_000.0,
        slip_jitter=0.008,
        snr_db=-3.0,
        seed=91,
    )
    # Inject isolated 45 kHz out-of-band EMI burst that would hijack an unrestricted Kurtogram
    samples = case.signal.samples.copy()
    t = case.signal.time_s
    burst_env = np.exp(-0.5 * ((t - 0.5) / 0.0005) ** 2)
    samples += 40.0 * burst_env * np.cos(2.0 * np.pi * 45_000.0 * t)
    sig = type(case.signal)(samples=samples, fs=case.signal.fs, unit=case.signal.unit)

    report = diagnose_bearing(
        sig,
        bearing=ER16K,
        speed=case.speed,
        max_freq_hz=20_000.0,
        backend="auto",
    )
    assert report.predicted_state == "BPFO"
    assert report.kurtogram_center < 20_000.0
