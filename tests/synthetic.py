"""Deterministic planted-truth variable-RPM rotating-machinery signal generator.

Used across all offline CI test layers (M0-M5) so tests never depend on external
dataset downloads and always verify exact analytical ground truth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import fftconvolve

from rotordsp.kinematics import ER16K, bearing_fault_orders
from rotordsp.types import BearingGeometry, SpeedProfile, VibrationSignal

SpeedProfileKind = Literal["linear_ramp", "sinusoidal", "up_down"]
FaultStateKind = Literal["healthy", "BPFO", "BPFI", "BSF", "FTF", "combined"]


@dataclass(frozen=True, slots=True)
class SyntheticBearingCase:
    """Bundle of synthetic vibration signal and exact analytical ground truth."""

    signal: VibrationSignal
    speed: SpeedProfile
    encoder: NDArray[np.float64]
    bearing: BearingGeometry
    fault_state: FaultStateKind
    fault_component: NDArray[np.float64]
    deterministic_component: NDArray[np.float64]
    noise_component: NDArray[np.float64]
    resonance_hz: float


def generate_speed_profile(
    n_samples: int,
    fs: float,
    *,
    profile: SpeedProfileKind = "linear_ramp",
    rpm_start: float = 600.0,
    rpm_end: float = 1800.0,
) -> SpeedProfile:
    """Generate an analytical shaft angle ``theta(t)`` and speed ``rpm(t)``.

    All profiles integrate ``omega(t) = 2 * pi * rpm(t) / 60`` in closed form so
    the phase ground truth has zero numerical integration drift.
    """
    t = np.arange(n_samples, dtype=np.float64) / fs
    T = max(float(n_samples - 1) / fs, 1.0 / fs)
    f0 = rpm_start / 60.0
    f1 = rpm_end / 60.0

    if profile == "linear_ramp":
        slope = (f1 - f0) / T
        freq_hz = f0 + slope * t
        theta = 2.0 * math.pi * (f0 * t + 0.5 * slope * t * t)
    elif profile == "sinusoidal":
        f_mean = 0.5 * (f0 + f1)
        f_amp = 0.5 * (f1 - f0)
        omega_mod = 2.0 * math.pi / T
        freq_hz = f_mean + f_amp * np.sin(omega_mod * t)
        theta = 2.0 * math.pi * (f_mean * t + (f_amp / omega_mod) * (1.0 - np.cos(omega_mod * t)))
    elif profile == "up_down":
        t_mid = 0.5 * T
        slope = (f1 - f0) / t_mid
        freq_hz = np.where(t <= t_mid, f0 + slope * t, f1 - slope * (t - t_mid))
        theta_mid = 2.0 * math.pi * (f0 * t_mid + 0.5 * slope * t_mid * t_mid)
        dt2 = np.maximum(t - t_mid, 0.0)
        theta = np.where(
            t <= t_mid,
            2.0 * math.pi * (f0 * t + 0.5 * slope * t * t),
            theta_mid + 2.0 * math.pi * (f1 * dt2 - 0.5 * slope * dt2 * dt2),
        )
    else:
        raise ValueError(f"Unknown profile {profile!r}.")

    rpm = np.maximum(freq_hz * 60.0, 0.0)
    return SpeedProfile(time_s=t, theta_rad=theta, rpm=rpm, method="synthetic")


def synthesize_encoder(
    theta_rad: NDArray[np.float64],
    *,
    pulses_per_rev: int = 1024,
    waveform: Literal["square", "sine"] = "square",
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Synthesize a clean or noisy incremental encoder pulse train from ``theta_rad``."""
    phase = pulses_per_rev * theta_rad
    if waveform == "square":
        # Rising edge occurs cleanly at phase = 2*pi*k
        sig = np.where(np.sin(phase) >= 0.0, 5.0, 0.0).astype(np.float64)
    elif waveform == "sine":
        sig = (2.5 + 2.5 * np.sin(phase)).astype(np.float64)
    else:
        raise ValueError(f"Unknown encoder waveform {waveform!r}.")

    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.Generator(np.random.PCG64(0))
        sig = sig + gen.normal(0.0, noise_std, size=sig.size)
    return np.ascontiguousarray(sig, dtype=np.float64)


def _synthesize_single_fault_impulses(
    theta_rad: NDArray[np.float64],
    time_s: NDArray[np.float64],
    fs: float,
    fault_mode: Literal["BPFO", "BPFI", "BSF", "FTF"],
    orders: dict[str, float],
    *,
    slip_jitter: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Generate an angle-locked impulse train with physical load-zone modulation."""
    n_samples = theta_rad.size
    impulses = np.zeros(n_samples, dtype=np.float64)

    # Ball defect strikes both inner and outer races once per ball spin -> 2 * BSF
    impact_order = 2.0 * orders["BSF"] if fault_mode == "BSF" else orders[fault_mode]
    delta_theta = (2.0 * math.pi) / impact_order

    theta_start = float(theta_rad[0])
    theta_end = float(theta_rad[-1])
    n_impulses = math.floor((theta_end - theta_start) / delta_theta)
    if n_impulses <= 0:
        return impulses

    # Place nominal impact angles with small stochastic slip jitter (+/- slip_jitter)
    k = np.arange(1, n_impulses + 1, dtype=np.float64)
    if slip_jitter > 0.0:
        jitter = rng.uniform(-slip_jitter, slip_jitter, size=k.size) * delta_theta
    else:
        jitter = np.zeros_like(k)
    impact_thetas = theta_start + k * delta_theta + jitter
    impact_thetas = impact_thetas[(impact_thetas >= theta_start) & (impact_thetas <= theta_end)]

    # Map impact angles to sample indices
    impact_times = np.interp(impact_thetas, theta_rad, time_s)
    sample_idx = np.rint(impact_times * fs).astype(np.int64)
    valid = (sample_idx >= 0) & (sample_idx < n_samples)
    sample_idx = sample_idx[valid]
    impact_thetas = impact_thetas[valid]

    # Physical load-zone amplitude modulation
    if fault_mode == "BPFI":
        # Inner race rotates through radial load zone once per shaft revolution -> +/-1x sidebands
        amp = 0.55 + 0.45 * np.cos(impact_thetas)
    elif fault_mode == "BSF":
        # Rolling element orbits at cage frequency (FTF)
        amp = 0.65 + 0.35 * np.cos(orders["FTF"] * impact_thetas)
    else:
        amp = np.ones_like(impact_thetas)

    np.add.at(impulses, sample_idx, amp)
    return impulses


def generate_bearing_signal(
    *,
    bearing: BearingGeometry = ER16K,
    fault_state: FaultStateKind = "BPFO",
    combined_faults: Sequence[Literal["BPFO", "BPFI", "BSF", "FTF"]] = ("BPFO", "BPFI"),
    duration_s: float = 2.0,
    fs: float = 50_000.0,
    speed_profile: SpeedProfileKind = "linear_ramp",
    rpm_start: float = 900.0,
    rpm_end: float = 1800.0,
    resonance_hz: float = 12_000.0,
    damping_alpha: float = 2200.0,
    slip_jitter: float = 0.008,
    snr_db: float = -6.0,
    shaft_harmonics: Sequence[tuple[float, float]] = ((1.0, 0.4), (2.0, 0.25), (3.0, 0.15)),
    gear_mesh_order: float | None = 18.0,
    gear_mesh_amp: float = 0.35,
    fixed_tones_hz: Sequence[tuple[float, float]] = (),
    pulses_per_rev: int = 1024,
    encoder_noise_std: float = 0.0,
    seed: int = 42,
) -> SyntheticBearingCase:
    """Synthesize a variable-speed bearing vibration signal with planted ground truth.

    Parameters
    ----------
    snr_db:
        Signal-to-noise ratio of the bearing fault resonance component relative to
        additive white Gaussian noise. For ``fault_state="healthy"``, noise has
        RMS = 1.0.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n_samples = round(duration_s * fs)
    speed = generate_speed_profile(
        n_samples, fs, profile=speed_profile, rpm_start=rpm_start, rpm_end=rpm_end
    )
    t = speed.time_s
    theta = speed.theta_rad
    orders = bearing_fault_orders(bearing)

    # 1. Deterministic shaft-order, gear-mesh, and optional fixed-Hz tones
    deterministic = np.zeros(n_samples, dtype=np.float64)
    for order, amp in shaft_harmonics:
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        deterministic += amp * np.sin(order * theta + phase0)
    if gear_mesh_order is not None and gear_mesh_amp > 0.0:
        deterministic += gear_mesh_amp * np.sin(gear_mesh_order * theta)
        deterministic += 0.5 * gear_mesh_amp * np.sin(2.0 * gear_mesh_order * theta + 0.3)
    for freq_hz, amp in fixed_tones_hz:
        deterministic += amp * np.sin(2.0 * math.pi * freq_hz * t)

    # 2. Bearing fault impulse train convolved with damped structural resonance
    active_modes: tuple[Literal["BPFO", "BPFI", "BSF", "FTF"], ...]
    if fault_state == "healthy":
        active_modes = ()
    elif fault_state == "combined":
        active_modes = tuple(combined_faults)
    else:
        active_modes = (fault_state,)

    impulses = np.zeros(n_samples, dtype=np.float64)
    for mode in active_modes:
        impulses += _synthesize_single_fault_impulses(
            theta, t, fs, mode, orders, slip_jitter=slip_jitter, rng=rng
        )

    if active_modes:
        ir_len = max(64, round(0.008 * fs))
        t_ir = np.arange(ir_len, dtype=np.float64) / fs
        ir = np.exp(-damping_alpha * t_ir) * np.sin(2.0 * math.pi * resonance_hz * t_ir)
        fault_component = np.asarray(
            fftconvolve(impulses, ir, mode="full")[:n_samples], dtype=np.float64
        )
        fault_rms = float(np.sqrt(np.mean(fault_component * fault_component)))
        if fault_rms > 0.0:
            fault_component = fault_component / fault_rms
        noise_rms = 10.0 ** (-snr_db / 20.0)
    else:
        fault_component = np.zeros(n_samples, dtype=np.float64)
        noise_rms = 1.0

    noise_component = rng.normal(0.0, noise_rms, size=n_samples).astype(np.float64)
    total = np.ascontiguousarray(
        deterministic + fault_component + noise_component, dtype=np.float64
    )

    encoder = synthesize_encoder(
        theta,
        pulses_per_rev=pulses_per_rev,
        waveform="square",
        noise_std=encoder_noise_std,
        rng=rng,
    )

    return SyntheticBearingCase(
        signal=VibrationSignal(samples=total, fs=fs, unit="g"),
        speed=speed,
        encoder=encoder,
        bearing=bearing,
        fault_state=fault_state,
        fault_component=fault_component,
        deterministic_component=deterministic,
        noise_component=noise_component,
        resonance_hz=resonance_hz,
    )
