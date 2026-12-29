"""End-to-end physics-first bearing fault diagnostics and kinematic comb scoring."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import hilbert

from rotordsp._backend import Backend
from rotordsp.envelope import _rfft_amplitude_spectrum
from rotordsp.kinematics import bearing_fault_orders
from rotordsp.kurtogram import fast_kurtogram
from rotordsp.order import computed_order_tracking
from rotordsp.speed import speed_tacholess
from rotordsp.types import (
    BearingGeometry,
    EnvelopeSpectrum,
    FaultDiagnosisReport,
    FaultScore,
    SpeedProfile,
    VibrationSignal,
)
from rotordsp.whitening import cepstrum_prewhiten

__all__ = ["diagnose_bearing"]

FaultMode = Literal["BPFO", "BPFI", "BSF", "FTF"]
PredictedState = Literal["healthy", "BPFO", "BPFI", "BSF", "FTF", "combined"]


def _local_median_floor(
    amp: NDArray[np.float64],
    idx: int,
    w_bg: int,
    w_guard: int,
) -> float:
    """Compute robust local median noise floor excluding a guard band around ``idx``."""
    n = amp.size
    lo_left = max(2, idx - w_bg)
    hi_left = max(lo_left, idx - w_guard)
    lo_right = min(n, idx + w_guard + 1)
    hi_right = min(n, idx + w_bg + 1)

    left = amp[lo_left:hi_left]
    right = amp[lo_right:hi_right]
    if left.size == 0 and right.size == 0:
        return float(np.median(amp[2:])) if n > 2 else float(np.median(amp))
    if left.size == 0:
        return float(np.median(right))
    if right.size == 0:
        return float(np.median(left))
    return float(np.median(np.concatenate((left, right))))


def _precompute_local_median_floors(
    amp: NDArray[np.float64],
    w_bg: int,
    w_guard: int,
) -> NDArray[np.float64]:
    """Vectorized local median noise floor excluding +/- ``w_guard`` around each bin."""
    n = amp.size
    floors = np.empty(n, dtype=np.float64)
    # Interior region where full symmetric window [i-w_bg, i-w_guard) U (i+w_guard, i+w_bg] fits
    start_vec = max(2 + w_bg, w_bg)
    stop_vec = n - w_bg
    if stop_vec > start_vec:
        win_len = 2 * w_bg + 1
        views = np.lib.stride_tricks.sliding_window_view(amp, win_len)
        # Window centered at index i starts at i - w_bg
        interior = views[start_vec - w_bg : stop_vec - w_bg]
        left_part = interior[:, : w_bg - w_guard]
        right_part = interior[:, w_bg + w_guard + 1 :]
        ring = np.concatenate((left_part, right_part), axis=1)
        floors[start_vec:stop_vec] = np.median(ring, axis=1)
        for i in range(start_vec):
            floors[i] = _local_median_floor(amp, i, w_bg, w_guard)
        for i in range(stop_vec, n):
            floors[i] = _local_median_floor(amp, i, w_bg, w_guard)
    else:
        for i in range(n):
            floors[i] = _local_median_floor(amp, i, w_bg, w_guard)
    return floors


def _bin_snr_db(
    axis: NDArray[np.float64],
    amp: NDArray[np.float64],
    floors: NDArray[np.float64],
    target_order: float,
    *,
    tol_bins: int = 1,
) -> tuple[float, float]:
    """Return (snr_db, peak_order) at ``target_order`` allowing +/- ``tol_bins``."""
    d_ord = float(axis[1] - axis[0])
    center = round(target_order / d_ord)
    lo = max(2, center - tol_bins)
    hi = min(amp.size - 1, center + tol_bins)
    if lo > hi or center < 2 or center >= amp.size:
        return (-100.0, target_order)

    window = amp[lo : hi + 1]
    rel_idx = int(np.argmax(window))
    peak_idx = lo + rel_idx
    peak_val = float(amp[peak_idx])
    floor = float(floors[peak_idx])
    snr_db = 20.0 * math.log10((peak_val + 1e-30) / (floor + 1e-30))
    return (snr_db, float(axis[peak_idx]))


def _score_fault_comb(
    spectrum: EnvelopeSpectrum,
    floors: NDArray[np.float64],
    fault_type: FaultMode,
    target_order: float,
    *,
    slip_tolerance: float,
    snr_threshold_db: float,
    n_harmonics: int = 3,
) -> FaultScore:
    """Score a bearing fault via slip-consistent harmonic comb SNR."""
    axis = spectrum.axis
    amp = spectrum.amplitude
    d_ord = float(axis[1] - axis[0])

    f_lo = target_order * (1.0 - slip_tolerance)
    f_hi = target_order * (1.0 + slip_tolerance)
    idx_lo = max(2, math.floor(f_lo / d_ord))
    idx_hi = min(amp.size - 1, math.ceil(f_hi / d_ord))

    if idx_lo > idx_hi:
        return FaultScore(
            fault_type=fault_type,
            theoretical_order=target_order,
            detected_order=target_order,
            snr_db=0.0,
            sideband_snr_db=0.0,
            harmonic_hits=0,
            is_detected=False,
        )

    best_comb_snr = -1e9
    best_f1 = target_order
    best_harm_snrs: list[float] = []

    # Search candidate fundamental slip bins and evaluate coherent comb h = 1..n_harmonics
    for cand_idx in range(idx_lo, idx_hi + 1):
        cand_f1 = float(axis[cand_idx])
        harm_snrs: list[float] = []
        for h in range(1, n_harmonics + 1):
            target_h = h * cand_f1
            if target_h >= float(axis[-1]) - 0.5 * d_ord:
                break
            tol = 0 if h == 1 else 1
            snr_h, _ = _bin_snr_db(axis, amp, floors, target_h, tol_bins=tol)
            harm_snrs.append(snr_h)

        if not harm_snrs:
            continue

        # Coherent comb score: mean SNR across harmonics (rejects single-bin Rayleigh noise)
        comb_snr = float(np.mean(harm_snrs))
        if comb_snr > best_comb_snr:
            best_comb_snr = comb_snr
            best_f1 = cand_f1
            best_harm_snrs = harm_snrs

    if not best_harm_snrs:
        best_comb_snr = 0.0
        snr_h1 = 0.0
    else:
        snr_h1 = best_harm_snrs[0]

    # Count individual harmonics clearly above the noise threshold
    harmonic_hits = sum(1 for s in best_harm_snrs if s >= snr_threshold_db)

    # Sideband check at +/- 1.0 shaft order around fundamental & 2nd harmonic (BPFI diagnostic)
    sb_snrs: list[float] = []
    for h in (1, 2):
        for sign in (-1.0, 1.0):
            sb_order = h * best_f1 + sign * 1.0
            if 0.25 < sb_order < float(axis[-1]) - 0.5 * d_ord:
                s_db, _ = _bin_snr_db(axis, amp, floors, sb_order, tol_bins=1)
                sb_snrs.append(s_db)
    sideband_snr_db = float(np.mean(sb_snrs)) if sb_snrs else 0.0

    # Require the fundamental (h=1) AND coherent comb SNR above threshold.
    # Requiring h=1 prevents harmonic cross-talk (e.g. 3*BPFO colliding with 2*BPFI).
    is_detected = (
        (snr_h1 >= snr_threshold_db)
        and (best_comb_snr >= snr_threshold_db)
        and (harmonic_hits >= 1)
    )

    return FaultScore(
        fault_type=fault_type,
        theoretical_order=target_order,
        detected_order=best_f1,
        snr_db=best_comb_snr,
        sideband_snr_db=sideband_snr_db,
        harmonic_hits=harmonic_hits,
        is_detected=is_detected,
    )


def diagnose_bearing(
    signal: VibrationSignal,
    bearing: BearingGeometry,
    speed: SpeedProfile | None = None,
    rpm_bounds: tuple[float, float] | None = None,
    samples_per_rev: int = 512,
    use_cpw: bool = True,
    use_kurtogram: bool = True,
    kurtogram_max_level: int = 6,
    slip_tolerance: float = 0.025,
    snr_threshold_db: float = 6.0,
    backend: Backend = "auto",
) -> FaultDiagnosisReport:
    """Run the end-to-end physics-first Envelope-Then-COT bearing diagnostic pipeline.

    Default pipeline (Section 5.7):
    1. Resolve shaft ``SpeedProfile`` (provided or tacholess via ``rpm_bounds``).
    2. Optional Cepstrum Pre-Whitening (CPW) in the time domain.
    3. Optional Antoni 1/3-binary Fast Kurtogram optimal bandpass analytic
       envelope (else full-band Hilbert analytic signal).
    4. Compute time-domain squared envelope ``|z(t)|^2`` and COT-resample into
       the uniform shaft-angle domain (Envelope-Then-COT).
    5. Compute order-domain SES and score ``BPFO``, ``BPFI`` (±1x sidebands),
       ``2 * BSF``, and ``FTF`` via slip-consistent harmonic comb SNR.
    """
    if speed is None:
        if rpm_bounds is None:
            raise ValueError("Either 'speed' or 'rpm_bounds' must be provided.")
        speed = speed_tacholess(signal, rpm_bounds=rpm_bounds, backend=backend)

    if not (0.0 < slip_tolerance < 0.25):
        raise ValueError(f"slip_tolerance must be in (0, 0.25), got {slip_tolerance}.")
    if not math.isfinite(snr_threshold_db) or snr_threshold_db <= 0.0:
        raise ValueError(f"snr_threshold_db must be finite and > 0, got {snr_threshold_db}.")

    # Step A: Pre-whitening in the time domain
    x_work = cepstrum_prewhiten(signal.samples, backend=backend) if use_cpw else signal.samples

    # Step B: Optimal resonance band selection via Fast Kurtogram or full-band Hilbert
    if use_kurtogram:
        kg = fast_kurtogram(
            x_work,
            fs=signal.fs,
            max_level=kurtogram_max_level,
            backend=backend,
        )
        z_t = kg.filtered_analytic
        kg_center = kg.best_center_freq
        kg_bw = kg.best_bandwidth
        max_kurt = kg.max_kurtosis
    else:
        z_t = np.asarray(hilbert(x_work), dtype=np.complex128)
        kg_center = 0.25 * signal.fs
        kg_bw = 0.5 * signal.fs
        env_pow = z_t.real * z_t.real + z_t.imag * z_t.imag
        mean_p = float(np.mean(env_pow))
        max_kurt = float(np.mean(env_pow * env_pow) / (mean_p * mean_p + 1e-30) - 2.0)

    # Step C: Time-domain squared envelope |z(t)|^2
    env_t = np.ascontiguousarray(z_t.real * z_t.real + z_t.imag * z_t.imag, dtype=np.float64)

    # Step D: Envelope-Then-COT resampling into uniform shaft angle domain.
    # Because |z(t)|^2 is already band-limited to kg_bw, only run the Butterworth
    # anti-alias filter when kg_bw exceeds the minimum angular Nyquist frequency.
    f_min_hz = float(np.min(speed.rpm)) / 60.0
    need_aa = not (use_kurtogram and f_min_hz > 0.0 and kg_bw <= 0.45 * samples_per_rev * f_min_hz)
    env_order = computed_order_tracking(
        VibrationSignal(samples=env_t, fs=signal.fs, unit=signal.unit),
        speed,
        samples_per_rev=samples_per_rev,
        method="cubic",
        anti_alias=need_aa,
        backend=backend,
    )

    # Step E: Order-domain Squared Envelope Spectrum
    orders = bearing_fault_orders(bearing)
    scored_targets: dict[FaultMode, float] = {
        "BPFO": orders["BPFO"],
        "BPFI": orders["BPFI"],
        # Single ball spall impacts both races per spin -> 2 * BSF
        "BSF": 2.0 * orders["BSF"],
        "FTF": orders["FTF"],
    }
    max_needed_order = max(scored_targets.values()) * 3.5 + 4.0
    ses = _rfft_amplitude_spectrum(
        env_order.samples,
        env_order.samples_per_rev,
        domain="order",
        max_axis=min(max_needed_order, 0.5 * env_order.samples_per_rev),
    )

    # Score all 4 kinematic bearing fault modes using one vectorized local-median floor pass
    d_ord = float(ses.axis[1] - ses.axis[0])
    w_bg = max(8, round(0.8 / d_ord))
    w_guard = max(2, round(0.08 / d_ord))
    floors = _precompute_local_median_floors(ses.amplitude, w_bg, w_guard)

    scores: dict[str, FaultScore] = {}
    detected_modes: list[FaultMode] = []
    for mode, target_ord in scored_targets.items():
        score = _score_fault_comb(
            ses,
            floors,
            mode,
            target_ord,
            slip_tolerance=slip_tolerance,
            snr_threshold_db=snr_threshold_db,
        )
        scores[mode] = score
        if score.is_detected:
            detected_modes.append(mode)

    # Classify overall state with two physical modulation guardrails:
    # 1. A rolling-element (BSF) defect orbits with the cage and naturally produces a
    #    subordinate FTF modulation peak; ignore FTF when BSF is > 6 dB stronger.
    # 2. An inner-race (BPFI) defect produces symmetric +/-1x shaft sidebands; on some
    #    bearings (e.g. SKF 6203 where BPFI-1 = 3.946 ~= 2*BSF = 3.993) a BPFI sideband
    #    overlaps another mode's fundamental. Suppress a subordinate mode (> 6 dB weaker
    #    than BPFI) whose detected order sits on BPFI +/- 1x.
    effective_modes = list(detected_modes)
    if (
        "BSF" in effective_modes
        and "FTF" in effective_modes
        and scores["FTF"].snr_db < scores["BSF"].snr_db - 6.0
    ):
        effective_modes.remove("FTF")

    if "BPFI" in effective_modes:
        bpfi_score = scores["BPFI"]
        bpfi_sidebands = (
            bpfi_score.detected_order - 2.0,
            bpfi_score.detected_order - 1.0,
            bpfi_score.detected_order + 1.0,
            bpfi_score.detected_order + 2.0,
        )
        for other in list(effective_modes):
            if other == "BPFI":
                continue
            other_score = scores[other]
            near_sb = any(
                abs(other_score.detected_order - sb) <= slip_tolerance * max(abs(sb), 1.0)
                for sb in bpfi_sidebands
                if sb > 0.0
            )
            if near_sb and other_score.snr_db < bpfi_score.snr_db - 6.0:
                effective_modes.remove(other)

    if len(effective_modes) == 0:
        predicted_state: PredictedState = "healthy"
    elif len(effective_modes) == 1:
        predicted_state = effective_modes[0]
    else:
        predicted_state = "combined"

    mean_rpm = float(np.mean(speed.rpm))
    rpm_range = (float(np.min(speed.rpm)), float(np.max(speed.rpm)))

    return FaultDiagnosisReport(
        predicted_state=predicted_state,
        scores=scores,
        kurtogram_center=kg_center,
        kurtogram_bw=kg_bw,
        max_kurtosis=max_kurt,
        mean_rpm=mean_rpm,
        rpm_range=rpm_range,
    )
