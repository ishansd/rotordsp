"""End-to-end physics-first bearing fault diagnostics and kinematic comb scoring."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.signal import decimate, hilbert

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

    # Bearing fault orders are asynchronous with shaft rotation. When a wide
    # slip_tolerance window stretches near an integer shaft order k (while the
    # theoretical fault order itself is clearly non-integer), skip bins right on
    # integer k so synchronous shaft harmonics (k, 2k, 3k) cannot masquerade as
    # a bearing fault comb.
    int_guard = max(0.04, 2.0 * d_ord)

    # Search candidate fundamental slip bins and evaluate coherent comb h = 1..n_harmonics
    for cand_idx in range(idx_lo, idx_hi + 1):
        cand_f1 = float(axis[cand_idx])
        nearest_int = round(cand_f1)
        if (
            nearest_int >= 1
            and abs(cand_f1 - nearest_int) <= int_guard
            and abs(target_order - nearest_int) > 0.08
        ):
            continue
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


def _decimate_to_max_freq(
    samples: NDArray[np.float64],
    fs: float,
    speed: SpeedProfile,
    max_freq_hz: float,
) -> tuple[NDArray[np.float64], float, SpeedProfile]:
    """Anti-alias decimate signal and sample-aligned speed profile to ``max_freq_hz``."""
    total_q = math.floor(fs / (2.0 * max_freq_hz))
    if total_q < 2 or samples.size // total_q < 64:
        return (samples, fs, speed)

    x_work = samples
    fs_work = fs
    time_s = speed.time_s
    theta_rad = speed.theta_rad
    rpm = speed.rpm

    remaining = total_q
    while remaining >= 2:
        # Factor into stages <= 10 for numerical stability of 8th-order IIR decimation
        stage = 10
        while stage > 2 and remaining % stage != 0:
            stage -= 1
        if remaining % stage != 0:
            stage = min(10, remaining)
        if x_work.size // stage < 64:
            break
        x_work = np.ascontiguousarray(
            decimate(x_work, stage, ftype="iir", zero_phase=True), dtype=np.float64
        )
        fs_work /= float(stage)
        n_dec = x_work.size
        time_s = time_s[::stage][:n_dec]
        theta_rad = theta_rad[::stage][:n_dec]
        rpm = rpm[::stage][:n_dec]
        if remaining % stage == 0:
            remaining //= stage
        else:
            break

    speed_work = SpeedProfile(
        time_s=time_s,
        theta_rad=theta_rad,
        rpm=rpm,
        method=speed.method,
    )
    return (x_work, fs_work, speed_work)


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
    max_freq_hz: float | None = None,
    backend: Backend = "auto",
) -> FaultDiagnosisReport:
    """Run the end-to-end physics-first Envelope-Then-COT bearing diagnostic pipeline.

    Default pipeline (Section 5.7):
    1. Resolve shaft ``SpeedProfile`` (provided or tacholess via ``rpm_bounds``).
    2. Optional anti-aliased band-limiting to the sensor's usable mechanical
       bandwidth ``max_freq_hz`` (prevents dead high-frequency EMI bands from
       hijacking the Kurtogram on oversampled DAQs).
    3. Optional Cepstrum Pre-Whitening (CPW) in the time domain.
    4. Optional Antoni 1/3-binary Fast Kurtogram optimal bandpass analytic
       envelope (else full-band Hilbert analytic signal).
    5. Compute time-domain squared envelope ``|z(t)|^2`` and COT-resample into
       the uniform shaft-angle domain (Envelope-Then-COT).
    6. Compute order-domain SES and score ``BPFO``, ``BPFI`` (±1x sidebands),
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
    if max_freq_hz is not None and (not math.isfinite(max_freq_hz) or max_freq_hz <= 0.0):
        raise ValueError(f"max_freq_hz must be finite and > 0, got {max_freq_hz}.")

    samples_in = signal.samples
    fs_in = signal.fs
    speed_in = speed
    if max_freq_hz is not None:
        samples_in, fs_in, speed_in = _decimate_to_max_freq(
            samples_in, fs_in, speed_in, max_freq_hz
        )

    # Step A: Pre-whitening in the time domain
    x_work = cepstrum_prewhiten(samples_in, backend=backend) if use_cpw else samples_in

    # Step B: Optimal resonance band selection via Fast Kurtogram or full-band Hilbert
    if use_kurtogram:
        kg = fast_kurtogram(
            x_work,
            fs=fs_in,
            max_level=kurtogram_max_level,
            backend=backend,
        )
        z_t = kg.filtered_analytic
        kg_center = kg.best_center_freq
        kg_bw = kg.best_bandwidth
        max_kurt = kg.max_kurtosis
    else:
        z_t = np.asarray(hilbert(x_work), dtype=np.complex128)
        kg_center = 0.25 * fs_in
        kg_bw = 0.5 * fs_in
        env_pow = z_t.real * z_t.real + z_t.imag * z_t.imag
        mean_p = float(np.mean(env_pow))
        max_kurt = float(np.mean(env_pow * env_pow) / (mean_p * mean_p + 1e-30) - 2.0)

    # Step C: Time-domain squared envelope |z(t)|^2
    env_t = np.ascontiguousarray(z_t.real * z_t.real + z_t.imag * z_t.imag, dtype=np.float64)

    # Step D: Envelope-Then-COT resampling into uniform shaft angle domain.
    # Because |z(t)|^2 is already band-limited to kg_bw, only run the Butterworth
    # anti-alias filter when kg_bw exceeds the minimum angular Nyquist frequency.
    f_min_hz = float(np.min(speed_in.rpm)) / 60.0
    need_aa = not (use_kurtogram and f_min_hz > 0.0 and kg_bw <= 0.45 * samples_per_rev * f_min_hz)
    env_order = computed_order_tracking(
        VibrationSignal(samples=env_t, fs=fs_in, unit=signal.unit),
        speed_in,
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
    # 1. Any primary race/ball defect (BPFO, BPFI, BSF) routinely excites a
    #    subordinate cage modulation peak at FTF (Randall & Antoni 2011). When a
    #    primary fault is stronger than FTF, treat FTF as modulation rather than
    #    an independent second fault.
    # 2. Load-zone / shaft-misalignment modulation of a dominant race/ball fault
    #    produces exact shaft-order sidebands at m * f_dom +/- k (m in {1, 2},
    #    k in {1, 2}). When a subordinate mode (> 3 dB weaker than the dominant
    #    mode) locks onto one of those exact sidebands (within max(0.05, 3*d_ord)),
    #    suppress the sideband alias rather than mislabeling as "combined".
    effective_modes = list(detected_modes)
    primary_modes: list[FaultMode] = [m for m in effective_modes if m in ("BPFO", "BPFI", "BSF")]
    if primary_modes and "FTF" in effective_modes:
        max_primary_snr = max(scores[m].snr_db for m in primary_modes)
        if scores["FTF"].snr_db < max_primary_snr:
            effective_modes.remove("FTF")

    primary_modes = [m for m in effective_modes if m in ("BPFO", "BPFI", "BSF")]
    if len(primary_modes) >= 2:
        dom_mode = max(primary_modes, key=lambda m: scores[m].snr_db)
        dom_score = scores[dom_mode]
        sb_tol = max(0.05, 3.0 * d_ord)
        dom_sidebands = tuple(
            m * dom_score.detected_order + k
            for m in (1.0, 2.0)
            for k in (-2.0, -1.0, 1.0, 2.0)
            if m * dom_score.detected_order + k > 0.0
        )
        for other in list(primary_modes):
            if other == dom_mode:
                continue
            other_score = scores[other]
            near_sb = any(abs(other_score.detected_order - sb) <= sb_tol for sb in dom_sidebands)
            if near_sb and other_score.snr_db < dom_score.snr_db - 3.0:
                effective_modes.remove(other)

    if len(effective_modes) == 0:
        predicted_state: PredictedState = "healthy"
    elif len(effective_modes) == 1:
        predicted_state = effective_modes[0]
    else:
        predicted_state = "combined"

    mean_rpm = float(np.mean(speed_in.rpm))
    rpm_range = (float(np.min(speed_in.rpm)), float(np.max(speed_in.rpm)))

    return FaultDiagnosisReport(
        predicted_state=predicted_state,
        scores=scores,
        kurtogram_center=kg_center,
        kurtogram_bw=kg_bw,
        max_kurtosis=max_kurt,
        mean_rpm=mean_rpm,
        rpm_range=rpm_range,
    )
