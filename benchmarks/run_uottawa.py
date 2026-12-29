"""Reproducible uOttawa Time-Varying Speed Bearing Benchmark (DOI: 10.17632/v43hmbwxpm.2).

Evaluates:
1. Encoder-assisted zero-shot Macro-F1 across Healthy, Inner (BPFI), and Outer (BPFO)
   faults across all 4 speed profiles (increasing, decreasing, up-down, down-up).
   Target: Macro-F1 >= 0.90.
2. Tacholess Viterbi IAS median RPM RMSE vs. 1024-CPR encoder ground truth.
   Target: Median RPM RMSE < 2.5%.

Usage:
    python benchmarks/run_uottawa.py [--root PATH] [--backend auto|rust|python]
    python benchmarks/run_uottawa.py --synthetic-smoke   # Offline CI smoke run
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Iterable

import numpy as np

from rotordsp import (
    ER16K,
    Backend,
    diagnose_bearing,
    speed_from_encoder,
    speed_tacholess,
)
from rotordsp.datasets import DatasetRecord, stream_uottawa_records


def _macro_f1(y_true: list[str], y_pred: list[str], classes: tuple[str, ...]) -> float:
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp) / denom if denom > 0 else 0.0)
    return float(np.mean(f1s))


def evaluate_records(
    records: Iterable[DatasetRecord],
    *,
    backend: Backend = "auto",
    max_freq_hz: float | None = 20_000.0,
    slip_tolerance: float = 0.075,
    snr_threshold_db: float = 13.0,
) -> tuple[float, float, list[tuple[str, str, str, str, float, float]]]:
    y_true: list[str] = []
    y_pred: list[str] = []
    tacho_rmses: list[float] = []
    rows: list[tuple[str, str, str, str, float, float]] = []

    for rec in records:
        t0 = time.perf_counter()
        if rec.encoder is not None and rec.pulses_per_rev is not None:
            enc_speed = speed_from_encoder(
                rec.encoder, fs=rec.signal.fs, pulses_per_rev=rec.pulses_per_rev
            )
        else:
            enc_speed = speed_tacholess(rec.signal, rpm_bounds=(500.0, 2400.0), backend=backend)

        report = diagnose_bearing(
            rec.signal,
            bearing=rec.bearing,
            speed=enc_speed,
            samples_per_rev=512,
            use_cpw=True,
            use_kurtogram=True,
            slip_tolerance=slip_tolerance,
            snr_threshold_db=snr_threshold_db,
            max_freq_hz=max_freq_hz,
            backend=backend,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Evaluate tacholess IAS accuracy vs encoder ground truth
        rpm_lo = max(200.0, float(np.min(enc_speed.rpm)) * 0.75)
        rpm_hi = float(np.max(enc_speed.rpm)) * 1.25
        tacho_speed = speed_tacholess(
            rec.signal, rpm_bounds=(rpm_lo, rpm_hi), harmonic_order=1.0, backend=backend
        )
        margin = max(1, round(0.05 * enc_speed.rpm.size))
        ref_rpm = enc_speed.rpm[margin:-margin]
        est_rpm = tacho_speed.rpm[margin:-margin]
        rel_rmse = float(np.sqrt(np.mean(((est_rpm - ref_rpm) / np.maximum(ref_rpm, 1.0)) ** 2)))
        tacho_rmses.append(rel_rmse)

        y_true.append(rec.label)
        y_pred.append(report.predicted_state)
        rows.append(
            (
                rec.record_id,
                rec.speed_regime,
                rec.label,
                report.predicted_state,
                rel_rmse * 100.0,
                elapsed_ms,
            )
        )

    macro_f1 = _macro_f1(y_true, y_pred, ("healthy", "BPFO", "BPFI"))
    med_rmse_pct = float(statistics.median(tacho_rmses)) * 100.0 if tacho_rmses else 0.0
    return (macro_f1, med_rmse_pct, rows)


def _synthetic_smoke_records() -> list[DatasetRecord]:
    from tests.synthetic import FaultStateKind, SpeedProfileKind, generate_bearing_signal

    records: list[DatasetRecord] = []
    regimes: tuple[SpeedProfileKind, ...] = ("linear_ramp", "up_down")
    labels: tuple[FaultStateKind, ...] = ("healthy", "BPFO", "BPFI")
    for idx, (lbl, reg) in enumerate((la, rg) for la in labels for rg in regimes):
        case = generate_bearing_signal(
            bearing=ER16K,
            fault_state=lbl,
            duration_s=1.5,
            fs=50_000.0,
            speed_profile=reg,
            rpm_start=900.0,
            rpm_end=1500.0,
            snr_db=-3.0,
            shaft_harmonics=((1.0, 1.5), (2.0, 0.5)),
            pulses_per_rev=256,
            seed=100 + idx,
        )
        records.append(
            DatasetRecord(
                record_id=f"synth-{lbl}-{reg}",
                signal=case.signal,
                bearing=ER16K,
                label=lbl,  # type: ignore[arg-type]
                encoder=case.encoder,
                pulses_per_rev=256,
                speed_regime=reg,
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run uOttawa variable-speed bearing benchmark.")
    parser.add_argument(
        "--root", type=str, default=None, help="Path to cached uOttawa .mat directory."
    )
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "rust", "python"])
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline synthetic dry-run verifying the evaluation pipeline.",
    )
    args = parser.parse_args()

    records: Iterable[DatasetRecord] = (
        _synthetic_smoke_records()
        if args.synthetic_smoke
        else stream_uottawa_records(root=args.root, include_ball_and_combined=False)
    )
    macro_f1, med_rmse_pct, rows = evaluate_records(records, backend=args.backend)

    print("| Record | Regime | Ground Truth | Predicted | Tacholess RMSE (%) | Latency (ms) |")
    print("| --- | --- | --- | --- | ---: | ---: |")
    for rec_id, reg, gt, pred, rmse_pct, ms in rows:
        print(f"| {rec_id} | {reg} | {gt} | {pred} | {rmse_pct:.2f} | {ms:.1f} |")
    print(
        f"\n**Summary ({len(rows)} files):** Macro-F1 = `{macro_f1:.3f}` | "
        f"Median Tacholess RMSE = `{med_rmse_pct:.2f}%`"
    )


if __name__ == "__main__":
    main()
