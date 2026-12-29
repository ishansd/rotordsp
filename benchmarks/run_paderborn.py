"""Reproducible Paderborn University (KAt) Naturally-Damaged Bearing Benchmark.

Evaluates honest zero-shot precision/recall/F1 on real fatigue-pitted 6203
bearings:
- Healthy: K001-K005
- Outer race (BPFO): KA04, KA15, KA16, KA22, KA30
- Inner race (BPFI): KI04, KI14, KI16, KI18, KI21

Usage:
    python benchmarks/run_paderborn.py [--root PATH] [--rpm 1500] [--backend auto|rust|python]
    python benchmarks/run_paderborn.py --synthetic-smoke
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from rotordsp import SKF_6203, Backend, SpeedProfile, diagnose_bearing
from rotordsp.datasets import DatasetRecord, iter_paderborn_records


def _constant_rpm_profile(n_samples: int, fs: float, rpm_val: float) -> SpeedProfile:
    time_s = np.arange(n_samples, dtype=np.float64) / fs
    omega = 2.0 * math.pi * (rpm_val / 60.0)
    return SpeedProfile(
        time_s=time_s,
        theta_rad=omega * time_s,
        rpm=np.full(n_samples, rpm_val, dtype=np.float64),
        method="synthetic",
    )


def _class_metrics(
    y_true: list[str], y_pred: list[str], classes: tuple[str, ...]
) -> dict[str, tuple[float, float, float]]:
    metrics: dict[str, tuple[float, float, float]] = {}
    for cls in classes:
        tp = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y == cls and p == cls)
        fp = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y != cls and p == cls)
        fn = sum(1 for y, p in zip(y_true, y_pred, strict=True) if y == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        metrics[cls] = (prec, rec, f1)
    return metrics


def _parse_paderborn_rpm(record_id: str, default_rpm: float) -> float:
    """Parse shaft RPM from Paderborn filename (e.g. N15_M07_F10 -> 1500 RPM, N09 -> 900 RPM)."""
    upper = record_id.upper()
    if "N09_" in upper:
        return 900.0
    if "N15_" in upper:
        return 1500.0
    return default_rpm


def evaluate_paderborn(
    records: list[DatasetRecord],
    *,
    default_rpm: float = 1500.0,
    backend: Backend = "auto",
) -> tuple[dict[str, tuple[float, float, float]], float]:
    y_true: list[str] = []
    y_pred: list[str] = []

    for rec in records:
        rpm_val = _parse_paderborn_rpm(rec.record_id, default_rpm)
        speed = _constant_rpm_profile(rec.signal.n_samples, rec.signal.fs, rpm_val)
        report = diagnose_bearing(
            rec.signal,
            bearing=rec.bearing,
            speed=speed,
            samples_per_rev=512,
            use_cpw=True,
            use_kurtogram=True,
            backend=backend,
        )
        y_true.append(rec.label)
        y_pred.append(report.predicted_state)

    classes = ("healthy", "BPFO", "BPFI")
    metrics = _class_metrics(y_true, y_pred, classes)
    macro_f1 = float(np.mean([metrics[c][2] for c in classes]))
    return (metrics, macro_f1)


def _synthetic_smoke_records() -> list[DatasetRecord]:
    from tests.synthetic import FaultStateKind, generate_bearing_signal

    records: list[DatasetRecord] = []
    labels: tuple[FaultStateKind, ...] = ("healthy", "BPFO", "BPFI")
    for idx, lbl in enumerate(labels):
        case = generate_bearing_signal(
            bearing=SKF_6203,
            fault_state=lbl,
            duration_s=1.5,
            fs=64_000.0,
            speed_profile="linear_ramp",
            rpm_start=1500.0,
            rpm_end=1500.0,
            snr_db=-6.0,
            seed=200 + idx,
        )
        records.append(
            DatasetRecord(
                record_id=f"N15_M07_F10_synth_{lbl}",
                signal=case.signal,
                bearing=SKF_6203,
                label=lbl,  # type: ignore[arg-type]
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paderborn KAt bearing benchmark.")
    parser.add_argument(
        "--root", type=str, default=None, help="Path to cached Paderborn directory."
    )
    parser.add_argument("--rpm", type=float, default=1500.0, help="Fallback constant shaft RPM.")
    parser.add_argument(
        "--max-per-bearing", type=int, default=5, help="Max files per bearing code."
    )
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "rust", "python"])
    parser.add_argument("--synthetic-smoke", action="store_true")
    args = parser.parse_args()

    records = (
        _synthetic_smoke_records()
        if args.synthetic_smoke
        else iter_paderborn_records(root=args.root, max_files_per_bearing=args.max_per_bearing)
    )
    metrics, macro_f1 = evaluate_paderborn(records, default_rpm=args.rpm, backend=args.backend)

    print("| Class | Precision | Recall | F1 |")
    print("| --- | ---: | ---: | ---: |")
    for cls, (prec, rec, f1) in metrics.items():
        print(f"| {cls} | {prec:.3f} | {rec:.3f} | {f1:.3f} |")
    print(f"\n**Macro-F1 ({len(records)} recordings):** `{macro_f1:.3f}`")


if __name__ == "__main__":
    main()
