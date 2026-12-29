"""Reproducible Python vs. Rust latency and memory benchmark for rotordsp.

Measures:
1. 1-second 50 kHz edge window (50,000 samples) — governing M4/M5 target:
   - End-to-end diagnose_bearing in Rust < 25 ms on single-core CPU
   - Rust speedup >= 10x over pure Python on Fast Kurtogram + VKF
2. 10-second 200 kHz uOttawa window (2,000,000 samples) — < 400 ms stretch target.
"""

from __future__ import annotations

import statistics
import time
import tracemalloc
from collections.abc import Callable

import numpy as np

from rotordsp import (
    ER16K,
    VibrationSignal,
    cepstrum_prewhiten,
    computed_order_tracking,
    diagnose_bearing,
    fast_kurtogram,
    has_rust_backend,
    vold_kalman_filter,
)
from tests.synthetic import generate_bearing_signal, generate_speed_profile


def _time_ms(fn: Callable[[], object], *, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples_ms))


def _peak_mb(fn: Callable[[], object]) -> float:
    tracemalloc.start()
    fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(peak_bytes) / (1024.0 * 1024.0)


def run_benchmark() -> None:
    if not has_rust_backend():
        raise RuntimeError("Rust backend not built; run `maturin develop --release` first.")

    # 1. Edge window: 1 s @ 50 kHz (50,000 samples)
    edge = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=1.0,
        fs=50_000.0,
        rpm_start=900.0,
        rpm_end=1800.0,
        snr_db=-6.0,
        seed=42,
    )

    # VKF crossing-order benchmark (20,000 samples, 2 simultaneous orders, p=2)
    vkf_n = 20_000
    vkf_fs = 10_000.0
    vkf_speed = generate_speed_profile(
        vkf_n, vkf_fs, profile="linear_ramp", rpm_start=1800.0, rpm_end=4200.0
    )
    vkf_x = 1.5 * np.cos(2.0 * vkf_speed.theta_rad) + 2.0 * np.cos(
        2.0 * np.pi * 100.0 * vkf_speed.time_s
    )
    vkf_sig = VibrationSignal(samples=vkf_x, fs=vkf_fs)

    rows: list[tuple[str, float, float, float]] = []

    for label, py_fn, rs_fn in [
        (
            "CPW (50k samples)",
            lambda: cepstrum_prewhiten(edge.signal.samples, backend="python"),
            lambda: cepstrum_prewhiten(edge.signal.samples, backend="rust"),
        ),
        (
            "COT cubic (50k -> 512 spr)",
            lambda: computed_order_tracking(
                edge.signal, edge.speed, samples_per_rev=512, backend="python"
            ),
            lambda: computed_order_tracking(
                edge.signal, edge.speed, samples_per_rev=512, backend="rust"
            ),
        ),
        (
            "Fast Kurtogram (50k, L=6)",
            lambda: fast_kurtogram(edge.signal.samples, fs=50_000.0, max_level=6, backend="python"),
            lambda: fast_kurtogram(edge.signal.samples, fs=50_000.0, max_level=6, backend="rust"),
        ),
        (
            "VKF 2-order coupled (20k, p=2)",
            lambda: vold_kalman_filter(
                vkf_sig,
                vkf_speed,
                orders=[2.0],
                bandwidth_hz=2.5,
                fixed_freqs_hz=(100.0,),
                backend="python",
            ),
            lambda: vold_kalman_filter(
                vkf_sig,
                vkf_speed,
                orders=[2.0],
                bandwidth_hz=2.5,
                fixed_freqs_hz=(100.0,),
                backend="rust",
            ),
        ),
        (
            "End-to-end diagnose_bearing (1s @ 50 kHz)",
            lambda: diagnose_bearing(edge.signal, ER16K, speed=edge.speed, backend="python"),
            lambda: diagnose_bearing(edge.signal, ER16K, speed=edge.speed, backend="rust"),
        ),
    ]:
        t_py = _time_ms(py_fn, warmup=1, repeats=5)
        t_rs = _time_ms(rs_fn, warmup=2, repeats=7)
        rows.append((label, t_py, t_rs, t_py / max(t_rs, 1e-6)))

    # 2. Full uOttawa window: 10 s @ 200 kHz (2,000,000 samples)
    big = generate_bearing_signal(
        bearing=ER16K,
        fault_state="BPFO",
        duration_s=10.0,
        fs=200_000.0,
        rpm_start=900.0,
        rpm_end=1800.0,
        snr_db=-6.0,
        seed=42,
    )
    t_big_py = _time_ms(
        lambda: diagnose_bearing(big.signal, ER16K, speed=big.speed, backend="python"),
        warmup=0,
        repeats=1,
    )
    t_big_rs = _time_ms(
        lambda: diagnose_bearing(big.signal, ER16K, speed=big.speed, backend="rust"),
        warmup=1,
        repeats=3,
    )
    rows.append(
        (
            "End-to-end diagnose_bearing (10s @ 200 kHz, 2M)",
            t_big_py,
            t_big_rs,
            t_big_py / max(t_big_rs, 1e-6),
        )
    )

    peak_edge_mb = _peak_mb(
        lambda: diagnose_bearing(edge.signal, ER16K, speed=edge.speed, backend="rust")
    )

    print("| Benchmark | Python (ms) | Rust (ms) | Speedup |")
    print("| --- | ---: | ---: | ---: |")
    for label, t_py, t_rs, spd in rows:
        print(f"| {label} | {t_py:.2f} | {t_rs:.2f} | {spd:.1f}x |")
    print(f"\nPython-heap peak memory for 1s @ 50 kHz Rust pipeline: {peak_edge_mb:.2f} MiB")


if __name__ == "__main__":
    run_benchmark()
