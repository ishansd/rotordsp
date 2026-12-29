# rotordsp

Physics-first DSP library for **variable-speed rotating machinery vibration diagnostics** — deterministic Python (`NumPy`/`SciPy`) reference algorithms paired with a zero-`unsafe` Rust (`PyO3` / `maturin` / `rustfft`) accelerated core.

## Why `rotordsp`?

Industrial rotating machinery (wind turbines, EV traction motors, CNC spindles, gearboxes, pumps) runs under **time-varying shaft speed (RPM)**. Standard FFTs smear fault harmonics across frequency bins, while end-to-end deep learning breaks down when labeled failure data is unavailable.

`rotordsp` implements the canonical zero-training-data physics pipeline in clean, strictly typed Python + Rust:

```
Vibration x(t) [+ Optional Encoder p(t)]
   -> Speed Extraction (Schmitt Encoder IAS or Tacholess STFT-Viterbi IAS)
   -> Cepstrum Pre-Whitening (CPW) / Multi-Order Vold-Kalman Filter (VKF)
   -> Antoni 1/3-Binary Fast Kurtogram + Full-Rate Complex Bandpass Extraction
   -> Envelope-Then-COT Angle-Domain Resampling
   -> Order-Domain Squared Envelope Spectrum (SES)
   -> Slip-Tolerant Kinematic Comb SNR Scoring (BPFO, BPFI ±1x, 2xBSF, FTF)
```

## Key Features

- **Zero ML Dependencies:** Core runtime depends strictly on `numpy`, `scipy`, and the compiled `abi3` Rust extension (`rotordsp._rotordsp_rs`).
- **Dual-Backend Parity:** Every accelerated Rust primitive is tested against the pure-Python reference to `rtol=1e-5, atol=1e-7`, selectable at runtime via `backend="auto" | "rust" | "python"`.
- **Edge-Ready Latency:** `23.16 ms` end-to-end on a 1-second 50 kHz (`50,000`-sample) edge window on single-core CPU (`1.15 MiB` Python-heap peak).
- **Real-World Verified:** **`1.000` Macro-F1 (36/36 files)** zero-shot on the public uOttawa Variable-Speed Bearing Dataset (`10.17632/v43hmbwxpm.2`) with **`2.42%`** median tacholess Viterbi RPM RMSE.
- **Zero `unsafe` Rust:** `rotordsp-core` forbids `unsafe` code and has zero Python dependency, ready for future embedded / C-ABI integration.

## Quickstart

```python
import numpy as np
import rotordsp

# 1. Inspect theoretical bearing characteristic orders
print(rotordsp.bearing_fault_orders(rotordsp.ER16K))
# {'FTF': 0.3969..., 'BPFO': 3.5724..., 'BPFI': 5.4276..., 'BSF': 2.3226...}

# 2. Load a signal (.npy, .npz, .csv, .mat) and run end-to-end diagnosis
signal = rotordsp.load_signal("recording.mat", fs=50_000.0, key="Channel_1")
report = rotordsp.diagnose_bearing(
    signal,
    bearing=rotordsp.ER16K,
    rpm_bounds=(600.0, 2000.0),  # Tacholess IAS (or pass speed=speed_from_encoder(...))
)
print(report.predicted_state, report.to_dict())
```

## Performance Summary (Python vs. Rust)

| Benchmark | Python (ms) | Rust (ms) | Speedup |
| --- | ---: | ---: | ---: |
| CPW (`50k` samples) | 2.81 | 1.16 | 2.4× |
| COT cubic (`50k` → `512` spr) | 11.96 | 3.94 | 3.0× |
| Fast Kurtogram (`50k`, `L=6`) | 127.95 | 18.64 | 6.9× |
| VKF 2-order coupled (`20k`, `p=2`) | 16.62 | 9.81 | 1.7× |
| End-to-end `diagnose_bearing` (1 s @ 50 kHz) | 134.14 | **23.16** | **5.8×** |
| End-to-end `diagnose_bearing` (10 s @ 200 kHz, 2M) | 5596.01 | 1014.88 | 5.5× |

See [docs/algorithms.md](docs/algorithms.md) for mathematical derivations and [docs/benchmarks.md](docs/benchmarks.md) for full benchmark instructions.

## Development & Verification

```bash
uv venv --python 3.12
uv pip install numpy scipy pytest ruff mypy maturin
maturin develop --release --uv

ruff format --check .
ruff check .
mypy --strict python/rotordsp
pytest
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
