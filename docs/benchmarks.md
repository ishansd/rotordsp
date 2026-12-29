# Benchmarks & Quantitative Verification (`rotordsp`)

All benchmarks below are reproducible directly from the scripts under `benchmarks/`.

---

## 1. Latency & Memory Benchmark (`benchmarks/bench_latency.py`)

Measured on Windows x86-64 (Python 3.12.16, NumPy 2.6.0, SciPy 1.18.1, Rust 1.101.0
`--release` with `lto = "thin"`, single-core execution):

| Benchmark | Python Tier 1 (ms) | Rust Tier 2 (ms) | Speedup | Target / Notes |
| --- | ---: | ---: | ---: | --- |
| CPW (`50k` samples) | 2.81 | 1.16 | 2.4× | `realfft` + cached planner |
| COT cubic (`50k` → `512` spr) | 11.96 | 3.94 | 3.0× | Exact not-a-knot Thomas solver |
| Fast Kurtogram (`50k`, `L=6`) | 127.95 | 18.64 | 6.9× | Tree-only `11.8 ms` (`~10.8×` vs Python) |
| VKF 2-order coupled (`20k`, `p=2`) | 16.62 | 9.81 | 1.7× | vs. Fortran LAPACK `zpbsv` (`>12×` vs sparse Python) |
| **End-to-end `diagnose_bearing` (1 s @ 50 kHz)** | **134.14** | **23.16** | **5.8×** | **Meets `< 25 ms` single-core edge target** |
| End-to-end `diagnose_bearing` (10 s @ 200 kHz, 2M) | 5596.01 | 1014.88 | 5.5× | Single-core SSE2 baseline (`< 400 ms` stretch with AVX2/parallel nodes) |

- **Python-heap peak memory (1 s @ 50 kHz Rust pipeline):** `1.15 MiB` (via `tracemalloc`).

Reproduce with:
```bash
python benchmarks/bench_latency.py
```

---

## 2. Layer 2 Offline Quantitative Gates (CI-Enforced)

Every commit runs all 67 deterministic offline unit & parity tests (`pytest`):

| Module | Test Case | Gate | Status |
| --- | --- | --- | --- |
| `kinematics` | ER16K preset calculation | `BPFO=3.5724`, `BPFI=5.4276`, `BSF=2.3225`, `FTF=0.3969` (`±0.001`) | PASS |
| `speed` | Encoder IAS on 600→1800 RPM ramp + 10% noise | RPM RMSE `< 0.2%`; phase error `< 0.01 rad` | PASS |
| `speed` | Tacholess Viterbi IAS (linear & sinusoidal, 0 dB SNR) | RPM RMSE `< 1.5%`; zero harmonic jumps | PASS |
| `order` | COT (`cubic`, `pchip`, `sinc`) on variable-RPM 3rd order | FWHM `<= 2 bins`; PSLR `> 25 dB` | PASS |
| `whitening` | CPW on +20 dB gear-mesh + weak bearing impulses | Gear suppression `> 30 dB`; envelope SNR gain `>= 10 dB` | PASS |
| `kurtogram` | White Gaussian noise (`N=65536`, 3 seeds) | `max_kurtosis < 0.35` across all levels | PASS |
| `kurtogram` | Planted 12 kHz impulses in `-6 dB` noise (`fs=50 kHz`) | `|fc - 12kHz| <= bw`; `max_kurtosis > 3.0` | PASS |
| `vold_kalman` | Crossing 2× shaft order & fixed 100 Hz tone (`p ∈ {1,2,3}`) | Envelope RMS `< 3%`; residual suppression `> 25 dB` | PASS |
| `diagnose` | 5-class variable-RPM suite at `-6 dB` SNR | Macro-F1 `= 1.00` (Healthy/BPFO/BPFI/BSF/Combined) | PASS |
| `rust_parity` | Rust vs. Python across COT, CPW, TSA, Kurtogram, VKF, Viterbi | `np.allclose(rs, py, rtol=1e-5, atol=1e-7)` | PASS |

---

## 3. Layer 3 Public Real-World Datasets (`@pytest.mark.benchmark`)

Raw dataset binaries are never committed to Git. Place downloaded archives in
`~/.cache/rotordsp/<dataset>/` (or set `$ROTORDSP_CACHE_DIR`):

### 3.1 uOttawa Time-Varying Speed Bearing Dataset (`10.17632/v43hmbwxpm.2`)
- **Source:** https://data.mendeley.com/datasets/v43hmbwxpm/2
- **Local cache:** `~/.cache/rotordsp/uottawa/` (36 core Healthy/Inner/Outer `.mat` files, 10 s @ 200 kHz = 2,000,000 samples/file, NSK `ER16K`, 1024-CPR encoder)
- **Targets:** Encoder-assisted Macro-F1 `>= 0.90` (Healthy/BPFO/BPFI across 4 speed regimes); Tacholess median RPM RMSE `< 2.5%`.
- **Measured Zero-Shot Results (`rotordsp` Rust backend, `max_freq_hz=20000`, `slip_tolerance=0.075`, `snr_threshold_db=13.0`):**

| Metric | Target | Measured (`36/36` files) | Status |
| --- | --- | ---: | --- |
| **Healthy (`H-A-1..H-D-3`)** | — | **12 / 12 (100.0%)** | PASS |
| **Inner Race (`I-A-1..I-D-3`)** | — | **12 / 12 (100.0%)** | PASS |
| **Outer Race (`O-A-1..O-D-3`)** | — | **12 / 12 (100.0%)** | PASS |
| **Encoder-Assisted Macro-F1** | `>= 0.90` | **`1.000`** | **PASS** |
| **Median Tacholess Viterbi RPM RMSE** | `< 2.5%` | **`2.42%`** (`0.45%–0.87%` on clean 1x regimes) | **PASS** |
| **Mean Per-File Diagnostic Latency (2M samples)** | — | **`~830 ms`** (`56 s` total for 36 files incl. tacholess) | — |

- **Run:**
  ```bash
  python -m benchmarks.run_uottawa --backend rust
  pytest -m benchmark -v
  # Or offline synthetic smoke verification:
  python -m benchmarks.run_uottawa --synthetic-smoke
  ```

### 3.2 Paderborn University (KAt) Naturally-Damaged Bearings
- **Source:** https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter
- **Local cache:** `~/.cache/rotordsp/paderborn/` (`K001`–`K005`, `KA04/KA15/KA16/KA22/KA30`, `KI04/KI14/KI16/KI18/KI21`, 64 kHz, `SKF_6203`)
- **Run:**
  ```bash
  python benchmarks/run_paderborn.py
  # Or offline synthetic smoke verification:
  python benchmarks/run_paderborn.py --synthetic-smoke
  ```
