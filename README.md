# rotordsp

Physics-first DSP library for **variable-speed rotating machinery vibration diagnostics** — pure Python (`NumPy`/`SciPy`) reference algorithms paired with a zero-`unsafe` Rust (`PyO3` / `maturin` / `rustfft`) accelerated core.

## Capabilities

- **Zero-Training-Data Bearing Diagnostics:** Deterministic kinematic fault detection (`BPFO`, `BPFI` with ±1× sidebands, `2×BSF`, `FTF`) under varying shaft speeds — no ML training dataset required.
- **Tacholess & Encoder Speed Extraction:** Schmitt-trigger encoder IAS and STFT + Viterbi dynamic-programming tacholess IAS.
- **Computed Order Tracking (COT) & Order Maps:** Monotonic angle-domain resampling (`cubic`, `pchip`, `sinc`) and Envelope-Then-COT processing.
- **Pre-Whitening & Crossing-Order Separation:** Borghesani Cepstrum Pre-Whitening (CPW), order-domain TSA residual, and 2nd-generation multi-order Vold-Kalman Filtering (VKF).
- **Antoni 1/3-Binary Fast Kurtogram:** Automatic optimal resonance band selection with transient trimming and full-rate zero-phase complex bandpass envelope extraction.

## Quickstart

```python
import rotordsp

orders = rotordsp.bearing_fault_orders(rotordsp.ER16K)
print(orders)
# {'FTF': 0.3969..., 'BPFO': 3.5724..., 'BPFI': 5.4276..., 'BSF': 2.3226...}
```

## Development

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
ruff check .
mypy --strict python/rotordsp
pytest
cargo check --workspace
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
