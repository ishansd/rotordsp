# Algorithms & Mathematical Specifications (`rotordsp`)

This document records the exact mathematical formulations, numerical guardrails,
and literature references implemented across both Tier 1 (`Python` / `NumPy` /
`SciPy`) and Tier 2 (`Rust` `rotordsp-core`) backends.

---

## 1. Bearing Kinematics (`rotordsp.kinematics`)

For a rolling-element bearing with $N_b$ balls/rollers, rolling-element diameter
$d$, pitch circle diameter $D > d$, and contact angle $\phi \in [0, \pi/2)$
(stationary outer race, rotating inner race):

$$\rho = \frac{d}{D}\cos\phi$$

- **Fundamental Train / Cage Frequency (FTF):** $\text{FTF} = \frac{1}{2}(1 - \rho)$
- **Ball Pass Frequency Outer (BPFO):** $\text{BPFO} = \frac{N_b}{2}(1 - \rho)$
- **Ball Pass Frequency Inner (BPFI):** $\text{BPFI} = \frac{N_b}{2}(1 + \rho)$
- **Ball Spin Frequency (BSF):** $\text{BSF} = \frac{D}{2d}(1 - \rho^2)$

**Physical note on ball defects & modulation guardrails:** A single spall on a
rolling element strikes *both* the inner race and the outer race once per spin
revolution, producing impacts at **$2 \times \text{BSF}$** modulated by
$\text{FTF}$. `diagnose_bearing` therefore scores **$2 \times \text{BSF}$** as
the ball-fault comb and applies three physics-grounded guardrails:
1. Optional anti-aliased band-limiting (`max_freq_hz`) restricts analysis to the
   accelerometer's usable mechanical bandwidth on oversampled DAQs.
2. When a wide `slip_tolerance` window stretches near an integer shaft order $k$
   for a non-integer bearing fault order, candidate bins within $\pm\max(0.04, 2\Delta o)$
   of $k$ are excluded so synchronous shaft harmonics ($k, 2k, 3k$) cannot
   masquerade as a bearing fault comb.
3. Subordinate cage modulation ($\text{FTF}$ weaker than a detected primary
   race/ball fault) and subordinate shaft-modulation sidebands sitting within
   $\pm\max(0.05, 3\Delta o)$ of $m \cdot f_{\text{dom}} \pm k$ ($m \in \{1, 2\},
   k \in \{1, 2\}$, $> 3\text{ dB}$ weaker than the dominant mode) are suppressed
   rather than mislabeled as `"combined"`.

---

## 2. Instantaneous Angular Speed (`rotordsp.speed`)

### 2.1 Encoder IAS (`speed_from_encoder`)
1. Adaptive crossing threshold: $T = \frac{1}{2}(P_{95}(p) + P_5(p))$, swing $S = P_{95} - P_5$.
2. Fully vectorized Schmitt trigger with hysteresis $\pm 0.10 S$ rejects electrical
   bounce and broadband noise; exact crossing timestamps are refined linearly
   between straddling samples (both 1-sample and multi-sample transitions).
3. Monotonic PCHIP (`PchipInterpolator`) maps unwrapped edge angles
   $\theta_k = 2\pi k / \text{PPR}$ onto uniform sample timestamps with safe
   non-negative linear boundary extrapolation and `np.maximum.accumulate`.
4. Instantaneous speed $\text{RPM}(t) = \frac{60}{2\pi} \frac{d\theta}{dt}$ is
   computed from the analytical PCHIP derivative and smoothed with a quadratic
   Savitzky-Golay filter (`polyorder=2`, using $O(N \log W)$ overlap-add
   convolution for large high-rate windows $W > 255$, preserving exact
   `"interp"` boundary behavior and linear ramps with zero bias).

### 2.2 Tacholess Viterbi IAS (`speed_tacholess`)
1. Automatic multi-stage anti-aliased decimation when the input sampling rate
   heavily oversamples the tracked shaft band ($f_s \ge 48 f_{\max}$), preserving
   $\ge 4\times$ shaft harmonics and guaranteeing $\Delta f \le 0.5\text{ Hz}$
   even on 200 kHz DAQ recordings.
2. Hann-windowed STFT magnitude $S[f, k]$ restricted to
   $[f_{\min}, f_{\max}] = \frac{\text{harmonic\_order}}{60}[\text{rpm}_{\min}, \text{rpm}_{\max}]$,
   with frame-wise log-median normalization. When tracking the $1\times$
   fundamental (`harmonic_order == 1.0`), a multi-harmonic comb emission adds
   positive excess log-energy at $2\times$ ($0.5$ weight) and $3\times$ ($0.25$
   weight) to reinforce the true $1\times$ ridge against strong $2\times$
   misalignment harmonics.
3. Viterbi dynamic programming minimizes:
   $$J(f_{0:K-1}) = \sum_{k=0}^{K-1} \left(-S_{\text{norm}}[f_k, k]\right) + \sum_{k=1}^{K-1} \lambda \Delta t_{\text{hop}} \left(\frac{(f_k - f_{k-1}) / \Delta t_{\text{hop}}}{S_{\text{ref}}}\right)^2$$
   Notice the $\Delta t_{\text{hop}}$ scaling makes the path penalty the exact
   Riemann sum of $\lambda \int (f'(t) / S_{\text{ref}})^2\,dt$, invariant to
   STFT overlap and zero-padding.
4. Sub-bin 3-point parabolic refinement + PCHIP interpolation + cumulative
   trapezoidal integration yields monotonic unwrapped shaft phase $\theta(t)$.

---

## 3. Computed Order Tracking (`rotordsp.order`)

1. Uniform angular grid: $\theta_m = \theta_0 + m \cdot \frac{2\pi}{\text{SPR}}$,
   $m = 0, \dots, \lfloor N_{\text{rev}} \cdot \text{SPR} \rfloor - 1$.
2. Optional anti-aliasing check: when $0.5 \cdot \text{SPR} \cdot f_{\min} < 0.45 f_s$,
   a zero-phase 4th-order Butterworth lowpass filter is applied before angular
   resampling.
3. Exact inversion $t(\theta_m)$ via monotonic linear interpolation, followed by
   uniform-grid interpolation (`cubic` not-a-knot spline, `pchip` Fritsch-Carlson
   monotone cubic, or Kaiser-windowed Whittaker-Shannon `sinc`).

**Envelope-Then-COT Architectural Principle:** Bearing structural resonances sit
at 5–40 kHz while shaft frequencies are 10–30 Hz. Running CPW → Fast Kurtogram
→ $|z(t)|^2$ in the time domain first and then COT-resampling the smooth squared
envelope $|z(t)|^2$ at `samples_per_rev = 512` preserves 100% of high-frequency
resonance energy with >16× lower memory and zero aliasing.

---

## 4. Pre-Whitening & TSA (`rotordsp.whitening`)

- **Cepstrum Pre-Whitening (Borghesani et al., 2013):**
  $$x_w = \mathcal{F}^{-1}\!\left(\frac{X(f)}{|X(f)| + \epsilon_{\text{rel}} \max |X|}\right)$$
  Both Python and Rust pad to the identical 5-smooth FFT length
  $N_{\text{fft}} = 2^a 3^b 5^c \ge N$ (`next_5smooth`), guaranteeing exact parity
  to $< 10^{-13}$.
- **Order-Domain TSA Residual:** Reshapes complete shaft revolutions into
  $(N_{\text{rev}}, \text{SPR})$, subtracts the synchronous column mean, and
  preserves asynchronous bearing impact modulation.

---

## 5. Antoni 1/3-Binary Fast Kurtogram (`rotordsp.kurtogram`)

Follows J. Antoni (2007), *Mechanical Systems and Signal Processing* 21(1), 108–124:

1. **Level Tree:** `[0.0, 1.0, 1.6, 2.0, 2.6, ..., max_level]`, where integer
   level $k$ has $2^k$ bands and ternary level $\operatorname{round}(k + \log_2 3, 1) = k + 1.6$
   ($k = 0 \dots \text{max\_level}-2$) has $3 \cdot 2^k$ bands.
2. **Quasi-Analytic Frequency Preservation:**
   - Dyadic filters modulate a Hamming-windowed lowpass ($f_c = 1/8$) to $1/8$
     and $3/8$ (`h_high[n] = (-1)^n * conj(h_low[n])`). High-band decimation by 2
     applies $(-1)^m$ to map $[-0.5, 0] \to [0, +0.5]$ without spectral reversal.
   - Ternary filters modulate a Hamming-windowed lowpass ($f_c = 1/12$) to
     $1/12, 3/12, 5/12$ (`g_2[n] = (-1)^n * conj(g_0[n])`, `g_1[n] = j^n * g_proto[n]`),
     with $(-1)^m$ shift on the middle band.
3. **Edge-Transient Trimming:** Every decimated child discards the first
   `filter_length` startup samples before kurtosis evaluation; branches stop
   splitting below `4 * filter_length`.
4. **Circular Complex Spectral Kurtosis:**
   $$K(c) = \frac{\mathbb{E}[|c|^4]}{\mathbb{E}[|c|^2]^2 + 10^{-30}} - 2$$
   For circular complex Gaussian noise, $K \approx 0$.
5. **Full-Rate Complex Bandpass (`extract_kurtogram_band`):** Reflect-padded
   symmetric Hann-windowed FIR lowpass applied to baseband-demodulated $x(t)$
   and remodulated by $2 e^{+j 2\pi f_c t}$, yielding an exact zero-phase,
   1-to-1 sample-aligned length-$N$ analytic signal.

---

## 6. Second-Generation Multi-Order Vold-Kalman Filter (`rotordsp.vold_kalman`)

Follows H. Vold et al. (1997):

- **Data equation:** $y(n) \approx \sum_{k=1}^{M} 2\operatorname{Re}(a_k(n) c_k(n))$,
  $c_k(n) = e^{j \phi_k(n)}$.
- **Structural smoothness:** $D_p a_k \approx 0$ for finite-difference order
  $p \in \{1, 2, 3\}$, weighted by
  $$r_k = \sqrt{\frac{\sqrt{2} - 1}{(2 - 2\cos(\pi \cdot \text{bw}_k / f_s))^p}}.$$
- **Interleaved Banded Normal Equations:** Interleaving unknowns by time sample
  $[a_0(n), \dots, a_{M-1}(n)]$ makes $H = A^H A + R^2 D_p^T D_p$ strictly
  Hermitian positive-definite with half-bandwidth $k_d = p M$, solved in
  $O(N M^3 p^2)$ via banded Cholesky $L L^H$.
- **High-Pole Numerical Conditioning Guardrail (`max(r_k) > 5e6`):** For narrowband
  3-pole filters ($p = 3$), squaring $r_k$ in normal equations pushes
  $\kappa(H) \sim r_k^2 > 10^{15}$, exceeding float64 precision. Both Python and
  Rust automatically switch to the un-squared interleaved banded KKT saddle-point
  system ($v_k = r_k D_p a_k$, scaling as $O(r_k)$ instead of $O(r_k^2)$), solved
  via banded LU with partial pivoting to preserve 8+ digits of accuracy.

---

## 7. References

1. J. Antoni, *"Fast computation of the kurtogram for the detection of transient faults"*, Mechanical Systems and Signal Processing, 21(1):108–124, 2007.
2. P. Borghesani, P. Pennacchi, R. B. Randall, N. Sawalhi, R. Ricci, *"Application of cepstrum pre-whitening for the diagnosis of bearing faults under variable speed conditions"*, MSSP, 36(2):370–384, 2013.
3. H. Vold, M. Mains, J. Blough, *"Theoretical foundations for high performance order tracking with the Vold-Kalman tracking filter"*, SAE Technical Paper 972007, 1997.
4. R. B. Randall & J. Antoni, *"Rolling element bearing diagnostics—A tutorial"*, MSSP, 25(2):485–520, 2011.
5. H. Huang & N. Baddour, *"Bearing vibration data collected under time-varying rotational speed conditions"*, Data in Brief, 21:1745–1749, 2018 (uOttawa DOI: `10.17632/v43hmbwxpm.2`).
6. C. Lessmeier et al., *"Condition monitoring of bearing damage in electromechanical drive systems by using motor current signals of electric motors"*, PHM Society European Conference, 2016 (Paderborn KAt dataset).
