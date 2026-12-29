//! Antoni (2007) 1/3-Binary Fast Kurtogram and full-rate complex bandpass extraction.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::whitening::{
    fft_forward_in_place, fft_inverse_in_place, hilbert_analytic, next_5smooth,
    rfft_real_to_full_spectrum,
};

/// Result bundle returned by [`fast_kurtogram`].
#[derive(Debug, Clone)]
pub struct KurtogramOutput {
    /// Flattened row-major `(n_levels, max_bands)` kurtosis map with `NaN` padding.
    pub kurtosis_map: Vec<f64>,
    /// Number of levels (rows in `kurtosis_map`).
    pub n_levels: usize,
    /// Number of columns in `kurtosis_map`.
    pub max_bands: usize,
    /// Exact tree level values `[0.0, 1.0, 1.6, 2.0, 2.6, ..., max_level]`.
    pub levels: Vec<f64>,
    /// Level achieving maximum spectral kurtosis.
    pub best_level: f64,
    /// Center frequency of winning band (same units as `fs`).
    pub best_center_freq: f64,
    /// Bandwidth of winning band (same units as `fs`).
    pub best_bandwidth: f64,
    /// Maximum spectral kurtosis value.
    pub max_kurtosis: f64,
    /// Raw decimated complex analytic signal at the winning tree node.
    pub node_analytic: Vec<Complex64>,
}

/// Structure-of-Arrays (`SoA`) complex buffer for SIMD-friendly FIR filtering.
#[derive(Clone)]
struct SoaComplex {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl SoaComplex {
    fn empty() -> Self {
        Self {
            re: Vec::new(),
            im: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.re.len()
    }

    fn is_empty(&self) -> bool {
        self.re.is_empty()
    }

    fn from_complex(src: &[Complex64]) -> Self {
        let mut re = Vec::with_capacity(src.len());
        let mut im = Vec::with_capacity(src.len());
        for c in src {
            re.push(c.re);
            im.push(c.im);
        }
        Self { re, im }
    }

    fn to_complex(&self) -> Vec<Complex64> {
        self.re
            .iter()
            .zip(self.im.iter())
            .map(|(&r, &i)| Complex64::new(r, i))
            .collect()
    }
}

/// Closed-form linear-phase windowed-sinc lowpass FIR prototype.
fn lowpass_fir(numtaps: usize, fc_norm: f64, hann: bool) -> Vec<f64> {
    let mut h = vec![0.0_f64; numtaps];
    let center = 0.5 * ((numtaps - 1) as f64);
    let mut sum = 0.0_f64;

    for (i, dst) in h.iter_mut().enumerate() {
        let m = (i as f64) - center;
        let x = 2.0 * fc_norm * m;
        let sinc = if x.abs() < 1e-12 {
            1.0
        } else {
            let px = PI * x;
            px.sin() / px
        };
        let mut val = 2.0 * fc_norm * sinc;
        if numtaps > 1 {
            let phase = 2.0 * PI * (i as f64) / ((numtaps - 1) as f64);
            let w = if hann {
                0.5 - 0.5 * phase.cos()
            } else {
                0.54 - 0.46 * phase.cos()
            };
            val *= w;
        }
        *dst = val;
        sum += val;
    }

    if sum.abs() > 1e-30 {
        let inv = 1.0 / sum;
        for v in &mut h {
            *v *= inv;
        }
    }
    h
}

/// Build reversed `SoA` complex FIR taps for `proto[n] * exp(+j * 2*pi * f_shift * n)`.
fn modulate_fir_reversed_soa(proto: &[f64], f_shift: f64) -> (Vec<f64>, Vec<f64>) {
    let len = proto.len();
    let mut re = Vec::with_capacity(len);
    let mut im = Vec::with_capacity(len);
    for rev_i in 0..len {
        let n = len - 1 - rev_i;
        let angle = 2.0 * PI * f_shift * (n as f64);
        let (s, c) = angle.sin_cos();
        let h = proto[n];
        re.push(h * c);
        im.push(h * s);
    }
    (re, im)
}

/// Symmetry-exploiting dyadic split: `h_high[n] = (-1)^n * conj(h_low[n])`.
///
/// Computes both low and high children in a single pass with 2x fewer FLOPs
/// than independent FIR convolutions, while matching bit-for-bit.
fn dyadic_split_symmetric(
    c: &SoaComplex,
    hl_re: &[f64],
    hl_im: &[f64],
    trim: usize,
) -> (SoaComplex, SoaComplex) {
    let t_len = hl_re.len();
    let n_dec = c.len().div_ceil(2);
    if n_dec <= trim {
        return (SoaComplex::empty(), SoaComplex::empty());
    }
    let n_out = n_dec - trim;
    let mut lo_re = vec![0.0_f64; n_out];
    let mut lo_im = vec![0.0_f64; n_out];
    let mut hi_re = vec![0.0_f64; n_out];
    let mut hi_im = vec![0.0_f64; n_out];

    let c_re = c.re.as_slice();
    let c_im = c.im.as_slice();

    if t_len == 16 {
        // Unrolled 8-pair loop directly on contiguous slices (zero temporary allocations).
        let br: [f64; 16] = hl_re.try_into().unwrap_or([0.0; 16]);
        let bi: [f64; 16] = hl_im.try_into().unwrap_or([0.0; 16]);

        for out_i in 0..n_out {
            let m = trim + out_i;
            let base = 2 * m - 15;
            let wr: &[f64; 16] = c_re[base..(base + 16)].try_into().unwrap_or(&[0.0; 16]);
            let wi: &[f64; 16] = c_im[base..(base + 16)].try_into().unwrap_or(&[0.0; 16]);

            let (mut rr_o, mut ii_o, mut ri_o, mut ir_o) = (0.0, 0.0, 0.0, 0.0);
            let (mut rr_e, mut ii_e, mut ri_e, mut ir_e) = (0.0, 0.0, 0.0, 0.0);
            for k in 0..8 {
                let j0 = 2 * k;
                let j1 = j0 + 1;
                rr_o += br[j0] * wr[j0];
                ii_o += bi[j0] * wi[j0];
                ri_o += br[j0] * wi[j0];
                ir_o += bi[j0] * wr[j0];

                rr_e += br[j1] * wr[j1];
                ii_e += bi[j1] * wi[j1];
                ri_e += br[j1] * wi[j1];
                ir_e += bi[j1] * wr[j1];
            }
            lo_re[out_i] = (rr_e + rr_o) - (ii_e + ii_o);
            lo_im[out_i] = (ri_e + ri_o) + (ir_e + ir_o);
            let sign = if (m & 1) == 1 { -1.0 } else { 1.0 };
            hi_re[out_i] = ((rr_e - rr_o) + (ii_e - ii_o)) * sign;
            hi_im[out_i] = ((ri_e - ri_o) - (ir_e - ir_o)) * sign;
        }
    } else {
        for out_i in 0..n_out {
            let m = trim + out_i;
            let base = 2 * m + 1 - t_len;
            let wr = &c_re[base..(base + t_len)];
            let wi = &c_im[base..(base + t_len)];
            let (mut rr_e, mut ii_e, mut ri_e, mut ir_e) = (0.0, 0.0, 0.0, 0.0);
            let (mut rr_o, mut ii_o, mut ri_o, mut ir_o) = (0.0, 0.0, 0.0, 0.0);
            for j in 0..t_len {
                let n_orig = t_len - 1 - j;
                if (n_orig & 1) == 0 {
                    rr_e += hl_re[j] * wr[j];
                    ii_e += hl_im[j] * wi[j];
                    ri_e += hl_re[j] * wi[j];
                    ir_e += hl_im[j] * wr[j];
                } else {
                    rr_o += hl_re[j] * wr[j];
                    ii_o += hl_im[j] * wi[j];
                    ri_o += hl_re[j] * wi[j];
                    ir_o += hl_im[j] * wr[j];
                }
            }
            lo_re[out_i] = (rr_e + rr_o) - (ii_e + ii_o);
            lo_im[out_i] = (ri_e + ri_o) + (ir_e + ir_o);
            let sign = if (m & 1) == 1 { -1.0 } else { 1.0 };
            hi_re[out_i] = ((rr_e - rr_o) + (ii_e - ii_o)) * sign;
            hi_im[out_i] = ((ri_e - ri_o) - (ir_e - ir_o)) * sign;
        }
    }

    (
        SoaComplex {
            re: lo_re,
            im: lo_im,
        },
        SoaComplex {
            re: hi_re,
            im: hi_im,
        },
    )
}

/// Symmetry-exploiting ternary split:
/// - `g_2[n] = (-1)^n * conj(g_0[n])` (computed for free from `g_0` products!)
/// - `g_1[n] = g_proto[n] * j^n` (purely real or purely imaginary at every tap!)
fn ternary_split_symmetric(
    c: &SoaComplex,
    g1_rev_signed: &[f64],
    g0_re: &[f64],
    g0_im: &[f64],
    trim: usize,
) -> (SoaComplex, SoaComplex, SoaComplex) {
    let t_len = g0_re.len();
    let n_dec = c.len().div_ceil(3);
    if n_dec <= trim {
        return (
            SoaComplex::empty(),
            SoaComplex::empty(),
            SoaComplex::empty(),
        );
    }
    let n_out = n_dec - trim;
    let mut r0 = vec![0.0_f64; n_out];
    let mut i0 = vec![0.0_f64; n_out];
    let mut r1 = vec![0.0_f64; n_out];
    let mut i1 = vec![0.0_f64; n_out];
    let mut r2 = vec![0.0_f64; n_out];
    let mut i2 = vec![0.0_f64; n_out];

    let c_re = c.re.as_slice();
    let c_im = c.im.as_slice();

    if t_len == 16 {
        // L = 16: rev_i even -> n odd (g1 pure imag); rev_i odd -> n even (g1 pure real)
        let b0r: [f64; 16] = g0_re.try_into().unwrap_or([0.0; 16]);
        let b0i: [f64; 16] = g0_im.try_into().unwrap_or([0.0; 16]);
        let b1s: [f64; 16] = g1_rev_signed.try_into().unwrap_or([0.0; 16]);

        for out_i in 0..n_out {
            let m = trim + out_i;
            let base = 3 * m - 15;
            let wr: &[f64; 16] = c_re[base..(base + 16)].try_into().unwrap_or(&[0.0; 16]);
            let wi: &[f64; 16] = c_im[base..(base + 16)].try_into().unwrap_or(&[0.0; 16]);

            let (mut rr_e, mut ii_e, mut ri_e, mut ir_e) = (0.0, 0.0, 0.0, 0.0);
            let (mut rr_o, mut ii_o, mut ri_o, mut ir_o) = (0.0, 0.0, 0.0, 0.0);
            let (mut a1, mut b1) = (0.0, 0.0);

            for k in 0..8 {
                let j0 = 2 * k; // n odd -> g1 = j * b1s[j0]
                let j1 = j0 + 1; // n even -> g1 = b1s[j1]

                rr_o += b0r[j0] * wr[j0];
                ii_o += b0i[j0] * wi[j0];
                ri_o += b0r[j0] * wi[j0];
                ir_o += b0i[j0] * wr[j0];
                a1 -= b1s[j0] * wi[j0];
                b1 += b1s[j0] * wr[j0];

                rr_e += b0r[j1] * wr[j1];
                ii_e += b0i[j1] * wi[j1];
                ri_e += b0r[j1] * wi[j1];
                ir_e += b0i[j1] * wr[j1];
                a1 += b1s[j1] * wr[j1];
                b1 += b1s[j1] * wi[j1];
            }

            r0[out_i] = (rr_e + rr_o) - (ii_e + ii_o);
            i0[out_i] = (ri_e + ri_o) + (ir_e + ir_o);
            let sign = if (m & 1) == 1 { -1.0 } else { 1.0 };
            r1[out_i] = a1 * sign;
            i1[out_i] = b1 * sign;
            r2[out_i] = (rr_e - rr_o) + (ii_e - ii_o);
            i2[out_i] = (ri_e - ri_o) - (ir_e - ir_o);
        }
    } else {
        for out_i in 0..n_out {
            let m = trim + out_i;
            let base = 3 * m + 1 - t_len;
            let wr = &c_re[base..(base + t_len)];
            let wi = &c_im[base..(base + t_len)];

            let (mut rr_e, mut ii_e, mut ri_e, mut ir_e) = (0.0, 0.0, 0.0, 0.0);
            let (mut rr_o, mut ii_o, mut ri_o, mut ir_o) = (0.0, 0.0, 0.0, 0.0);
            let (mut a1, mut b1) = (0.0, 0.0);

            for j in 0..t_len {
                let n_orig = t_len - 1 - j;
                let cr = wr[j];
                let ci = wi[j];
                if (n_orig & 1) == 0 {
                    rr_e += g0_re[j] * cr;
                    ii_e += g0_im[j] * ci;
                    ri_e += g0_re[j] * ci;
                    ir_e += g0_im[j] * cr;
                    a1 += g1_rev_signed[j] * cr;
                    b1 += g1_rev_signed[j] * ci;
                } else {
                    rr_o += g0_re[j] * cr;
                    ii_o += g0_im[j] * ci;
                    ri_o += g0_re[j] * ci;
                    ir_o += g0_im[j] * cr;
                    a1 -= g1_rev_signed[j] * ci;
                    b1 += g1_rev_signed[j] * cr;
                }
            }
            r0[out_i] = (rr_e + rr_o) - (ii_e + ii_o);
            i0[out_i] = (ri_e + ri_o) + (ir_e + ir_o);
            let sign = if (m & 1) == 1 { -1.0 } else { 1.0 };
            r1[out_i] = a1 * sign;
            i1[out_i] = b1 * sign;
            r2[out_i] = (rr_e - rr_o) + (ii_e - ii_o);
            i2[out_i] = (ri_e - ri_o) - (ir_e - ir_o);
        }
    }

    (
        SoaComplex { re: r0, im: i0 },
        SoaComplex { re: r1, im: i1 },
        SoaComplex { re: r2, im: i2 },
    )
}

/// Circular complex spectral kurtosis: `E[|c|^4] / E[|c|^2]^2 - 2`.
fn complex_spectral_kurtosis_soa(c: &SoaComplex, remove_mean: bool) -> f64 {
    let n = c.len();
    if n < 4 {
        return f64::NAN;
    }
    let inv = 1.0 / (n as f64);
    let (mean_re, mean_im) = if remove_mean {
        let sr: f64 = c.re.iter().sum();
        let si: f64 = c.im.iter().sum();
        (sr * inv, si * inv)
    } else {
        (0.0, 0.0)
    };

    let mut sum_p = 0.0_f64;
    let mut sum_p2 = 0.0_f64;
    for (&rv, &iv) in c.re.iter().zip(c.im.iter()) {
        let dr = rv - mean_re;
        let di = iv - mean_im;
        let p = dr * dr + di * di;
        sum_p += p;
        sum_p2 += p * p;
    }
    let mean_p = sum_p * inv;
    if mean_p <= 1e-30 {
        return 0.0;
    }
    let mean_p2 = sum_p2 * inv;
    mean_p2 / (mean_p * mean_p + 1e-30) - 2.0
}

/// Extract full-rate zero-phase complex bandpass analytic signal matching `extract_kurtogram_band`.
///
/// # Errors
/// Returns `Err` if input parameters are invalid.
pub fn extract_kurtogram_band(
    samples: &[f64],
    fs: f64,
    center_freq: f64,
    bandwidth: f64,
    filter_order: usize,
) -> Result<Vec<Complex64>, String> {
    let n = samples.len();
    if n < 4 {
        return Err(format!("samples must have at least 4 points, got {n}"));
    }
    if !fs.is_finite() || fs <= 0.0 {
        return Err(format!("fs must be finite and > 0, got {fs}"));
    }
    if !center_freq.is_finite() || !(0.0..=0.5 * fs).contains(&center_freq) {
        return Err(format!("center_freq out of [0, fs/2]: {center_freq}"));
    }
    if !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err(format!("bandwidth must be finite and > 0, got {bandwidth}"));
    }
    if filter_order < 4 {
        return Err(format!("filter_order must be >= 4, got {filter_order}"));
    }

    let mean = samples.iter().sum::<f64>() / (n as f64);
    if bandwidth >= 0.499 * fs {
        let x: Vec<f64> = samples.iter().map(|&v| v - mean).collect();
        return Ok(hilbert_analytic(&x));
    }

    let f_lo = (center_freq - 0.5 * bandwidth).max(0.0);
    let f_hi = (center_freq + 0.5 * bandwidth).min(0.5 * fs);
    if f_hi <= f_lo {
        return Ok(vec![Complex64::new(0.0, 0.0); n]);
    }

    let fc = f64::midpoint(f_lo, f_hi);
    let half_bw_norm = (0.5 * (f_hi - f_lo) / fs).clamp(1e-6, 0.49);

    let mut eff_order = filter_order.min(((n - 2) / 2).max(4));
    if eff_order % 2 == 1 {
        eff_order += 1;
    }
    let numtaps = eff_order + 1;
    let half = eff_order / 2;
    let h = lowpass_fir(numtaps, half_bw_norm, true);

    let omega = -2.0 * PI * (fc / fs);
    let (step_s, step_c) = omega.sin_cos();
    let step = Complex64::new(step_c, step_s);

    // Ensure radix-4 friendly 5-smooth FFT length (divisible by 4) for peak rustfft speed
    let padded_len = n + 2 * half;
    let conv_len = padded_len + numtaps - 1;
    let n_fft = 4 * next_5smooth(conv_len.div_ceil(4));

    let mut x_buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut car = Complex64::new(1.0, 0.0);
    for i in 0..n {
        if i.trailing_zeros() >= 10 {
            let (s, c) = (omega * (i as f64)).sin_cos();
            car = Complex64::new(c, s);
        }
        let xv = samples[i] - mean;
        x_buf[half + i] = Complex64::new(xv * car.re, xv * car.im);
        car *= step;
    }

    for k in 0..half {
        x_buf[k] = x_buf[half + (half - k)];
        x_buf[half + n + k] = x_buf[half + (n - 2 - k)];
    }

    let h_spec = rfft_real_to_full_spectrum(&h, n_fft);

    fft_forward_in_place(&mut x_buf);
    for (xc, hc) in x_buf.iter_mut().zip(h_spec.iter()) {
        *xc *= *hc;
    }
    fft_inverse_in_place(&mut x_buf);

    let inv_n = 2.0 / (n_fft as f64);
    let valid_start = numtaps - 1;
    let step_conj = step.conj();
    let mut analytic = Vec::with_capacity(n);
    let mut car_pos = Complex64::new(1.0, 0.0);
    for i in 0..n {
        if i.trailing_zeros() >= 10 {
            let (s, c) = (-omega * (i as f64)).sin_cos();
            car_pos = Complex64::new(c, s);
        }
        let fb = x_buf[valid_start + i] * inv_n;
        analytic.push(fb * car_pos);
        car_pos *= step_conj;
    }
    Ok(analytic)
}

/// Compute Antoni (2007) 1/3-Binary Fast Kurtogram in pure Rust.
///
/// # Errors
/// Returns `Err` if input parameters are invalid.
pub fn fast_kurtogram(
    samples: &[f64],
    fs: f64,
    max_level: usize,
    filter_length: usize,
) -> Result<KurtogramOutput, String> {
    let n = samples.len();
    if n < 64 {
        return Err(format!("samples must have at least 64 points, got {n}"));
    }
    if !fs.is_finite() || fs <= 0.0 {
        return Err(format!("fs must be finite and > 0, got {fs}"));
    }
    if filter_length < 4 {
        return Err(format!("filter_length must be >= 4, got {filter_length}"));
    }

    let mean = samples.iter().sum::<f64>() / (n as f64);
    let x: Vec<f64> = samples.iter().map(|&v| v - mean).collect();
    let z0_aos = hilbert_analytic(&x);
    let z0 = SoaComplex::from_complex(&z0_aos);

    let h_proto = lowpass_fir(filter_length, 0.125, false);
    let (hl_re, hl_im) = modulate_fir_reversed_soa(&h_proto, 0.125);

    let g_proto = lowpass_fir(filter_length, 1.0 / 12.0, false);
    let (g0_re, g0_im) = modulate_fir_reversed_soa(&g_proto, 1.0 / 12.0);
    let mut g1_rev_signed = vec![0.0_f64; filter_length];
    for (rev_i, slot) in g1_rev_signed.iter_mut().enumerate() {
        let n_orig = filter_length - 1 - rev_i;
        let sign = if (n_orig & 2) == 0 { 1.0 } else { -1.0 };
        *slot = sign * g_proto[n_orig];
    }

    let min_branch_len = 4 * filter_length;

    let mut level_entries: Vec<(f64, Vec<f64>)> = Vec::new();
    let k0 = complex_spectral_kurtosis_soa(&z0, true);
    level_entries.push((0.0, vec![k0]));

    let mut best_k = if k0.is_nan() { f64::NEG_INFINITY } else { k0 };
    let mut best_level = 0.0_f64;
    let mut best_bw = 0.5 * fs;
    let mut best_cf = 0.25 * fs;
    let mut best_node: Option<SoaComplex> = None;

    let mut current_nodes: Vec<SoaComplex> = vec![z0];

    for k in 0..max_level {
        let mut next_dyadic: Vec<SoaComplex> = Vec::with_capacity(current_nodes.len() * 2);
        let mut dyadic_kurts: Vec<f64> = Vec::with_capacity(current_nodes.len() * 2);
        let mut any_dyadic_valid = false;
        let dyadic_lvl = (k + 1) as f64;
        let dyadic_bw = (0.5 * fs) / ((current_nodes.len() * 2) as f64);

        for (idx_parent, node) in current_nodes.iter().enumerate() {
            if node.len() < min_branch_len {
                next_dyadic.push(SoaComplex::empty());
                next_dyadic.push(SoaComplex::empty());
                dyadic_kurts.push(f64::NAN);
                dyadic_kurts.push(f64::NAN);
                continue;
            }
            let (c_low, c_high) = dyadic_split_symmetric(node, &hl_re, &hl_im, filter_length);
            let k_lo = complex_spectral_kurtosis_soa(&c_low, idx_parent == 0);
            let k_hi = complex_spectral_kurtosis_soa(&c_high, false);

            let col_lo = 2 * idx_parent;
            let col_hi = col_lo + 1;
            if !k_lo.is_nan() {
                any_dyadic_valid = true;
                if k_lo > best_k && !c_low.is_empty() {
                    best_k = k_lo;
                    best_level = dyadic_lvl;
                    best_bw = dyadic_bw;
                    best_cf = ((col_lo as f64) + 0.5) * dyadic_bw;
                    best_node = Some(c_low.clone());
                }
            }
            if !k_hi.is_nan() {
                any_dyadic_valid = true;
                if k_hi > best_k && !c_high.is_empty() {
                    best_k = k_hi;
                    best_level = dyadic_lvl;
                    best_bw = dyadic_bw;
                    best_cf = ((col_hi as f64) + 0.5) * dyadic_bw;
                    best_node = Some(c_high.clone());
                }
            }
            dyadic_kurts.push(k_lo);
            dyadic_kurts.push(k_hi);
            next_dyadic.push(c_low);
            next_dyadic.push(c_high);
        }

        if !any_dyadic_valid {
            break;
        }
        level_entries.push((dyadic_lvl, dyadic_kurts));

        if k + 2 <= max_level {
            let mut ternary_kurts: Vec<f64> = Vec::with_capacity(current_nodes.len() * 3);
            let mut any_ternary_valid = false;
            let tern_lvl = (((k as f64) + 3.0_f64.log2()) * 10.0).round() / 10.0;
            let tern_bw = (0.5 * fs) / ((current_nodes.len() * 3) as f64);

            for (idx_parent, node) in current_nodes.iter().enumerate() {
                if node.len() < min_branch_len {
                    ternary_kurts.extend_from_slice(&[f64::NAN, f64::NAN, f64::NAN]);
                    continue;
                }
                let (c0, c1, c2) =
                    ternary_split_symmetric(node, &g1_rev_signed, &g0_re, &g0_im, filter_length);

                let k_0 = complex_spectral_kurtosis_soa(&c0, idx_parent == 0);
                let k_1 = complex_spectral_kurtosis_soa(&c1, false);
                let k_2 = complex_spectral_kurtosis_soa(&c2, false);

                for (sub, (kv, cv)) in [(k_0, c0), (k_1, c1), (k_2, c2)].into_iter().enumerate() {
                    if !kv.is_nan() {
                        any_ternary_valid = true;
                        if kv > best_k && !cv.is_empty() {
                            best_k = kv;
                            best_level = tern_lvl;
                            best_bw = tern_bw;
                            let col = 3 * idx_parent + sub;
                            best_cf = ((col as f64) + 0.5) * tern_bw;
                            best_node = Some(cv);
                        }
                    }
                    ternary_kurts.push(kv);
                }
            }

            if any_ternary_valid {
                level_entries.push((tern_lvl, ternary_kurts));
            }
        }

        current_nodes = next_dyadic;
    }

    if !best_k.is_finite() {
        best_k = 0.0;
    }

    let n_levels = level_entries.len();
    let max_bands = level_entries
        .iter()
        .map(|(_, v)| v.len())
        .max()
        .unwrap_or(1);
    let mut kurtosis_map = vec![f64::NAN; n_levels * max_bands];
    let mut levels = Vec::with_capacity(n_levels);

    for (row, (lvl, kurts)) in level_entries.into_iter().enumerate() {
        levels.push(lvl);
        for (col, kv) in kurts.into_iter().enumerate() {
            kurtosis_map[row * max_bands + col] = kv;
        }
    }

    let node_analytic = match best_node {
        Some(node) => node.to_complex(),
        None => z0_aos,
    };

    Ok(KurtogramOutput {
        kurtosis_map,
        n_levels,
        max_bands,
        levels,
        best_level,
        best_center_freq: best_cf,
        best_bandwidth: best_bw,
        max_kurtosis: best_k,
        node_analytic,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kurtogram_levels_match_antoni_sequence() {
        let sig: Vec<f64> = (0..4096).map(|i| (f64::from(i) * 0.13).sin()).collect();
        let res = fast_kurtogram(&sig, 1.0, 4, 16).expect("valid kurtogram");
        assert_eq!(res.levels, vec![0.0, 1.0, 1.6, 2.0, 2.6, 3.0, 3.6, 4.0]);
    }
}
