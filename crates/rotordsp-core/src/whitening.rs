//! Cepstrum Pre-Whitening (CPW), Hilbert analytic signal, and TSA residual.

#![allow(clippy::cast_precision_loss)]

use std::cell::RefCell;

use num_complex::Complex64;
use realfft::RealFftPlanner;
use rustfft::FftPlanner;

thread_local! {
    static COMPLEX_PLANNER: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
    static REAL_PLANNER: RefCell<RealFftPlanner<f64>> = RefCell::new(RealFftPlanner::new());
}

/// Execute a forward complex FFT using the thread-local cached planner.
pub(crate) fn fft_forward_in_place(buf: &mut [Complex64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let fft = COMPLEX_PLANNER.with(|p| p.borrow_mut().plan_fft_forward(n));
    fft.process(buf);
}

/// Execute an inverse complex FFT (unnormalized) using the thread-local cached planner.
pub(crate) fn fft_inverse_in_place(buf: &mut [Complex64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let fft = COMPLEX_PLANNER.with(|p| p.borrow_mut().plan_fft_inverse(n));
    fft.process(buf);
}

/// Compute the full complex spectrum of a real zero-padded slice of length `n_fft` using `realfft`.
pub(crate) fn rfft_real_to_full_spectrum(real_data: &[f64], n_fft: usize) -> Vec<Complex64> {
    let r2c = REAL_PLANNER.with(|p| p.borrow_mut().plan_fft_forward(n_fft));
    let mut indata = vec![0.0_f64; n_fft];
    indata[..real_data.len()].copy_from_slice(real_data);
    let mut half_spec = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let _ = r2c.process_with_scratch(&mut indata, &mut half_spec, &mut scratch);

    let mut full = vec![Complex64::new(0.0, 0.0); n_fft];
    let rlen = half_spec.len();
    full[..rlen].copy_from_slice(&half_spec);
    for k in 1..=(n_fft - rlen) {
        full[n_fft - k] = half_spec[k].conj();
    }
    full
}

/// Return the smallest 5-smooth integer (`2^a * 3^b * 5^c`) >= `n`.
///
/// Matches `rotordsp.whitening._next_5smooth` identically so zero-padded FFT
/// lengths agree between Python and Rust.
#[must_use]
pub fn next_5smooth(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut best = n.next_power_of_two();
    let mut p5 = 1usize;
    while p5 < best {
        let mut p35 = p5;
        while p35 < best {
            let q = n.div_ceil(p35);
            let p2 = if q > 1 { q.next_power_of_two() } else { 1 };
            let cand = p2.saturating_mul(p35);
            if cand < best {
                best = cand;
            }
            match p35.checked_mul(3) {
                Some(v) => p35 = v,
                None => break,
            }
        }
        match p5.checked_mul(5) {
            Some(v) => p5 = v,
            None => break,
        }
    }
    best
}

/// Compute the discrete Hilbert analytic signal of a real slice using cached real+complex FFT.
#[must_use]
pub fn hilbert_analytic(samples: &[f64]) -> Vec<Complex64> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }

    // Use real-to-complex forward FFT (2x faster than full complex FFT)
    let r2c = REAL_PLANNER.with(|p| p.borrow_mut().plan_fft_forward(n));
    let mut indata = samples.to_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let _ = r2c.process_with_scratch(&mut indata, &mut spectrum, &mut scratch);

    let mut buf = vec![Complex64::new(0.0, 0.0); n];
    buf[0] = spectrum[0];
    if n % 2 == 0 {
        let half = n / 2;
        for (dst, &src) in buf[1..half].iter_mut().zip(&spectrum[1..half]) {
            *dst = src * 2.0;
        }
        buf[half] = spectrum[half];
    } else {
        let half = n.div_ceil(2);
        for (dst, &src) in buf[1..half].iter_mut().zip(&spectrum[1..half]) {
            *dst = src * 2.0;
        }
    }

    fft_inverse_in_place(&mut buf);
    let inv_n = 1.0 / (n as f64);
    for c in &mut buf {
        *c *= inv_n;
    }
    buf
}

/// Borghesani (2013) Cepstrum Pre-Whitening: `irfft(X / (|X| + eps_rel * max|X|))`.
#[must_use]
pub fn cepstrum_prewhiten(samples: &[f64], eps_rel: f64) -> Vec<f64> {
    let n = samples.len();
    if n < 2 {
        return vec![0.0; n];
    }

    let mean = samples.iter().sum::<f64>() / (n as f64);
    let n_fft = next_5smooth(n);

    let (r2c, c2r) = REAL_PLANNER.with(|p| {
        let mut planner = p.borrow_mut();
        (
            planner.plan_fft_forward(n_fft),
            planner.plan_fft_inverse(n_fft),
        )
    });

    let mut indata = vec![0.0_f64; n_fft];
    for (dst, &src) in indata.iter_mut().zip(samples.iter()) {
        *dst = src - mean;
    }

    let mut spec = r2c.make_output_vec();
    let mut scratch_fwd = r2c.make_scratch_vec();
    let _ = r2c.process_with_scratch(&mut indata, &mut spec, &mut scratch_fwd);

    let mut max_mag_sq = 0.0_f64;
    for c in &spec {
        let m2 = c.norm_sqr();
        if m2 > max_mag_sq {
            max_mag_sq = m2;
        }
    }
    let max_mag = max_mag_sq.sqrt();
    if max_mag <= 0.0 {
        return vec![0.0; n];
    }

    let floor = eps_rel * max_mag;
    for c in &mut spec {
        let denom = c.norm() + floor;
        *c /= denom;
    }
    // RealFFT inverse requires strictly real DC and Nyquist bins
    spec[0].im = 0.0;
    if n_fft % 2 == 0 {
        if let Some(last) = spec.last_mut() {
            last.im = 0.0;
        }
    }

    let mut out_full = c2r.make_output_vec();
    let mut scratch_inv = c2r.make_scratch_vec();
    let _ = c2r.process_with_scratch(&mut spec, &mut out_full, &mut scratch_inv);

    let inv_n = 1.0 / (n_fft as f64);
    out_full.truncate(n);
    for v in &mut out_full {
        *v *= inv_n;
    }
    out_full
}

/// Order-domain Time Synchronous Average (TSA) residual.
///
/// # Errors
/// Returns `Err` if `samples_per_rev < 2` or fewer than 2 complete revolutions exist.
pub fn tsa_residual(samples: &[f64], samples_per_rev: usize) -> Result<Vec<f64>, String> {
    if samples_per_rev < 2 {
        return Err(format!(
            "samples_per_rev must be >= 2, got {samples_per_rev}"
        ));
    }
    let n = samples.len();
    let n_complete = n / samples_per_rev;
    if n_complete < 2 {
        return Err(format!(
            "tsa_residual requires at least 2 complete revolutions; got {n_complete}"
        ));
    }

    let mut tsa_mean = vec![0.0_f64; samples_per_rev];
    for rev in 0..n_complete {
        let base = rev * samples_per_rev;
        for (dst, &src) in tsa_mean
            .iter_mut()
            .zip(&samples[base..base + samples_per_rev])
        {
            *dst += src;
        }
    }
    let inv_rev = 1.0 / (n_complete as f64);
    for v in &mut tsa_mean {
        *v *= inv_rev;
    }

    let mut out = vec![0.0_f64; n];
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = samples[i] - tsa_mean[i % samples_per_rev];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_smooth_values() {
        assert_eq!(next_5smooth(1), 1);
        assert_eq!(next_5smooth(1009), 1024);
        assert_eq!(next_5smooth(50_000), 50_000);
    }

    #[test]
    fn cpw_handles_zero_signal() {
        let out = cepstrum_prewhiten(&[0.0; 128], 1e-12);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tsa_strips_periodic_component() {
        let spr = 32;
        let n = spr * 10;
        let sig: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * (i % spr) as f64 / spr as f64).sin())
            .collect();
        let res = tsa_residual(&sig, spr).expect("valid TSA");
        assert!(res.iter().all(|&v| v.abs() < 1e-12));
    }
}
