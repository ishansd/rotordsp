//! Computed Order Tracking (COT) angular resampling (`cubic`, `pchip`, `sinc`).

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use std::f64::consts::PI;

/// Interpolation kernel for Computed Order Tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CotMethod {
    /// Not-a-knot cubic spline (exact match to `scipy.interpolate.CubicSpline`).
    Cubic,
    /// Fritsch-Carlson monotone PCHIP (exact match to `scipy.interpolate.PchipInterpolator`).
    Pchip,
    /// Kaiser-windowed Whittaker-Shannon sinc interpolation.
    Sinc,
}

/// Monotonic two-pointer linear interpolation of `time_s(theta)` onto uniform `theta_grid`.
fn interp_theta_to_time(
    theta_start: f64,
    theta_step: f64,
    n_out: usize,
    theta: &[f64],
    time_s: &[f64],
    t_min: f64,
    t_max: f64,
) -> Vec<f64> {
    let mut t_out = Vec::with_capacity(n_out);
    let m = theta.len();
    let mut idx = 0usize;

    for i in 0..n_out {
        let th = theta_start + (i as f64) * theta_step;
        while idx + 2 < m && theta[idx + 1] < th {
            idx += 1;
        }
        let t_val = if th <= theta[0] {
            time_s[0]
        } else if th >= theta[m - 1] {
            time_s[m - 1]
        } else {
            let th0 = theta[idx];
            let th1 = theta[idx + 1];
            let denom = th1 - th0;
            if denom.abs() > 1e-30 {
                let alpha = (th - th0) / denom;
                time_s[idx] + alpha * (time_s[idx + 1] - time_s[idx])
            } else {
                time_s[idx]
            }
        };
        t_out.push(t_val.clamp(t_min, t_max));
    }
    t_out
}

/// Compute exact not-a-knot cubic spline second derivatives `c_i = S''(i)` on uniform grid `x = 0..n-1`.
fn uniform_not_a_knot_second_derivs(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut c = vec![0.0_f64; n];
    if n < 3 {
        return c;
    }
    if n == 3 {
        let d2 = y[0] - 2.0 * y[1] + y[2];
        c[0] = d2;
        c[1] = d2;
        c[2] = d2;
        return c;
    }

    // For uniform spacing h = 1, not-a-knot eliminates c_0 and c_{n-1} directly:
    // c_1 = (y_0 - 2 y_1 + y_2), c_{n-2} = (y_{n-3} - 2 y_{n-2} + y_{n-1}).
    c[1] = y[0] - 2.0 * y[1] + y[2];
    c[n - 2] = y[n - 3] - 2.0 * y[n - 2] + y[n - 1];

    // Interior tridiagonal system for i = 2 .. n - 3:
    // c_{i-1} + 4 c_i + c_{i+1} = 6 * (y_{i-1} - 2 y_i + y_{i+1})
    let m = n.saturating_sub(4);
    if m > 0 {
        let mut rhs = vec![0.0_f64; m];
        for (k, slot) in rhs.iter_mut().enumerate() {
            let i = k + 2;
            *slot = 6.0 * (y[i - 1] - 2.0 * y[i] + y[i + 1]);
        }
        rhs[0] -= c[1];
        rhs[m - 1] -= c[n - 2];

        // Forward Thomas sweep (diagonally dominant: sub=1, diag=4, sup=1)
        let mut cp = vec![0.0_f64; m];
        let mut dp = vec![0.0_f64; m];
        cp[0] = 0.25;
        dp[0] = rhs[0] * 0.25;
        for k in 1..m {
            let denom = 4.0 - cp[k - 1];
            cp[k] = 1.0 / denom;
            dp[k] = (rhs[k] - dp[k - 1]) / denom;
        }
        c[n - 3] = dp[m - 1];
        for k in (0..(m - 1)).rev() {
            c[k + 2] = dp[k] - cp[k] * c[k + 3];
        }
    }

    c[0] = 2.0 * c[1] - c[2];
    c[n - 1] = 2.0 * c[n - 2] - c[n - 3];
    c
}

/// Evaluate uniform-grid cubic spline given values `y` and second derivatives `c`.
fn eval_cubic_uniform(y: &[f64], fs: f64, t_uniform: &[f64]) -> Vec<f64> {
    let n = y.len();
    let c = uniform_not_a_knot_second_derivs(y);
    let max_idx = n - 2;
    let mut out = Vec::with_capacity(t_uniform.len());

    for &t in t_uniform {
        let u = (t * fs).clamp(0.0, (n - 1) as f64);
        let i = (u.floor() as usize).min(max_idx);
        let s = u - (i as f64);
        let omt = 1.0 - s;
        // Standard cubic Hermite-in-second-derivatives formula for h = 1:
        let val = omt * y[i]
            + s * y[i + 1]
            + ((omt * omt * omt - omt) * c[i] + (s * s * s - s) * c[i + 1]) / 6.0;
        out.push(val);
    }
    out
}

/// Compute Fritsch-Carlson PCHIP endpoint slope (matches `scipy.interpolate.PchipInterpolator`).
fn pchip_edge_slope(d0: f64, d1: f64) -> f64 {
    let mut slope = 1.5 * d0 - 0.5 * d1;
    if slope.signum() != d0.signum() {
        slope = 0.0;
    } else if d0.signum() != d1.signum() && slope.abs() > 3.0 * d0.abs() {
        slope = 3.0 * d0;
    }
    slope
}

/// Evaluate uniform-grid PCHIP interpolator.
fn eval_pchip_uniform(y: &[f64], fs: f64, t_uniform: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut m = vec![0.0_f64; n];
    if n == 2 {
        let slope = y[1] - y[0];
        m[0] = slope;
        m[1] = slope;
    } else {
        let deltas: Vec<f64> = (0..(n - 1)).map(|i| y[i + 1] - y[i]).collect();
        for i in 1..(n - 1) {
            let d_prev = deltas[i - 1];
            let d_next = deltas[i];
            if d_prev * d_next > 0.0 {
                // Uniform spacing h_k = h_{k+1} = 1 => harmonic mean: 2 / (1/d_prev + 1/d_next)
                m[i] = (2.0 * d_prev * d_next) / (d_prev + d_next);
            }
        }
        m[0] = pchip_edge_slope(deltas[0], deltas[1]);
        m[n - 1] = pchip_edge_slope(deltas[n - 2], deltas[n - 3]);
    }

    let max_idx = n - 2;
    let mut out = Vec::with_capacity(t_uniform.len());
    for &t in t_uniform {
        let u = (t * fs).clamp(0.0, (n - 1) as f64);
        let i = (u.floor() as usize).min(max_idx);
        let s = u - (i as f64);
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        out.push(h00 * y[i] + h10 * m[i] + h01 * y[i + 1] + h11 * m[i + 1]);
    }
    out
}

/// Modified Bessel function of the first kind `I_0(x)` via power series (double precision).
fn bessel_i0(x: f64) -> f64 {
    let half_x = 0.5 * x;
    let half_x2 = half_x * half_x;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..30 {
        let kf = f64::from(k);
        term *= half_x2 / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Evaluate Kaiser-windowed sinc interpolation (`half_width = 16, beta = 8.0`).
fn eval_sinc_uniform(y: &[f64], fs: f64, t_uniform: &[f64]) -> Vec<f64> {
    const HALF_WIDTH: isize = 16;
    const BETA: f64 = 8.0;
    let norm = bessel_i0(BETA);
    let inv_hw1 = 1.0 / ((HALF_WIDTH + 1) as f64);
    let n = y.len() as isize;
    let mut out = Vec::with_capacity(t_uniform.len());

    for &t in t_uniform {
        let u = t * fs;
        let center = u.round() as isize;
        let mut w_sum = 0.0_f64;
        let mut val_sum = 0.0_f64;

        for off in -HALF_WIDTH..=HALF_WIDTH {
            let idx = center + off;
            if idx < 0 || idx >= n {
                continue;
            }
            let delta = u - (idx as f64);
            let ratio = delta * inv_hw1;
            if ratio.abs() >= 1.0 {
                continue;
            }
            let sinc_val = if delta.abs() < 1e-12 {
                1.0
            } else {
                let x = PI * delta;
                x.sin() / x
            };
            let arg = BETA * (1.0 - ratio * ratio).max(0.0).sqrt();
            let w = sinc_val * (bessel_i0(arg) / norm);
            w_sum += w;
            val_sum += y[idx as usize] * w;
        }

        if w_sum.abs() > 1e-12 {
            out.push(val_sum / w_sum);
        } else {
            let clamped = center.clamp(0, n - 1) as usize;
            out.push(y[clamped]);
        }
    }
    out
}

/// Resample a uniformly sampled signal onto a uniform shaft-angle grid.
///
/// # Errors
/// Returns `Err` on invalid inputs or insufficient revolutions.
pub fn cot_resample(
    samples: &[f64],
    fs: f64,
    speed_time_s: &[f64],
    speed_theta_rad: &[f64],
    samples_per_rev: usize,
    method: CotMethod,
) -> Result<Vec<f64>, String> {
    if samples.len() < 2 {
        return Err("samples must have at least 2 points".to_string());
    }
    if speed_time_s.len() != speed_theta_rad.len() || speed_time_s.len() < 2 {
        return Err("speed_time_s and speed_theta_rad must have equal length >= 2".to_string());
    }
    if samples_per_rev < 2 {
        return Err(format!(
            "samples_per_rev must be >= 2, got {samples_per_rev}"
        ));
    }

    let theta_start = speed_theta_rad[0];
    let theta_end = speed_theta_rad[speed_theta_rad.len() - 1];
    let theta_span = theta_end - theta_start;
    if theta_span <= 0.0 {
        return Err("speed_theta_rad spans zero revolutions".to_string());
    }

    let n_rev = theta_span / (2.0 * PI);
    let n_out = (n_rev * (samples_per_rev as f64)).floor() as usize;
    if n_out < 2 {
        return Err("Insufficient revolutions for requested samples_per_rev".to_string());
    }

    let theta_step = (2.0 * PI) / (samples_per_rev as f64);
    let t_max = ((samples.len() - 1) as f64) / fs;
    let t_uniform = interp_theta_to_time(
        theta_start,
        theta_step,
        n_out,
        speed_theta_rad,
        speed_time_s,
        0.0,
        t_max,
    );

    let resampled = match method {
        CotMethod::Cubic => eval_cubic_uniform(samples, fs, &t_uniform),
        CotMethod::Pchip => eval_pchip_uniform(samples, fs, &t_uniform),
        CotMethod::Sinc => eval_sinc_uniform(samples, fs, &t_uniform),
    };
    Ok(resampled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_reproduces_cubic_polynomial() {
        let y: Vec<f64> = (0..10).map(|i| f64::from(i).powi(3)).collect();
        let t_eval = vec![0.5, 2.25, 6.75, 8.5];
        let out = eval_cubic_uniform(&y, 1.0, &t_eval);
        for (&t, &v) in t_eval.iter().zip(out.iter()) {
            assert!((v - t.powi(3)).abs() < 1e-10, "t={t}, got {v}");
        }
    }
}
