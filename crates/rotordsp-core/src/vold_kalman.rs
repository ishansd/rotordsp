//! Second-generation multi-order Vold-Kalman Filter banded Hermitian SPD & KKT solvers.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use num_complex::Complex64;

fn diff_stencil(filter_poles: usize) -> Result<&'static [f64], String> {
    match filter_poles {
        1 => Ok(&[1.0, -1.0]),
        2 => Ok(&[1.0, -2.0, 1.0]),
        3 => Ok(&[1.0, -3.0, 3.0, -1.0]),
        _ => Err(format!(
            "filter_poles must be 1, 2, or 3, got {filter_poles}"
        )),
    }
}

/// Const-generic specialization of banded HPD Cholesky so LLVM unrolls small bandwidths (`kd <= 6`).
fn solve_hpd_banded_const<const KD: usize>(
    ab: &mut [Complex64],
    rhs: &mut [Complex64],
    dim: usize,
) -> Result<(), String> {
    let stride = KD + 1;

    for j in 0..dim {
        let j_base = j * stride;
        let diag = ab[j_base].re;
        if diag <= 1e-30 || !diag.is_finite() {
            return Err(format!("Banded Cholesky failed at pivot {j} (diag={diag})"));
        }
        let inv_l = 1.0 / diag.sqrt();
        ab[j_base] = Complex64::new(inv_l, 0.0);

        let imax = KD.min(dim - 1 - j);
        let (left, right) = ab.split_at_mut(j_base + stride);
        let col_j = &mut left[j_base..(j_base + stride)];
        for v in &mut col_j[1..=imax] {
            *v *= inv_l;
        }

        for k in 1..=imax {
            let l_cj_conj = col_j[k].conj();
            let c_off = (k - 1) * stride;
            let col_c = &mut right[c_off..=(c_off + imax - k)];
            let src = &col_j[k..=imax];
            for (dst, &s) in col_c.iter_mut().zip(src.iter()) {
                *dst -= s * l_cj_conj;
            }
        }
    }

    for j in 0..dim {
        let j_base = j * stride;
        let y_j = rhs[j] * ab[j_base].re;
        rhs[j] = y_j;
        let imax = KD.min(dim - 1 - j);
        let col_j = &ab[(j_base + 1)..=(j_base + imax)];
        let dst = &mut rhs[(j + 1)..=(j + imax)];
        for (r_val, &l_val) in dst.iter_mut().zip(col_j.iter()) {
            *r_val -= l_val * y_j;
        }
    }

    for j in (0..dim).rev() {
        let j_base = j * stride;
        let imax = KD.min(dim - 1 - j);
        let col_j = &ab[(j_base + 1)..=(j_base + imax)];
        let tail = &rhs[(j + 1)..=(j + imax)];
        let mut sum = rhs[j];
        for (&l_val, &x_val) in col_j.iter().zip(tail.iter()) {
            sum -= l_val.conj() * x_val;
        }
        rhs[j] = sum * ab[j_base].re;
    }

    Ok(())
}

/// Solve lower-banded Hermitian Positive-Definite system `H * x = b` in place via Cholesky `L L^H`.
///
/// Storage: `ab[col * (kd + 1) + offset] = H[col + offset, col]` for `0 <= offset <= kd`.
/// Stores `1 / L_{j,j}` on the diagonal after factorization so forward and back substitution
/// perform zero floating-point divisions.
fn solve_hpd_banded(
    ab: &mut [Complex64],
    rhs: &mut [Complex64],
    dim: usize,
    kd: usize,
) -> Result<(), String> {
    match kd {
        1 => return solve_hpd_banded_const::<1>(ab, rhs, dim),
        2 => return solve_hpd_banded_const::<2>(ab, rhs, dim),
        3 => return solve_hpd_banded_const::<3>(ab, rhs, dim),
        4 => return solve_hpd_banded_const::<4>(ab, rhs, dim),
        6 => return solve_hpd_banded_const::<6>(ab, rhs, dim),
        _ => {}
    }
    let stride = kd + 1;

    // 1. In-place Cholesky factorization H = L L^H
    for j in 0..dim {
        let j_base = j * stride;
        let diag = ab[j_base].re;
        if diag <= 1e-30 || !diag.is_finite() {
            return Err(format!("Banded Cholesky failed at pivot {j} (diag={diag})"));
        }
        let inv_l = 1.0 / diag.sqrt();
        ab[j_base] = Complex64::new(inv_l, 0.0);

        let imax = kd.min(dim - 1 - j);
        let (left, right) = ab.split_at_mut(j_base + stride);
        let col_j = &mut left[j_base..(j_base + stride)];
        for v in &mut col_j[1..=imax] {
            *v *= inv_l;
        }

        // Rank-1 update of trailing lower band columns c = j + 1 ..= j + imax
        for k in 1..=imax {
            let l_cj_conj = col_j[k].conj();
            let c_off = (k - 1) * stride;
            let col_c = &mut right[c_off..=(c_off + imax - k)];
            let src = &col_j[k..=imax];
            for (dst, &s) in col_c.iter_mut().zip(src.iter()) {
                *dst -= s * l_cj_conj;
            }
        }
    }

    // 2. Forward substitution: L y = b
    for j in 0..dim {
        let j_base = j * stride;
        let y_j = rhs[j] * ab[j_base].re;
        rhs[j] = y_j;
        let imax = kd.min(dim - 1 - j);
        let col_j = &ab[(j_base + 1)..=(j_base + imax)];
        let dst = &mut rhs[(j + 1)..=(j + imax)];
        for (r_val, &l_val) in dst.iter_mut().zip(col_j.iter()) {
            *r_val -= l_val * y_j;
        }
    }

    // 3. Back substitution: L^H x = y
    for j in (0..dim).rev() {
        let j_base = j * stride;
        let imax = kd.min(dim - 1 - j);
        let col_j = &ab[(j_base + 1)..=(j_base + imax)];
        let tail = &rhs[(j + 1)..=(j + imax)];
        let mut sum = rhs[j];
        for (&l_val, &x_val) in col_j.iter().zip(tail.iter()) {
            sum -= l_val.conj() * x_val;
        }
        rhs[j] = sum * ab[j_base].re;
    }

    Ok(())
}

/// Solve general complex banded system `A x = b` via Gaussian elimination with partial pivoting.
///
/// Storage: `ab[col * ldab + (kl + ku + row - col)] = A[row, col]` where `ldab = 2 * kl + ku + 1`.
fn solve_banded_lu(
    ab: &mut [Complex64],
    rhs: &mut [Complex64],
    dim: usize,
    kl: usize,
    ku: usize,
) -> Result<(), String> {
    let ldab = 2 * kl + ku + 1;
    let diag_off = kl + ku;

    for j in 0..dim {
        let row_hi = (j + kl).min(dim - 1);
        let col_hi = (j + kl + ku).min(dim - 1);

        // Partial pivoting within column j
        let mut piv_row = j;
        let mut piv_norm = ab[j * ldab + diag_off].norm_sqr();
        for i in (j + 1)..=row_hi {
            let v_norm = ab[j * ldab + diag_off + i - j].norm_sqr();
            if v_norm > piv_norm {
                piv_norm = v_norm;
                piv_row = i;
            }
        }
        if piv_norm <= 1e-60 || !piv_norm.is_finite() {
            return Err(format!("Singular pivot at column {j} in banded KKT LU"));
        }

        // Swap rows j and piv_row across active columns c = j ..= col_hi
        if piv_row != j {
            for c in j..=col_hi {
                let idx1 = c * ldab + (diag_off + j - c);
                let idx2 = c * ldab + (diag_off + piv_row - c);
                ab.swap(idx1, idx2);
            }
            rhs.swap(j, piv_row);
        }

        let pivot = ab[j * ldab + diag_off];
        let inv_pivot = Complex64::new(1.0, 0.0) / pivot;

        for i in (j + 1)..=row_hi {
            let mult = ab[j * ldab + diag_off + i - j] * inv_pivot;
            if mult.re == 0.0 && mult.im == 0.0 {
                continue;
            }
            for c in (j + 1)..=col_hi {
                let u_jc = ab[c * ldab + (diag_off + j - c)];
                let idx_ic = c * ldab + (diag_off + i - c);
                ab[idx_ic] -= mult * u_jc;
            }
            rhs[i] -= mult * rhs[j];
        }
    }

    // Back substitution
    for j in (0..dim).rev() {
        let col_hi = (j + kl + ku).min(dim - 1);
        let mut sum = rhs[j];
        for c in (j + 1)..=col_hi {
            sum -= ab[c * ldab + (diag_off + j - c)] * rhs[c];
        }
        rhs[j] = sum / ab[j * ldab + diag_off];
    }

    Ok(())
}

/// Solve the coupled multi-order VKF system, returning flattened row-major `(m_total, n)` envelopes.
///
/// `phases` has row-major shape `(m_total, n)` (`phases[k * n + t]`).
/// Automatically selects direct banded Hermitian Cholesky when `max(r_weights) <= 1e6`
/// and the un-squared banded KKT system when `max(r_weights) > 1e6`.
///
/// # Errors
/// Returns `Err` on invalid shapes or numerical failure.
pub fn vold_kalman_solve(
    y: &[f64],
    phases: &[f64],
    m_total: usize,
    r_weights: &[f64],
    filter_poles: usize,
) -> Result<Vec<Complex64>, String> {
    let n = y.len();
    if m_total == 0 || n < 2 || phases.len() != m_total * n || r_weights.len() != m_total {
        return Err("Invalid VKF input dimensions".to_string());
    }
    let d_coeffs = diff_stencil(filter_poles)?;
    let p = filter_poles;

    // Precompute complex carriers c_k(t) = exp(j * phases[k * n + t])
    let mut carriers = Vec::with_capacity(m_total * n);
    for &ph in phases {
        let (s, c) = ph.sin_cos();
        carriers.push(Complex64::new(c, s));
    }

    let max_r = r_weights.iter().copied().fold(0.0_f64, f64::max);
    if max_r <= 5e6 {
        // Direct lower-banded HPD Cholesky
        let dim = m_total * n;
        let kd = p * m_total;
        let stride = kd + 1;
        let mut ab = vec![Complex64::new(0.0, 0.0); dim * stride];
        let mut rhs = vec![Complex64::new(0.0, 0.0); dim];

        // 1. Data block A^H A and RHS = A^H y
        for t in 0..n {
            let base = t * m_total;
            let yt = y[t];
            for k in 0..m_total {
                let ck = carriers[k * n + t];
                let col = base + k;
                ab[col * stride] = Complex64::new(1.0 + 1e-12, 0.0);
                rhs[col] = ck.conj() * yt;
                for l_idx in (k + 1)..m_total {
                    let cl = carriers[l_idx * n + t];
                    ab[col * stride + (l_idx - k)] = cl.conj() * ck;
                }
            }
        }

        // 2. Structural smoothness blocks r_k^2 * D_p^T D_p
        let n_rows = n.saturating_sub(p);
        for (a, &da) in d_coeffs.iter().enumerate() {
            for (b, &db) in d_coeffs.iter().enumerate().take(a + 1) {
                let coeff = da * db;
                let row_off = (a - b) * m_total;
                for (k, &rk) in r_weights.iter().enumerate() {
                    let weight = rk * rk * coeff;
                    for s in 0..n_rows {
                        let col = (s + b) * m_total + k;
                        ab[col * stride + row_off].re += weight;
                    }
                }
            }
        }

        solve_hpd_banded(&mut ab, &mut rhs, dim, kd)?;

        // De-interleave [t * m_total + k] -> [k * n + t]
        let mut out = vec![Complex64::new(0.0, 0.0); m_total * n];
        for t in 0..n {
            let base = t * m_total;
            for k in 0..m_total {
                out[k * n + t] = rhs[base + k];
            }
        }
        Ok(out)
    } else {
        // Un-squared interleaved banded KKT solver for narrowband high-pole systems
        let stride_u = 2 * m_total;
        let dim = stride_u * n;
        let kl = p * stride_u + m_total;
        let ku = p * stride_u + m_total;
        let ldab = 2 * kl + ku + 1;
        let diag_off = kl + ku;

        let mut ab = vec![Complex64::new(0.0, 0.0); dim * ldab];
        let mut rhs = vec![Complex64::new(0.0, 0.0); dim];

        let mut add_entry = |row: usize, col: usize, val: Complex64| {
            let idx = col * ldab + (diag_off + row - col);
            ab[idx] += val;
        };

        // 1. Data block (a, a) and auxiliary block (v, v) = -I
        for t in 0..n {
            let base = t * stride_u;
            let yt = y[t];
            for k in 0..m_total {
                let ck = carriers[k * n + t];
                let idx_k = base + k;
                add_entry(idx_k, idx_k, Complex64::new(1.0 + 1e-12, 0.0));
                rhs[idx_k] = ck.conj() * yt;
                for l_idx in (k + 1)..m_total {
                    let cl = carriers[l_idx * n + t];
                    let cross = cl.conj() * ck;
                    let idx_l = base + l_idx;
                    add_entry(idx_l, idx_k, cross);
                    add_entry(idx_k, idx_l, cross.conj());
                }
                let idx_v = base + m_total + k;
                add_entry(idx_v, idx_v, Complex64::new(-1.0, 0.0));
            }
        }

        // 2. Coupling blocks r_k * D_p and r_k * D_p^T
        let n_rows = n.saturating_sub(p);
        for (k, &rk) in r_weights.iter().enumerate() {
            for s in 0..n_rows {
                let row_v = s * stride_u + m_total + k;
                for (q, &dq) in d_coeffs.iter().enumerate() {
                    let val = Complex64::new(rk * dq, 0.0);
                    let col_a = (s + q) * stride_u + k;
                    add_entry(row_v, col_a, val);
                    add_entry(col_a, row_v, val);
                }
            }
        }

        solve_banded_lu(&mut ab, &mut rhs, dim, kl, ku)?;

        let mut out = vec![Complex64::new(0.0, 0.0); m_total * n];
        for t in 0..n {
            let base = t * stride_u;
            for k in 0..m_total {
                out[k * n + t] = rhs[base + k];
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn extracts_constant_order_amplitude() {
        let n = 1000;
        let fs = 1000.0;
        let phases: Vec<f64> = (0..n).map(|i| 2.0 * PI * 40.0 * (i as f64) / fs).collect();
        let y: Vec<f64> = phases.iter().map(|&ph| 3.0 * ph.cos()).collect();
        let env = vold_kalman_solve(&y, &phases, 1, &[50.0], 2).expect("valid vkf");
        let amp = 2.0 * env[n / 2].norm();
        assert!((amp - 3.0).abs() < 0.05, "expected ~3.0, got {amp}");
    }
}
