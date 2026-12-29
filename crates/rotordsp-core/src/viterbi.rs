//! Viterbi dynamic-programming ridge tracker for tacholess IAS estimation.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

/// Track the optimal smooth frequency ridge through a normalized log-STFT matrix.
///
/// `s_norm` is laid out in row-major order with shape `(n_freq, n_frames)`:
/// `s_norm[f * n_frames + k]`.
///
/// # Errors
/// Returns `Err` if dimensions do not match `s_norm.len()` or are empty.
pub fn viterbi_ridge(
    s_norm: &[f64],
    n_freq: usize,
    n_frames: usize,
    trans_weight: f64,
    max_bin_jump: usize,
) -> Result<Vec<i64>, String> {
    if n_freq == 0 || n_frames == 0 || s_norm.len() != n_freq * n_frames {
        return Err(format!(
            "Invalid s_norm dimensions ({n_freq}, {n_frames}) for len {}",
            s_norm.len()
        ));
    }

    // Precompute transition penalties for |d| in 0..=max_bin_jump
    let jump = max_bin_jump.min(n_freq.saturating_sub(1));
    let penalties: Vec<f64> = (0..=jump)
        .map(|d| trans_weight * (d as f64) * (d as f64))
        .collect();

    let mut prev_dp = vec![0.0_f64; n_freq];
    let mut curr_dp = vec![0.0_f64; n_freq];
    let mut backptr = vec![0usize; n_freq * n_frames];

    for f in 0..n_freq {
        prev_dp[f] = -s_norm[f * n_frames];
    }

    for k in 1..n_frames {
        for f in 0..n_freq {
            let p_lo = f.saturating_sub(jump);
            let p_hi = (f + jump).min(n_freq - 1);
            let mut best_cost = f64::INFINITY;
            let mut best_prev = p_lo;

            for (p, &prev_val) in prev_dp[p_lo..=p_hi].iter().enumerate() {
                let prev_idx = p_lo + p;
                let dist = f.abs_diff(prev_idx);
                let cand = prev_val + penalties[dist];
                if cand < best_cost {
                    best_cost = cand;
                    best_prev = prev_idx;
                }
            }
            curr_dp[f] = -s_norm[f * n_frames + k] + best_cost;
            backptr[k * n_freq + f] = best_prev;
        }
        std::mem::swap(&mut prev_dp, &mut curr_dp);
    }

    // Backtrack from best terminal state
    let mut best_last = 0usize;
    let mut best_last_cost = f64::INFINITY;
    for (f, &val) in prev_dp.iter().enumerate() {
        if val < best_last_cost {
            best_last_cost = val;
            best_last = f;
        }
    }

    let mut path = vec![0i64; n_frames];
    let mut curr = best_last;
    path[n_frames - 1] = curr as i64;
    for k in (1..n_frames).rev() {
        curr = backptr[k * n_freq + curr];
        path[k - 1] = curr as i64;
    }

    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::viterbi_ridge;

    #[test]
    fn tracks_diagonal_ridge() {
        let n_freq = 20;
        let n_frames = 10;
        let mut s_norm = vec![0.0; n_freq * n_frames];
        for k in 0..n_frames {
            s_norm[(3 + k) * n_frames + k] = 10.0;
        }
        let path = viterbi_ridge(&s_norm, n_freq, n_frames, 0.5, 3).expect("valid viterbi");
        for (k, &idx) in path.iter().enumerate() {
            assert_eq!(idx, (3 + k) as i64);
        }
    }
}
