//! Pure Rust DSP core for `rotordsp`.
//!
//! Decoupled from Python so the same core math can target both `PyO3` bindings
//! and future embedded/C-ABI deployments.

#![forbid(unsafe_code)]

pub mod cot;
pub mod kurtogram;
pub mod viterbi;
pub mod vold_kalman;
pub mod whitening;

/// Library version string matching the Cargo package version.
#[must_use]
pub const fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::core_version;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(core_version(), "");
    }
}
