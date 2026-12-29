//! `PyO3` extension module exposing `rotordsp-core` to Python.

#![forbid(unsafe_code)]

use pyo3::prelude::*;

/// Return the compiled `rotordsp-core` crate version.
#[pyfunction]
fn core_version() -> &'static str {
    rotordsp_core::core_version()
}

/// Native Rust extension module imported as `rotordsp._rotordsp_rs`.
#[pymodule(name = "_rotordsp_rs")]
fn rotordsp_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    Ok(())
}
