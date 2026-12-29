//! `PyO3` extension module exposing `rotordsp-core` to Python with zero-copy `NumPy` views.

#![forbid(unsafe_code)]
#![allow(clippy::needless_pass_by_value)]

use num_complex::Complex64;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use rotordsp_core::cot::CotMethod;

/// Return the compiled `rotordsp-core` crate version.
#[pyfunction]
fn core_version() -> &'static str {
    rotordsp_core::core_version()
}

/// Computed Order Tracking angular resampling (`cubic`, `pchip`, `sinc`).
#[pyfunction]
fn cot_resample<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'py, f64>,
    fs: f64,
    speed_time_s: PyReadonlyArray1<'py, f64>,
    speed_theta_rad: PyReadonlyArray1<'py, f64>,
    samples_per_rev: usize,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cot_method = match method {
        "cubic" => CotMethod::Cubic,
        "pchip" => CotMethod::Pchip,
        "sinc" => CotMethod::Sinc,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown COT method '{method}'"
            )))
        }
    };
    let sample_slice = samples.as_slice()?;
    let time_slice = speed_time_s.as_slice()?;
    let theta_slice = speed_theta_rad.as_slice()?;

    let out = py
        .detach(|| {
            rotordsp_core::cot::cot_resample(
                sample_slice,
                fs,
                time_slice,
                theta_slice,
                samples_per_rev,
                cot_method,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
}

/// Borghesani Cepstrum Pre-Whitening.
#[pyfunction]
fn cepstrum_prewhiten<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'py, f64>,
    eps_rel: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s_slice = samples.as_slice()?;
    let out = py.detach(|| rotordsp_core::whitening::cepstrum_prewhiten(s_slice, eps_rel));
    Ok(out.into_pyarray(py))
}

/// Order-domain Time Synchronous Average (TSA) residual.
#[pyfunction]
fn tsa_residual<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'py, f64>,
    samples_per_rev: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let s_slice = samples.as_slice()?;
    let out = py
        .detach(|| rotordsp_core::whitening::tsa_residual(s_slice, samples_per_rev))
        .map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
}

/// Full-rate zero-phase complex bandpass analytic extraction.
#[pyfunction]
fn extract_kurtogram_band<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'py, f64>,
    fs: f64,
    center_freq: f64,
    bandwidth: f64,
    filter_order: usize,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let s_slice = samples.as_slice()?;
    let out = py
        .detach(|| {
            rotordsp_core::kurtogram::extract_kurtogram_band(
                s_slice,
                fs,
                center_freq,
                bandwidth,
                filter_order,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
}

type KurtogramPyTuple<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    f64,
    f64,
    Bound<'py, PyArray1<Complex64>>,
);

/// Antoni 1/3-Binary Fast Kurtogram.
#[pyfunction]
fn fast_kurtogram<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray1<'py, f64>,
    fs: f64,
    max_level: usize,
    filter_length: usize,
) -> PyResult<KurtogramPyTuple<'py>> {
    let s_slice = samples.as_slice()?;
    let res = py
        .detach(|| rotordsp_core::kurtogram::fast_kurtogram(s_slice, fs, max_level, filter_length))
        .map_err(PyValueError::new_err)?;

    let kmap_1d = res.kurtosis_map.into_pyarray(py);
    let kmap_2d = kmap_1d.reshape([res.n_levels, res.max_bands])?;
    Ok((
        kmap_2d,
        res.levels.into_pyarray(py),
        res.best_level,
        res.best_center_freq,
        res.best_bandwidth,
        res.max_kurtosis,
        res.node_analytic.into_pyarray(py),
    ))
}

/// Second-generation multi-order Vold-Kalman Filter solver.
#[pyfunction]
fn vold_kalman_solve<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    phases: PyReadonlyArray2<'py, f64>,
    r_weights: PyReadonlyArray1<'py, f64>,
    filter_poles: usize,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let shape = phases.shape();
    let m_total = shape[0];
    let n = shape[1];
    let y_slice = y.as_slice()?;
    let ph_slice = phases.as_slice()?;
    let r_slice = r_weights.as_slice()?;

    let out = py
        .detach(|| {
            rotordsp_core::vold_kalman::vold_kalman_solve(
                y_slice,
                ph_slice,
                m_total,
                r_slice,
                filter_poles,
            )
        })
        .map_err(PyValueError::new_err)?;
    let arr_1d = out.into_pyarray(py);
    arr_1d.reshape([m_total, n])
}

/// Viterbi DP ridge tracker over normalized log-STFT `(n_freq, n_frames)`.
#[pyfunction]
fn viterbi_ridge<'py>(
    py: Python<'py>,
    s_norm: PyReadonlyArray2<'py, f64>,
    trans_weight: f64,
    max_bin_jump: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let shape = s_norm.shape();
    let n_freq = shape[0];
    let n_frames = shape[1];
    let s_slice = s_norm.as_slice()?;

    let path = py
        .detach(|| {
            rotordsp_core::viterbi::viterbi_ridge(
                s_slice,
                n_freq,
                n_frames,
                trans_weight,
                max_bin_jump,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(path.into_pyarray(py))
}

/// Native Rust extension module imported as `rotordsp._rotordsp_rs`.
#[pymodule(name = "_rotordsp_rs")]
fn rotordsp_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(cot_resample, m)?)?;
    m.add_function(wrap_pyfunction!(cepstrum_prewhiten, m)?)?;
    m.add_function(wrap_pyfunction!(tsa_residual, m)?)?;
    m.add_function(wrap_pyfunction!(extract_kurtogram_band, m)?)?;
    m.add_function(wrap_pyfunction!(fast_kurtogram, m)?)?;
    m.add_function(wrap_pyfunction!(vold_kalman_solve, m)?)?;
    m.add_function(wrap_pyfunction!(viterbi_ridge, m)?)?;
    Ok(())
}
