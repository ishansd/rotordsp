"""Offline unit tests for rotordsp.datasets loaders, parsers, and lazy viz imports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from rotordsp.datasets import (
    cache_dir,
    iter_paderborn_records,
    iter_uottawa_records,
    load_signal,
    parse_paderborn_label,
    parse_uottawa_filename,
)


def test_load_signal_roundtrips_npy_npz_csv_mat(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(7))
    data = rng.normal(0.0, 1.0, size=256)

    p_npy = tmp_path / "sig.npy"
    np.save(p_npy, data)
    assert np.allclose(load_signal(p_npy, fs=1000.0).samples, data)

    p_npz = tmp_path / "sig.npz"
    np.savez(p_npz, acc=data)
    assert np.allclose(load_signal(p_npz, fs=1000.0, key="acc").samples, data)

    p_csv = tmp_path / "sig.csv"
    np.savetxt(p_csv, np.column_stack([data, data * 2.0]), delimiter=",")
    assert np.allclose(load_signal(p_csv, fs=1000.0, column=1).samples, data * 2.0, atol=1e-6)

    p_mat = tmp_path / "sig.mat"
    savemat(str(p_mat), {"Channel_1": data})
    assert np.allclose(load_signal(p_mat, fs=1000.0, key="Channel_1").samples, data)


def test_dataset_filename_parsers() -> None:
    assert parse_uottawa_filename("H-A-1.mat") == ("healthy", "increasing")
    assert parse_uottawa_filename("I-C-2.mat") == ("BPFI", "up_down")
    assert parse_uottawa_filename("O-D-3.mat") == ("BPFO", "down_up")
    assert parse_uottawa_filename("B-B-1.mat") == ("BSF", "decreasing")
    assert parse_uottawa_filename("C-A-1.mat") == ("combined", "increasing")

    assert parse_paderborn_label("K001") == "healthy"
    assert parse_paderborn_label("KA04") == "BPFO"
    assert parse_paderborn_label("KI14") == "BPFI"
    assert parse_paderborn_label("KB23") == "combined"


def test_missing_dataset_raises_actionable_instructions(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_uottawa"
    with pytest.raises(FileNotFoundError, match=r"10\.17632/v43hmbwxpm\.2"):
        iter_uottawa_records(root=empty_dir)
    with pytest.raises(FileNotFoundError, match="paderborn"):
        iter_paderborn_records(root=tmp_path / "empty_paderborn")


def test_cache_dir_respects_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROTORDSP_CACHE_DIR", str(tmp_path))
    assert cache_dir("uottawa") == tmp_path / "uottawa"


def test_uottawa_loader_parses_local_mat_directory(tmp_path: Path) -> None:
    rng = np.random.Generator(np.random.PCG64(11))
    savemat(
        str(tmp_path / "O-A-1.mat"),
        {"Channel_1": rng.normal(0.0, 1.0, size=512), "Channel_2": np.sin(np.linspace(0, 50, 512))},
    )
    recs = iter_uottawa_records(root=tmp_path)
    assert len(recs) == 1
    assert recs[0].label == "BPFO"
    assert recs[0].speed_regime == "increasing"
    assert recs[0].pulses_per_rev == 1024
    assert recs[0].encoder is not None


def test_viz_module_imports_lazily_without_matplotlib() -> None:
    import rotordsp.viz as viz

    assert hasattr(viz, "plot_kurtogram")
    assert hasattr(viz, "plot_envelope_spectrum")
    assert hasattr(viz, "plot_rpm_order_map")
    assert hasattr(viz, "plot_diagnosis_summary")
