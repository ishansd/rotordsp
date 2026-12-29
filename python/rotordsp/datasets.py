"""Lazy cached dataset loaders and standard vibration file I/O (.npy, .npz, .csv, .mat).

Never commits raw dataset binaries to Git. All benchmark archives live under a
local cache directory (default ``~/.cache/rotordsp`` or ``$ROTORDSP_CACHE_DIR``).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat

from rotordsp.kinematics import ER16K, SKF_6203, SKF_6205_2RS
from rotordsp.types import BearingGeometry, VibrationSignal

__all__ = [
    "DATASET_INFO",
    "DatasetRecord",
    "cache_dir",
    "iter_paderborn_records",
    "iter_uottawa_records",
    "load_mat_arrays",
    "load_signal",
    "parse_paderborn_label",
    "parse_uottawa_filename",
    "stream_uottawa_records",
]

DatasetName = Literal["uottawa", "paderborn", "cwru", "mfpt", "ims"]

DATASET_INFO: dict[str, dict[str, str]] = {
    "uottawa": {
        "title": "uOttawa Bearing Vibration Data under Time-Varying Rotational Speed",
        "url": "https://data.mendeley.com/datasets/v43hmbwxpm/2",
        "doi": "10.17632/v43hmbwxpm.2",
        "bearing": "ER16K",
        "fs_hz": "200000",
        "notes": (
            "Place the 60 extracted .mat files (e.g. H-A-1.mat .. C-D-3.mat) into the cache dir."
        ),
    },
    "paderborn": {
        "title": "Paderborn University (KAt) Bearing Data Center",
        "url": "https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter",
        "doi": "10.17632/paderborn-kat",
        "bearing": "SKF_6203",
        "fs_hz": "64000",
        "notes": (
            "Place extracted bearing folders (K001..K005, KA04/KA15/KA16/KA22/KA30, "
            "KI04/KI14/KI16/KI18/KI21) containing .mat recordings into the cache dir."
        ),
    },
    "cwru": {
        "title": "Case Western Reserve University (CWRU) Bearing Data Center",
        "url": "https://engineering.case.edu/bearingdatacenter",
        "doi": "",
        "bearing": "SKF_6205_2RS",
        "fs_hz": "12000 / 48000",
        "notes": "Place downloaded .mat files into the cache dir.",
    },
    "mfpt": {
        "title": "Society for Machinery Failure Prevention Technology (MFPT) Bearing Data",
        "url": "https://www.mfpt.org/fault-data-sets/",
        "doi": "",
        "bearing": "NICE",
        "fs_hz": "97656 / 48828",
        "notes": "Place extracted MFPT .mat files into the cache dir.",
    },
    "ims": {
        "title": "NASA / IMS Center Bearing Run-to-Failure Dataset",
        "url": "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/",
        "doi": "",
        "bearing": "Rexnord ZA-2115",
        "fs_hz": "20000",
        "notes": "Place extracted ASCII channel files into the cache dir.",
    },
}


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    """Standardized vibration record returned by benchmark dataset iterators."""

    record_id: str
    signal: VibrationSignal
    bearing: BearingGeometry
    label: Literal["healthy", "BPFO", "BPFI", "BSF", "combined"]
    encoder: NDArray[np.float64] | None = None
    pulses_per_rev: int | None = None
    speed_regime: str = ""
    source_path: Path | None = None


def cache_dir(dataset: DatasetName | None = None) -> Path:
    """Return local cache directory (``$ROTORDSP_CACHE_DIR`` or ``~/.cache/rotordsp``)."""
    env_dir = os.environ.get("ROTORDSP_CACHE_DIR")
    base = Path(env_dir).expanduser() if env_dir else Path.home() / ".cache" / "rotordsp"
    return base / dataset if dataset is not None else base


def _missing_dataset_error(dataset: DatasetName, target_dir: Path) -> FileNotFoundError:
    info = DATASET_INFO[dataset]
    return FileNotFoundError(
        f"Dataset '{dataset}' ({info['title']}) was not found in '{target_dir}'.\n"
        f"Official source: {info['url']}"
        + (f" (DOI: {info['doi']})" if info["doi"] else "")
        + f"\nInstructions: {info['notes']}\n"
        f"Target cache directory: {target_dir}"
    )


def load_mat_arrays(path: str | Path) -> dict[str, NDArray[np.float64]]:
    """Load numeric arrays from a MATLAB ``.mat`` file (v5/v7 via SciPy, v7.3 via optional h5py)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MATLAB file not found: {p}")

    try:
        raw: dict[str, Any] = loadmat(str(p), squeeze_me=True, struct_as_record=False)
        out: dict[str, NDArray[np.float64]] = {}
        for key, val in raw.items():
            if key.startswith("__"):
                continue
            if isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.number):
                out[key] = np.ascontiguousarray(val, dtype=np.float64)
        return out
    except NotImplementedError:
        # MATLAB v7.3 HDF5 file — use optional h5py extra
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                f"'{p.name}' is a MATLAB v7.3 (HDF5) file. Install optional dependency "
                "`pip install 'rotordsp[mat]'` (h5py) to read it."
            ) from exc

        out_h5: dict[str, NDArray[np.float64]] = {}
        with h5py.File(str(p), "r") as handle:
            for key in handle:
                obj = handle[key]
                if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.number):
                    out_h5[key] = np.ascontiguousarray(
                        np.asarray(obj[()]).squeeze(), dtype=np.float64
                    )
        return out_h5


def load_signal(
    path: str | Path,
    fs: float,
    *,
    key: str | None = None,
    column: int = 0,
    unit: str = "g",
) -> VibrationSignal:
    """Load a 1D :class:`VibrationSignal` from ``.npy``, ``.npz``, ``.csv``, or ``.mat``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Signal file not found: {p}")
    suffix = p.suffix.lower()

    if suffix == ".npy":
        arr = np.asarray(np.load(str(p)), dtype=np.float64)
    elif suffix == ".npz":
        with np.load(str(p)) as npz:
            keys = list(npz.files)
            if not keys:
                raise ValueError(f"Archive '{p}' contains no arrays.")
            sel = key if key is not None else keys[0]
            if sel not in npz:
                raise KeyError(f"Key {sel!r} not in '{p}'; available keys: {keys}")
            arr = np.asarray(npz[sel], dtype=np.float64)
    elif suffix in (".csv", ".txt"):
        data = np.loadtxt(str(p), delimiter="," if suffix == ".csv" else None, ndmin=1)
        if data.ndim == 2:
            if column < 0 or column >= data.shape[1]:
                raise ValueError(f"column {column} out of range for shape {data.shape}.")
            arr = np.asarray(data[:, column], dtype=np.float64)
        else:
            arr = np.asarray(data, dtype=np.float64)
    elif suffix == ".mat":
        arrays = load_mat_arrays(p)
        if not arrays:
            raise ValueError(f"No numeric arrays found in '{p}'.")
        sel = key if key is not None else next(iter(arrays))
        if sel not in arrays:
            raise KeyError(f"Key {sel!r} not in '{p}'; available keys: {list(arrays)}")
        arr = np.asarray(arrays[sel], dtype=np.float64)
    else:
        raise ValueError(
            f"Unsupported file format {suffix!r}; "
            "supported formats are .npy, .npz, .csv, .txt, .mat."
        )

    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    elif arr.ndim == 2:
        arr = arr[:, column]
    return VibrationSignal(samples=np.ascontiguousarray(arr, dtype=np.float64), fs=fs, unit=unit)


def parse_uottawa_filename(
    filename: str,
) -> tuple[Literal["healthy", "BPFO", "BPFI", "BSF", "combined"], str]:
    """Parse canonical uOttawa filename ``<Health>-<Speed>-<Trial>.mat``.

    Health codes:
    - ``H`` -> ``"healthy"``
    - ``I`` -> ``"BPFI"`` (inner race)
    - ``O`` -> ``"BPFO"`` (outer race)
    - ``B`` -> ``"BSF"`` (ball fault)
    - ``C`` -> ``"combined"``

    Speed regimes: ``A`` (increasing), ``B`` (decreasing), ``C`` (inc-dec), ``D`` (dec-inc).
    """
    stem = Path(filename).stem.upper()
    parts = stem.split("-")
    if len(parts) < 2:
        raise ValueError(f"Unrecognized uOttawa filename format: {filename!r}")
    health_map: dict[str, Literal["healthy", "BPFO", "BPFI", "BSF", "combined"]] = {
        "H": "healthy",
        "I": "BPFI",
        "O": "BPFO",
        "B": "BSF",
        "C": "combined",
    }
    regime_map = {
        "A": "increasing",
        "B": "decreasing",
        "C": "up_down",
        "D": "down_up",
    }
    if parts[0] not in health_map:
        raise ValueError(f"Unknown uOttawa health code {parts[0]!r} in {filename!r}.")
    regime = regime_map.get(parts[1], parts[1])
    return (health_map[parts[0]], regime)


def stream_uottawa_records(
    root: str | Path | None = None,
    *,
    include_ball_and_combined: bool = False,
) -> Iterator[DatasetRecord]:
    """Lazily yield cached uOttawa `.mat` records one file at a time (low peak RAM)."""
    target = Path(root) if root is not None else cache_dir("uottawa")
    if not target.exists():
        raise _missing_dataset_error("uottawa", target)

    mat_files = sorted(target.rglob("*.mat"))
    if not mat_files:
        raise _missing_dataset_error("uottawa", target)

    for path in mat_files:
        try:
            label, regime = parse_uottawa_filename(path.name)
        except ValueError:
            continue
        if not include_ball_and_combined and label not in ("healthy", "BPFO", "BPFI"):
            continue

        arrays = load_mat_arrays(path)
        vib_key = "Channel_1" if "Channel_1" in arrays else next(iter(arrays))
        enc_key = "Channel_2" if "Channel_2" in arrays else None
        vib = arrays[vib_key].reshape(-1)
        enc = arrays[enc_key].reshape(-1) if enc_key is not None else None

        yield DatasetRecord(
            record_id=path.stem,
            signal=VibrationSignal(samples=vib, fs=200_000.0, unit="g"),
            bearing=ER16K,
            label=label,
            encoder=enc,
            pulses_per_rev=1024 if enc is not None else None,
            speed_regime=regime,
            source_path=path,
        )


def iter_uottawa_records(
    root: str | Path | None = None,
    *,
    include_ball_and_combined: bool = False,
) -> list[DatasetRecord]:
    """Load cached uOttawa Time-Varying Speed `.mat` records (200 kHz, ER16K, 1024-CPR encoder)."""
    return list(
        stream_uottawa_records(
            root=root,
            include_ball_and_combined=include_ball_and_combined,
        )
    )


def parse_paderborn_label(bearing_code: str) -> Literal["healthy", "BPFO", "BPFI", "combined"]:
    """Map Paderborn KAt bearing code (e.g. K001, KA04, KI14, KB23) to a fault label."""
    code = bearing_code.upper()
    if code.startswith("K0"):
        return "healthy"
    if code.startswith("KA"):
        return "BPFO"
    if code.startswith("KI"):
        return "BPFI"
    if code.startswith("KB"):
        return "combined"
    raise ValueError(f"Unrecognized Paderborn bearing code: {bearing_code!r}")


_PADERBORN_REAL_FATIGUE_CODES: tuple[str, ...] = (
    "K001",
    "K002",
    "K003",
    "K004",
    "K005",
    "KA04",
    "KA15",
    "KA16",
    "KA22",
    "KA30",
    "KI04",
    "KI14",
    "KI16",
    "KI18",
    "KI21",
)


def _extract_paderborn_vibration(path: Path) -> NDArray[np.float64]:
    """Extract 64 kHz accelerometer channel from a Paderborn KAt `.mat` struct."""
    raw: dict[str, Any] = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    for key, val in raw.items():
        if key.startswith("__"):
            continue
        if hasattr(val, "Y"):
            channels = np.atleast_1d(val.Y)
            for ch in channels:
                name = str(getattr(ch, "Name", "")).lower()
                if "vibration" in name:
                    return np.ascontiguousarray(np.asarray(ch.Data, dtype=np.float64).reshape(-1))
            # Fallback: channel index 6 in Paderborn struct layout is vibration_1
            if channels.size > 6 and hasattr(channels[6], "Data"):
                return np.ascontiguousarray(
                    np.asarray(channels[6].Data, dtype=np.float64).reshape(-1)
                )
        if isinstance(val, np.ndarray) and val.ndim == 1 and val.size >= 64:
            return np.ascontiguousarray(val, dtype=np.float64)
    raise ValueError(f"Could not locate vibration channel inside Paderborn file '{path}'.")


def iter_paderborn_records(
    root: str | Path | None = None,
    *,
    bearing_codes: tuple[str, ...] = _PADERBORN_REAL_FATIGUE_CODES,
    max_files_per_bearing: int | None = None,
) -> list[DatasetRecord]:
    """Load cached Paderborn University (KAt) naturally-damaged 6203 bearing records (64 kHz)."""
    target = Path(root) if root is not None else cache_dir("paderborn")
    if not target.exists():
        raise _missing_dataset_error("paderborn", target)

    records: list[DatasetRecord] = []
    for code in bearing_codes:
        label = parse_paderborn_label(code)
        code_dir = target / code
        mat_files = (
            sorted(code_dir.rglob("*.mat"))
            if code_dir.exists()
            else sorted(target.rglob(f"*{code}*.mat"))
        )
        if max_files_per_bearing is not None:
            mat_files = mat_files[:max_files_per_bearing]
        for path in mat_files:
            vib = _extract_paderborn_vibration(path)
            records.append(
                DatasetRecord(
                    record_id=f"{code}/{path.stem}",
                    signal=VibrationSignal(samples=vib, fs=64_000.0, unit="m/s^2"),
                    bearing=SKF_6203,
                    label=label,
                    encoder=None,
                    pulses_per_rev=None,
                    speed_regime=path.stem,
                    source_path=path,
                )
            )

    if not records:
        raise _missing_dataset_error("paderborn", target)
    return records


def _cwru_bearing_default() -> BearingGeometry:
    """Return canonical CWRU Drive-End bearing geometry (SKF 6205-2RS)."""
    return SKF_6205_2RS
