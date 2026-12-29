"""Optional static diagnostic plots (requires the ``[viz]`` matplotlib extra).

``matplotlib`` is imported lazily inside each plotting function so core
``rotordsp`` modules remain strictly dependent on ``numpy`` and ``scipy`` only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from rotordsp.kinematics import bearing_fault_orders
from rotordsp.types import (
    BearingGeometry,
    EnvelopeSpectrum,
    FaultDiagnosisReport,
    KurtogramResult,
    SpeedProfile,
    VibrationSignal,
)

__all__ = [
    "plot_diagnosis_summary",
    "plot_envelope_spectrum",
    "plot_kurtogram",
    "plot_rpm_order_map",
]


def _require_pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting requires matplotlib. Install optional extra with "
            "`pip install 'rotordsp[viz]'`."
        ) from exc
    return plt


def plot_kurtogram(
    result: KurtogramResult,
    fs: float = 1.0,
    *,
    ax: Any = None,
) -> Any:
    """Render the Antoni 1/3-binary Fast Kurtogram heatmap."""
    plt = _require_pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    # Clamp negative Gaussian noise fluctuations to 0.0 for clean visualization only
    display_map = np.where(
        np.isnan(result.kurtosis_map),
        np.nan,
        np.maximum(result.kurtosis_map, 0.0),
    )
    im = ax.imshow(
        display_map,
        aspect="auto",
        origin="upper",
        extent=[0.0, 0.5 * fs, float(result.levels.size) - 0.5, -0.5],
        interpolation="nearest",
        cmap="inferno",
    )
    ax.set_yticks(np.arange(result.levels.size))
    ax.set_yticklabels([f"{lvl:.1f}" for lvl in result.levels])
    unit = "Hz" if fs != 1.0 else "cycles/sample"
    ax.set_xlabel(f"Frequency [{unit}]")
    ax.set_ylabel("Kurtogram Level")
    ax.set_title(
        f"Fast Kurtogram (max K={result.max_kurtosis:.2f} @ "
        f"fc={result.best_center_freq:.1f} {unit}, bw={result.best_bandwidth:.1f} {unit})"
    )
    plt.colorbar(im, ax=ax, label="Spectral Kurtosis")
    return ax


def plot_envelope_spectrum(
    spectrum: EnvelopeSpectrum,
    *,
    bearing: BearingGeometry | None = None,
    ax: Any = None,
) -> Any:
    """Plot the Squared Envelope Spectrum with optional theoretical bearing fault markers."""
    plt = _require_pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))

    ax.plot(spectrum.axis, spectrum.amplitude, lw=1.0, color="#1f77b4", label="SES")
    if bearing is not None and spectrum.domain == "order":
        orders = bearing_fault_orders(bearing)
        colors = {"BPFO": "#d62728", "BPFI": "#2ca02c", "BSF": "#ff7f0e", "FTF": "#9467bd"}
        targets = {
            "BPFO": orders["BPFO"],
            "BPFI": orders["BPFI"],
            "BSF": 2.0 * orders["BSF"],
            "FTF": orders["FTF"],
        }
        max_x = float(spectrum.axis[-1])
        for name, base_ord in targets.items():
            for h in (1, 2, 3):
                pos = h * base_ord
                if pos <= max_x:
                    ax.axvline(
                        pos,
                        color=colors[name],
                        ls="--",
                        alpha=0.55,
                        lw=0.9,
                        label=f"{name}" if h == 1 else None,
                    )
        ax.legend(loc="upper right", fontsize=8)

    xlabel = "Order [x shaft]" if spectrum.domain == "order" else "Frequency [Hz]"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Squared Envelope Spectrum ({spectrum.domain} domain)")
    ax.grid(True, alpha=0.25)
    return ax


def plot_rpm_order_map(
    rpm_axis: NDArray[np.float64],
    order_axis: NDArray[np.float64],
    amp_map: NDArray[np.float64],
    *,
    ax: Any = None,
) -> Any:
    """Render an RPM-vs-Order waterfall heatmap."""
    plt = _require_pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))

    im = ax.pcolormesh(order_axis, rpm_axis, amp_map, shading="auto", cmap="viridis")
    ax.set_xlabel("Order [x shaft]")
    ax.set_ylabel("Shaft Speed [RPM]")
    ax.set_title("RPM-Order Map")
    plt.colorbar(im, ax=ax, label="Order Amplitude")
    return ax


def plot_diagnosis_summary(
    signal: VibrationSignal,
    speed: SpeedProfile,
    report: FaultDiagnosisReport,
) -> Any:
    """Create a 3-panel static summary figure (waveform, RPM profile, fault SNR bars)."""
    plt = _require_pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].plot(signal.time_s, signal.samples, lw=0.5, color="#333333")
    axes[0].set_title("Vibration Waveform")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel(f"Amplitude [{signal.unit}]")

    axes[1].plot(speed.time_s, speed.rpm, lw=1.4, color="#1f77b4")
    axes[1].set_title(f"Shaft Speed ({speed.method})")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("RPM")

    names = list(report.scores.keys())
    snrs = [report.scores[k].snr_db for k in names]
    bar_colors = ["#d62728" if report.scores[k].is_detected else "#7f7f7f" for k in names]
    axes[2].bar(names, snrs, color=bar_colors)
    axes[2].set_title(f"Predicted: {report.predicted_state}")
    axes[2].set_ylabel("Comb SNR [dB]")

    fig.tight_layout()
    return fig
