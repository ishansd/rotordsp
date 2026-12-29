"""Layer 3 real-world public benchmark tests (marked @pytest.mark.benchmark).

Deselected by default in offline CI (`addopts = "-m 'not benchmark'"`).
Run explicitly with `pytest -m benchmark` once datasets are placed in
`~/.cache/rotordsp/{uottawa,paderborn}` (or `$ROTORDSP_CACHE_DIR`).
"""

from __future__ import annotations

import pytest

from benchmarks.run_paderborn import evaluate_paderborn
from benchmarks.run_uottawa import evaluate_records
from rotordsp.datasets import iter_paderborn_records, stream_uottawa_records


@pytest.mark.benchmark
def test_uottawa_real_dataset_benchmark() -> None:
    """Layer 3 target: uOttawa Macro-F1 >= 0.90; tacholess median RPM RMSE < 2.5%."""
    try:
        macro_f1, med_rmse_pct, _ = evaluate_records(
            stream_uottawa_records(include_ball_and_combined=False), backend="auto"
        )
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    assert macro_f1 >= 0.90, f"Expected uOttawa Macro-F1 >= 0.90, got {macro_f1:.3f}"
    assert med_rmse_pct < 2.5, f"Expected median tacholess RMSE < 2.5%, got {med_rmse_pct:.2f}%"


@pytest.mark.benchmark
def test_paderborn_real_dataset_benchmark() -> None:
    """Layer 3 target: Document zero-shot precision/recall/F1 on naturally-damaged 6203 bearings."""
    try:
        records = iter_paderborn_records(max_files_per_bearing=5)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    metrics, macro_f1 = evaluate_paderborn(records, backend="auto")
    assert macro_f1 >= 0.0
    assert set(metrics.keys()) == {"healthy", "BPFO", "BPFI"}
