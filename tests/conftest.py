"""Shared pytest fixtures and configuration for rotordsp."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic PCG64 RNG for repeatable DSP tests."""
    return np.random.Generator(np.random.PCG64(42))
