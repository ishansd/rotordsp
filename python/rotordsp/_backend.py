"""Runtime backend dispatcher for rotordsp ('auto', 'rust', 'python')."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Literal

Backend = Literal["auto", "rust", "python"]

_RS_MODULE: ModuleType | None = None
_RS_CHECKED: bool = False


def get_rust_module() -> ModuleType | None:
    """Return the compiled Rust extension module if available, else ``None``."""
    global _RS_MODULE, _RS_CHECKED
    if not _RS_CHECKED:
        try:
            _RS_MODULE = importlib.import_module("rotordsp._rotordsp_rs")
        except ImportError:
            _RS_MODULE = None
        _RS_CHECKED = True
    return _RS_MODULE


def has_rust_backend() -> bool:
    """Return True if the compiled Rust extension is importable."""
    return get_rust_module() is not None


def resolve_backend(
    backend: Backend, *, function_name: str | None = None
) -> Literal["rust", "python"]:
    """Resolve requested backend into concrete ``'rust'`` or ``'python'``.

    Parameters
    ----------
    backend:
        Requested backend mode: ``"auto"``, ``"rust"``, or ``"python"``.
    function_name:
        Optional attribute name that must exist on the Rust module when
        ``backend`` is ``"auto"`` or ``"rust"``.
    """
    if backend not in ("auto", "rust", "python"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'rust', or 'python'.")
    if backend == "python":
        return "python"

    rs_mod = get_rust_module()
    if rs_mod is not None and (function_name is None or hasattr(rs_mod, function_name)):
        return "rust"

    if backend == "rust":
        if rs_mod is None:
            raise RuntimeError(
                "Requested backend='rust', but the compiled extension 'rotordsp._rotordsp_rs' "
                "is not installed. Build it with `maturin develop --release` or use "
                "backend='python'."
            )
        raise RuntimeError(
            f"Requested backend='rust', but 'rotordsp._rotordsp_rs' does not expose "
            f"{function_name!r}."
        )
    return "python"
