"""Small shared utilities."""

import math
import random
import warnings

import numpy as np


def set_seed(seed: int) -> None:
    """Seed python / numpy / torch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to cuda/cpu, otherwise return the device string."""
    if device != "auto":
        return device
    try:
        import torch  # noqa: PLC0415

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def silence_rdkit_logs() -> None:
    """Disable noisy RDKit logging."""
    try:
        from rdkit import rdBase  # noqa: PLC0415

        rdBase.DisableLog("rdApp.warning")
        rdBase.DisableLog("rdApp.error")
    except ImportError:
        pass


def ignore_warnings() -> None:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def parse_ghs_category(value, encoding: str = "1to5") -> int:
    """Map a raw GHS category label to the internal 0-indexed class id.

    Supported raw values: integers 1..5, strings like "1", "Cat 1", "c1",
    "Category 1", and missing/None/NaN -> -1. For ``encoding="0to4"`` raw
    values are used as-is (0..4). Any unrecognized value maps to -1.
    """
    if value is None:
        return -1
    if isinstance(value, float) and math.isnan(value):
        return -1

    if encoding == "0to4":
        try:
            v = int(value)
            return v if 0 <= v <= 4 else -1
        except (TypeError, ValueError):
            return -1

    # default: "1to5"
    if isinstance(value, (int, float)):
        v = int(value)
        return (v - 1) if 1 <= v <= 5 else -1

    s = str(value).strip().lower()
    s = s.replace("category", "cat").replace("ghs", "")
    s = "".join(ch for ch in s if ch.isdigit() or ch == ".")
    if not s:
        return -1
    try:
        v = int(float(s))
    except ValueError:
        return -1
    return (v - 1) if 1 <= v <= 5 else -1


def ghs_class_names(num_classes: int) -> list[str]:
    """Human-readable class names for reporting (Cat1..CatN)."""
    return [f"Cat{i + 1}" for i in range(num_classes)]
