"""Tri-CGC: Dynamic Gated Multimodal Multi-Task Framework for Acute Toxicity Prediction.

Core library living under ``src/tricgc/``. Executable CLI scripts live in ``scripts/``.
"""

from .config import Config, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, PROJECT_ROOT, build_config
from . import models

__all__ = [
    "Config",
    "DEFAULT_DATA_DIR",
    "DEFAULT_OUTPUT_DIR",
    "PROJECT_ROOT",
    "build_config",
    "models",
]
__version__ = "1.0.0"
