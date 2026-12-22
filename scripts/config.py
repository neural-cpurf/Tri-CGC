"""Central configuration for the Tri-CGC pipeline.

This module is the single source of truth for paths, model hyperparameters,
modality switches, and optional per-fold legacy overrides matching the
original ``train_model_trimodal_with_test_0..9.py`` scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
# src/tricgc/config.py -> parents[2] == repository root (AcuteToxicityPrediction/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "代码" / "datasets" / "10_fold_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


ALL_MODALITY_COMBINATIONS: Tuple[str, ...] = (
    "graph",
    "smiles",
    "fp",
    "graph,smiles",
    "graph,fp",
    "smiles,fp",
    "graph,smiles,fp",
)


def modality_tag(use_graph: bool, use_smiles: bool, use_fp: bool) -> str:
    """Return the canonical checkpoint / log tag for a modality combination."""
    if use_graph and use_smiles and use_fp:
        return "trimodel_cgc"
    if use_graph and use_fp:
        return "graph_fp"
    if use_graph and use_smiles:
        return "graph_smiles"
    if use_fp and use_smiles:
        return "fp_smiles"
    if use_graph:
        return "only_graph"
    if use_smiles:
        return "only_smiles"
    if use_fp:
        return "only_maccs"
    raise ValueError("At least one modality must be enabled.")


# ---------------------------------------------------------------------------
# Legacy per-fold hyper-parameter overrides (from 2026-12-09 scripts)
# ---------------------------------------------------------------------------
# Defaults on Config match fold 0 (`train_model_trimodal_with_test_0.py`),
# which also matches the 6-kernel TextCNN layout `(3, 4, 5, 6, 7, 9)` used
# by 9 of the 10 saved paper checkpoints. Pass `legacy_fold_hparams=True`
# to reproduce the exact per-fold differences (e.g. fold 3's 5-kernel layout).
LEGACY_FOLD_OVERRIDES: dict[int, dict] = {
    1: {"patience": 100, "cnn_dropout": 0.3},
    2: {"cnn_dropout": 0.3},
    3: {
        "batch_size": 128,
        "patience": 50,
        "cnn_kernel_sizes": (3, 5, 6, 7, 9),
        "cnn_dropout": 0.2,
        "fp_dropout": 0.2,
    },
    4: {"patience": 50, "fp_dropout": 0.25, "graph_dropout": 0.25},
    5: {"patience": 50, "cnn_dropout": 0.3},
    6: {"patience": 50, "fp_dropout": 0.25},
    7: {"batch_size": 128, "patience": 50, "fp_dropout": 0.25},
    8: {"patience": 50, "cnn_dropout": 0.3, "fp_dropout": 0.4, "graph_dropout": 0.25},
    9: {"patience": 50, "fp_dropout": 0.25},
}


@dataclass
class Config:
    """All hyper-parameters and paths used across the Tri-CGC pipeline.

    Defaults match ``train_model_trimodal_with_test_0.py`` (Dec 2026 final).
    """

    # --- Data / outputs ----------------------------------------------------
    fold: int = 0
    data_dir: Path = DEFAULT_DATA_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR

    # Optional explicit file overrides (take precedence over data_dir + fold)
    train_file: Optional[Path] = None
    val_file: Optional[Path] = None
    test_file: Optional[Path] = None

    smiles_col: str = "SMILES"
    label_cols: Tuple[str, ...] = ("GHS_oral", "GHS_dermal", "GHS_inhalation")
    task_names: Tuple[str, ...] = ("Oral", "Dermal", "Inhal")

    # --- Training ----------------------------------------------------------
    batch_size: int = 64
    epochs: int = 300
    lr_base: float = 1e-3
    weight_decay: float = 1e-2
    seed: int = 42
    device: str = "auto"  # resolved to cuda/cpu in build_config()
    patience: int = 60
    num_workers: int = 0

    # === Modality Dropout (hard masking, disabled by default) ===
    use_modality_dropout: bool = False
    modality_dropout_start_epoch: int = 5
    graph_drop_rate: float = 0.15
    smiles_drop_rate: float = 0.15
    fp_drop_rate: float = 0.15

    # === Fingerprint soft masking (data augmentation) ===
    fp_mask_ratio: float = 0.1

    # === Modality switches ===
    use_graph: bool = True
    use_smiles: bool = True
    use_fp: bool = True

    # === CGC experts ===
    num_graph_experts: int = 2
    num_smiles_experts: int = 2
    num_fp_experts: int = 1
    num_specific_experts: int = 1
    cgc_expert_hidden: int = 64
    task_expert_hidden: int = 128
    num_tasks: int = 3

    # --- Graph encoder (AttentiveFP / GATv2 style) ---
    atom_dim: int = 46
    bond_dim: int = 10
    graph_hidden_dim: int = 128
    atom_layers: int = 3
    mol_layers: int = 2
    graph_output_dim: int = 64
    graph_dropout: float = 0.2
    heads: int = 4

    # --- SMILES TextCNN ---
    smiles_max_len: int = 150
    smiles_embedding_dim: int = 128
    cnn_kernel_sizes: Tuple[int, ...] = (3, 4, 5, 6, 7, 9)
    cnn_filters: int = 64
    smiles_out_dim: int = 64
    cnn_dropout: float = 0.25

    # --- Fingerprint MLP (MACCS keys) ---
    fp_input_dim: int = 167
    fp_hidden_dims: Tuple[int, ...] = (256, 128)
    fp_output_dim: int = 64
    fp_dropout: float = 0.3

    # --- Learning rates ---
    lr_graph: float = 1e-4
    lr_smiles: float = 5e-5
    lr_fp: float = 5e-5
    lr_cgc: float = 5e-5

    # --- AD / inference ---
    ad_k_neighbors: int = 5
    ad_z_score: float = 0.5

    # --- Task type ----------------------------------------------------------
    # num_classes == 1 -> binary classification (GHS 1-4 toxic vs 5/unclassified)
    # num_classes > 1  -> multiclass GHS classification (e.g. 3 or 5 classes)
    num_classes: int = 1
    label_encoding: str = "1to5"

    # --- Path helpers ------------------------------------------------------
    @property
    def tag(self) -> str:
        return modality_tag(self.use_graph, self.use_smiles, self.use_fp)

    @property
    def class_suffix(self) -> str:
        return "" if self.num_classes <= 1 else f"_{self.num_classes}class"

    @property
    def train_path(self) -> Path:
        if self.train_file is not None:
            return self.train_file
        return self.data_dir / f"{self.fold}_fold_traindata.xlsx"

    @property
    def val_path(self) -> Path:
        if self.val_file is not None:
            return self.val_file
        return self.data_dir / f"{self.fold}_fold_valdata.xlsx"

    @property
    def test_path(self) -> Path:
        if self.test_file is not None:
            return self.test_file
        return self.data_dir / "testdata.xlsx"

    @property
    def model_save_path(self) -> Path:
        return self.output_dir / "model" / f"{self.fold}_fold_best_model_{self.tag}{self.class_suffix}.pth"

    @property
    def log_save_path(self) -> Path:
        return self.output_dir / "log" / f"{self.fold}_fold_log_{self.tag}{self.class_suffix}.xlsx"

    @property
    def test_result_path(self) -> Path:
        return self.output_dir / "log" / f"{self.fold}_fold_test_results_{self.tag}{self.class_suffix}.xlsx"

    @property
    def vocab_save_path(self) -> Path:
        return self.output_dir / "model" / f"{self.fold}_fold_smiles_vocab.json"

    @property
    def latest_vocab_save_path(self) -> Path:
        return self.output_dir / "model" / "smiles_vocab.json"

    @property
    def ad_data_path(self) -> Path:
        return self.output_dir / "application_domain" / f"{self.fold}_fold_ad_features_data.npz"

    # --- Derived settings --------------------------------------------------
    def modality_list(self) -> list[str]:
        mods = []
        if self.use_graph:
            mods.append("graph")
        if self.use_smiles:
            mods.append("smiles")
        if self.use_fp:
            mods.append("fp")
        return mods

    def set_modalities(self, modalities: list[str]) -> "Config":
        """Enable only the requested modalities (e.g. ['graph', 'fp'])."""
        normalized = [m.strip().lower() for m in modalities if m.strip()]
        valid = {"graph", "smiles", "fp"}
        unknown = set(normalized) - valid
        if unknown:
            raise ValueError(f"Unknown modalities: {sorted(unknown)}. Valid choices: {sorted(valid)}")

        self.use_graph = "graph" in normalized
        self.use_smiles = "smiles" in normalized
        self.use_fp = "fp" in normalized
        if not any((self.use_graph, self.use_smiles, self.use_fp)):
            raise ValueError("At least one modality must be enabled.")
        if not self.use_graph:
            self.num_graph_experts = 0
        if not self.use_smiles:
            self.num_smiles_experts = 0
        if not self.use_fp:
            self.num_fp_experts = 0
        return self

    def apply_legacy_fold_overrides(self) -> "Config":
        """Replicate the per-fold hyper-parameters of the Dec 2026 scripts."""
        overrides = LEGACY_FOLD_OVERRIDES.get(self.fold, {})
        for key, value in overrides.items():
            setattr(self, key, value)
        return self

    def ensure_output_dirs(self) -> None:
        for sub in ("model", "log", "application_domain"):
            (self.output_dir / sub).mkdir(parents=True, exist_ok=True)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        if self.train_file is not None:
            self.train_file = Path(self.train_file)
        if self.val_file is not None:
            self.val_file = Path(self.val_file)
        if self.test_file is not None:
            self.test_file = Path(self.test_file)


def build_config(
    fold: int = 0,
    modalities: str = "graph,smiles,fp",
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    train_file: str | Path | None = None,
    val_file: str | Path | None = None,
    test_file: str | Path | None = None,
    legacy_fold_hparams: bool = False,
    device: str | None = None,
    num_classes: int = 1,
    label_encoding: str = "1to5",
    label_cols: tuple[str, ...] | None = None,
    smiles_col: str | None = None,
) -> Config:
    """Convenience constructor used by CLI entry points."""
    cfg = Config(fold=fold)
    cfg.num_classes = num_classes
    cfg.label_encoding = label_encoding
    if label_cols is not None:
        cfg.label_cols = label_cols
        cfg.num_tasks = len(label_cols)
    if smiles_col is not None:
        cfg.smiles_col = smiles_col
    if data_dir is not None:
        cfg.data_dir = Path(data_dir)
    if output_dir is not None:
        cfg.output_dir = Path(output_dir)
    if train_file is not None:
        cfg.train_file = Path(train_file)
    if val_file is not None:
        cfg.val_file = Path(val_file)
    if test_file is not None:
        cfg.test_file = Path(test_file)

    if device is not None and device != "auto":
        cfg.device = device
    elif device == "auto" or cfg.device == "auto":
        try:
            import torch  # noqa: PLC0415

            cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            cfg.device = "cpu"

    cfg.set_modalities([m.strip() for m in modalities.split(",") if m.strip()])
    if legacy_fold_hparams:
        cfg.apply_legacy_fold_overrides()
    cfg.ensure_output_dirs()
    return cfg
