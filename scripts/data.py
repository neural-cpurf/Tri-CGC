"""Raw table loading, SMILES canonicalization, and PyTorch Dataset construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from torch.utils.data import Dataset

from .config import Config
from .models.graph import mol_to_graph
from .utils import parse_ghs_category


def load_table(path: str | Path) -> pd.DataFrame:
    """Read an Excel (.xlsx/.xls) or CSV/TSV file with clear error reporting."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t")
    return pd.read_excel(p)


def _resolve_smiles_col(df: pd.DataFrame, cfg: Config) -> str:
    if cfg.smiles_col in df.columns:
        return cfg.smiles_col
    for candidate in ("SMILES", "Standardized_SMILES", "random_SMILES", "smiles", "canonical_smiles"):
        if candidate in df.columns:
            cfg.smiles_col = candidate
            return candidate
    raise ValueError(
        f"SMILES column '{cfg.smiles_col}' not found. Available columns: {list(df.columns)}"
    )


def process_dataframe(df: pd.DataFrame, cfg: Config, dataset_type: str = "Train"):
    """Canonicalize SMILES and convert binary labels to int (-1 for missing)."""
    print(f"\n--- Processing {dataset_type} Data ---")
    df = df.copy()
    smiles_col = _resolve_smiles_col(df, cfg)

    missing_cols = [c for c in cfg.label_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Label columns not found: {missing_cols}. Available columns: {list(df.columns)}"
        )

    df[list(cfg.label_cols)] = df[list(cfg.label_cols)].fillna(-1).astype(int)
    smiles_list_raw = df[smiles_col].astype(str).tolist()
    labels_raw = df[list(cfg.label_cols)].to_numpy()

    valid_smiles: list[str] = []
    valid_labels: list[np.ndarray] = []
    invalid_count = 0

    print(f"Normalizing SMILES from column '{smiles_col}' (RDKit Canonicalization)...")
    for smi, lab in zip(smiles_list_raw, labels_raw):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                valid_smiles.append(can_smi)
                valid_labels.append(lab)
            else:
                invalid_count += 1
        except Exception:
            invalid_count += 1
            continue

    labels_arr = (
        np.array(valid_labels, dtype=np.int64)
        if valid_labels
        else np.zeros((0, len(cfg.label_cols)), dtype=np.int64)
    )
    print(f"Valid {dataset_type} samples: {len(valid_smiles)} (skipped invalid: {invalid_count})")
    for j, col in enumerate(cfg.label_cols):
        col_vals = labels_arr[:, j]
        n_pos = int((col_vals == 1).sum())
        n_neg = int((col_vals == 0).sum())
        n_miss = int((col_vals == -1).sum())
        print(f"  {col}: pos={n_pos}, neg={n_neg}, missing={n_miss}")
    return valid_smiles, labels_arr


def calculate_pos_weights(labels: np.ndarray, num_tasks: int) -> list[torch.Tensor]:
    """Per-task positive class weights (neg/pos ratio on valid labels)."""
    pos_weights = []
    for i in range(num_tasks):
        col = labels[:, i]
        valid = col[col != -1]
        n_pos = (valid == 1).sum()
        n_neg = (valid == 0).sum()
        w = (n_neg / n_pos) if n_pos > 0 else 1.0
        pos_weights.append(torch.tensor([w], dtype=torch.float32))
        print(f"Task {i} Pos Weight: {w:.4f}")
    return pos_weights


def process_multiclass_dataframe(df: pd.DataFrame, cfg: Config, dataset_type: str = "Train"):
    """Canonicalize SMILES and convert raw GHS categories to internal class ids.

    Label columns (cfg.label_cols) must contain GHS categories 1..5 (or 0..4
    with ``cfg.label_encoding="0to4"``); missing values become -1.
    """
    print(f"\n--- Processing {dataset_type} Data (multiclass, {cfg.num_classes} classes) ---")
    df = df.copy()
    smiles_col = _resolve_smiles_col(df, cfg)

    missing_cols = [c for c in cfg.label_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Multiclass label columns not found: {missing_cols}. "
            f"Available columns: {list(df.columns)}. "
            "Please prepare GHS category columns (e.g. GHS_oral_class)."
        )

    smiles_list_raw = df[smiles_col].astype(str).tolist()
    valid_smiles: list[str] = []
    valid_labels: list[np.ndarray] = []
    print(f"Normalizing SMILES from column '{smiles_col}' (RDKit Canonicalization)...")
    for smi, raw_labels in zip(smiles_list_raw, df[list(cfg.label_cols)].to_numpy()):
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            parsed = np.array(
                [parse_ghs_category(v, cfg.label_encoding) for v in raw_labels],
                dtype=np.int64,
            )
            if cfg.num_classes <= 5 and (parsed >= cfg.num_classes).any():
                parsed[parsed >= cfg.num_classes] = -1
            valid_smiles.append(can_smi)
            valid_labels.append(parsed)
        except Exception:
            continue

    labels = (
        np.vstack(valid_labels)
        if valid_labels
        else np.zeros((0, len(cfg.label_cols)), dtype=np.int64)
    )
    print(f"Valid {dataset_type} samples: {len(valid_smiles)}")
    for j, col in enumerate(cfg.label_cols):
        counts = np.bincount(labels[:, j][labels[:, j] != -1], minlength=cfg.num_classes)
        print(
            f"  {col}: {dict(zip(range(cfg.num_classes), counts.tolist()))} "
            f"| missing={int((labels[:, j] == -1).sum())}"
        )
    return valid_smiles, labels


def calculate_class_weights(labels: np.ndarray, num_classes: int, mode: str = "inverse"):
    """Per-task class weights for the multiclass loss.

    ``mode="inverse"`` -> inverse-frequency weights normalized to mean 1;
    ``mode="none"``    -> None (no weighting).
    """
    if mode not in ("inverse", "none"):
        raise ValueError(f"Unknown class-weighting mode: {mode}")
    if mode == "none":
        return [None] * labels.shape[1]

    weights = []
    for j in range(labels.shape[1]):
        col = labels[:, j]
        valid = col[col != -1]
        counts = np.bincount(valid, minlength=num_classes).astype(np.float64)
        counts[counts == 0] = 1.0
        w = (valid.size / num_classes) / counts
        w = w / w.mean()
        weights.append(torch.tensor(w, dtype=torch.float32))
        print(f"Task {j} class weights: {[round(x, 3) for x in w.tolist()]}")
    return weights


class GraphSmilesDataset(Dataset):
    """Dataset returning ``(graph_data, smiles_ids, maccs_fp, label)``.

    Serves single-, dual-, and tri-modal training: the model ignores disabled modalities.
    """

    def __init__(self, smiles_list, labels, tokenizer, cfg: Config, augment: bool = False):
        self.smiles_list = smiles_list
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.augment = augment

        print("Validating Molecules...")
        self.valid_indices: list[int] = []
        self.cached_ids: list[torch.Tensor] = []

        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue

            ids = self.tokenizer.encode([smi])
            if len(ids) == 0:
                continue

            try:
                t_ids = torch.tensor(ids, dtype=torch.long) if not isinstance(ids, torch.Tensor) else ids.long()
                if t_ids.dim() == 2:
                    t_ids = t_ids.squeeze(0)
                self.cached_ids.append(t_ids)
                self.valid_indices.append(idx)
            except Exception as e:
                print(f"Skipping index {idx} due to encoding error: {e}")
                continue

        if len(self.valid_indices) < len(labels):
            self.labels = self.labels[self.valid_indices]
            self.smiles_list = [self.smiles_list[i] for i in self.valid_indices]

        print(f"Dataset Ready. Valid: {len(self.valid_indices)} | Cached IDs: {len(self.cached_ids)}")

    def __getitem__(self, idx):
        label = self.labels[idx]
        smi = self.smiles_list[idx]
        input_ids = self.cached_ids[idx]
        mol = Chem.MolFromSmiles(smi)
        cfg = self.cfg

        # 1. Data augmentation (random SMILES + fingerprint soft masking)
        if self.augment:
            try:
                smi_rand = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
                mol_rand = Chem.MolFromSmiles(smi_rand)
                if mol_rand is not None:
                    mol = mol_rand
                    new_ids = self.tokenizer.encode([smi_rand])
                    t_ids = new_ids.long() if isinstance(new_ids, torch.Tensor) else torch.tensor(new_ids, dtype=torch.long)
                    if t_ids.dim() == 2:
                        t_ids = t_ids.squeeze(0)
                    if len(t_ids) <= cfg.smiles_max_len:
                        input_ids = t_ids
            except Exception:
                pass

        # 2. Sequence length handling
        if len(input_ids) < cfg.smiles_max_len:
            pad = torch.zeros(cfg.smiles_max_len - len(input_ids), dtype=torch.long)
            input_ids = torch.cat([input_ids, pad])
        else:
            input_ids = input_ids[: cfg.smiles_max_len]

        # 3. Molecular graph
        graph_data = mol_to_graph(mol)

        # 4. MACCS fingerprint
        try:
            maccs_fp = MACCSkeys.GenMACCSKeys(mol)
            fp_vec = np.array(maccs_fp.ToList(), dtype=np.float32)

            if self.augment and cfg.fp_mask_ratio > 0.0:
                mask = (np.random.rand(*fp_vec.shape) > cfg.fp_mask_ratio).astype(np.float32)
                fp_vec = fp_vec * mask
        except Exception:
            fp_vec = np.zeros((cfg.fp_input_dim,), dtype=np.float32)

        fp_tensor = torch.tensor(fp_vec, dtype=torch.float32)
        return graph_data, input_ids, fp_tensor, label

    def __len__(self) -> int:
        return len(self.valid_indices)
