"""Fingerprint encoder (MACCS keys) and Morgan fingerprint utilities."""

import numpy as np
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import AllChem


def smiles_to_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048):
    """Convert a single SMILES to a Morgan fingerprint bit-vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(fp.ToList(), dtype=np.float32)


def smiles_list_to_matrix(smiles_list, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Batch-convert SMILES to a fingerprint matrix (invalid SMILES are skipped)."""
    fps = []
    for smi in smiles_list:
        vec = smiles_to_fingerprint(smi, radius=radius, n_bits=n_bits)
        if vec is not None:
            fps.append(vec)
        else:
            print(f"Warning: Unable to parse SMILES: {smi}")
    return np.vstack(fps)


class FingerprintMLP(nn.Module):
    """MLP encoder with BatchNorm for MACCS fingerprints."""

    def __init__(self, input_dim=167, hidden_dims=(256, 64), output_dim=1, dropout=0.4):
        super().__init__()

        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            curr_dim = h_dim

        layers.append(nn.Linear(curr_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
