# Tri-CGC: A Dynamically Gated Multi-View Multi-Task Framework for Multi-Route Acute Toxicity Prediction

A multimodal deep learning framework for predicting acute oral, dermal, and inhalation toxicity of pesticide compounds. Tri-CGC integrates three complementary molecular representations — **molecular graph**, **SMILES sequence**, and **MACCS fingerprint** — through a Customized Gate Control (CGC) architecture with residual expert networks and multi-task learning.

## Overview

Toxicity prediction of pesticide molecules is a critical yet challenging task due to limited labeled data and complex structure-activity relationships. Tri-CGC addresses these challenges by:

- **Three complementary views**: molecular graphs capture topological structure, SMILES sequences capture sequential chemical grammar, and MACCS fingerprints capture domain-specific substructure patterns.
- **Customized Gate Control (CGC)**: extends the Multi-gate Mixture-of-Experts (MMoE) paradigm with shared experts per modality, task-specific experts, and dynamic gating networks.
- **Residual expert networks**: each expert uses residual connections for stable gradient flow, allowing deeper architectures even with small datasets.
- **Multi-task learning with uncertainty weighting**: jointly learns three toxicity endpoints (oral, dermal, inhalation) with learnable task weights.
- **Robustness mechanisms**: modality dropout and fingerprint soft masking for improved generalization.
![Model Structure](Figures/model.png)

## Dependencies

- Python ≥ 3.9
- PyTorch ≥ 2.0
- PyTorch Geometric ≥ 2.3
- RDKit ≥ 2025
- pandas, numpy, scikit-learn
- openpyxl 

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/Tri-CGC.git
cd Tri-CGC

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch_geometric
pip install rdkit-pypi pandas numpy scikit-learn openpyxl
```

## Quick Start

### 1. Prepare Your Data

The dataset should be an Excel (`.xlsx`) or CSV file with the following columns:

| SMILES | GHS_oral | GHS_dermal | GHS_inhalation |
|--------|----------|------------|----------------|
| CC(C)Oc1ccc... | 0 | 1 | -1 |
| ... | ... | ... | ... |

- **SMILES**: canonical SMILES string of the compound
- **GHS_oral / GHS_dermal / GHS_inhalation**: binary toxicity labels (0 = non-toxic, 1 = toxic). Use -1 for unknown/missing labels.

### 2.Inference with Pretrained Weights


```bash

python scripts/predict.py \
    --model-path model/model.pth \
    --train-file data/traindata.xlsx \
    --smiles "CCO" "CC(=O)Oc1ccccc1C(=O)O" "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1" \
```

### 3.Model Training
```bash

python scripts/train_binary.py \
    --train-file data/traindata.xlsx \
    --val-file data/valdata.xlsx \
    --test-file data/testdata.xlsx \
    --output-dir outputs
```

## License


This project is released for academic and non-commercial research use only.

Commercial use is prohibited without prior written permission.

See the LICENSE file for details.
