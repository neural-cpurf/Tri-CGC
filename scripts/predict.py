"""Run acute toxicity inference using a trained binary Tri-CGC checkpoint (.pth).

Features
--------
1. Automatically inspects the checkpoint ``state_dict`` to infer enabled
   modalities (graph / smiles / fp), TextCNN kernel sizes, expert counts, and
   output dimensions — works seamlessly with both newly trained checkpoints
   and legacy checkpoints (including fold 3's 5-kernel layout or single-modality
   checkpoints).
2. Supports two input modes:
   - ``--smiles``: predict directly on one or more SMILES passed on CLI.
   - ``--input-file``: batch-predict on an Excel/CSV/TSV table (defaults to
     ``代码/datasets/10_fold_v2/testdata.xlsx`` when neither is specified),
     preserving all original columns and row alignment even if invalid SMILES
     are present.
3. Automatically computes and prints evaluation metrics (AUC/ACC/F1/MCC/etc.)
   when ground-truth binary label columns are present in ``--input-file``.

Usage examples
--------------
# 1. Predict directly on SMILES strings using fold-2 checkpoint
python scripts/predict.py --fold 2 \
    --model-path 代码/scripts/model/2_fold_best_model_trimodel_cgc.pth \
    --smiles "CCO" "CC(=O)Oc1ccccc1C(=O)O" "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1"

# 2. Batch-predict on testdata.xlsx and save predictions to Excel
python scripts/predict.py --fold 2 \
    --model-path 代码/scripts/model/2_fold_best_model_trimodel_cgc.pth \
    --input-file 代码/datasets/10_fold_v2/testdata.xlsx \
    --output-file outputs/predictions/fold2_test_predictions.xlsx

# 3. Predict with custom per-task thresholds and gate contribution analysis
python scripts/predict.py --fold 2 \
    --model-path 代码/scripts/model/2_fold_best_model_trimodel_cgc.pth \
    --thresholds 0.50,0.45,0.50 --gate-analysis
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tricgc.config import Config, build_config  # noqa: E402
from tricgc.data import GraphSmilesDataset, load_table, process_dataframe  # noqa: E402
from tricgc.metrics import calculate_metrics_dict, sigmoid_probs  # noqa: E402
from tricgc.models import SmilesTokenizer  # noqa: E402
from tricgc.training import build_model, print_gate_analysis  # noqa: E402
from tricgc.utils import ignore_warnings, set_seed, silence_rdkit_logs  # noqa: E402


def infer_config_from_state_dict(state_dict: dict, cfg: Config) -> tuple[Config, int | None]:
    """Auto-configure modalities, TextCNN kernels, and expert counts from checkpoint."""
    keys = list(state_dict.keys())

    has_graph = any(k.startswith("attentive_fp.") for k in keys)
    has_smiles = any(k.startswith("smiles_encoder.") for k in keys)
    has_fp = any(k.startswith("fingerprint_mlp.") for k in keys)

    modalities = []
    if has_graph:
        modalities.append("graph")
    if has_smiles:
        modalities.append("smiles")
    if has_fp:
        modalities.append("fp")
    if not modalities:
        raise ValueError("Checkpoint does not contain any recognizable Tri-CGC encoder weights.")
    cfg.set_modalities(modalities)

    # Infer expert counts from CGC keys
    def _count_indexed(prefix: str) -> int:
        pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.")
        idxs = {int(m.group(1)) for k in keys if (m := pat.match(k))}
        return (max(idxs) + 1) if idxs else 0

    if has_graph:
        cfg.num_graph_experts = _count_indexed("cgc.graph_experts")
    if has_smiles:
        cfg.num_smiles_experts = _count_indexed("cgc.smiles_experts")
    if has_fp:
        cfg.num_fp_experts = _count_indexed("cgc.fp_experts")
    if any(k.startswith("cgc.specific_experts.0.") for k in keys):
        cfg.num_specific_experts = _count_indexed("cgc.specific_experts.0")
    else:
        cfg.num_specific_experts = 0

    # Infer expert hidden dims from CGC keys
    if "cgc.task_towers.0.0.weight" in state_dict:
        cfg.cgc_expert_hidden = int(state_dict["cgc.task_towers.0.0.weight"].shape[1])
    if "cgc.specific_experts.0.0.net.0.weight" in state_dict:
        cfg.task_expert_hidden = int(state_dict["cgc.specific_experts.0.0.net.0.weight"].shape[0])

    # Infer Graph encoder dims/layers if present
    if has_graph:
        if "attentive_fp.atom_embedding.weight" in state_dict:
            cfg.graph_hidden_dim = int(state_dict["attentive_fp.atom_embedding.weight"].shape[0])
            cfg.atom_dim = int(state_dict["attentive_fp.atom_embedding.weight"].shape[1])
        if "attentive_fp.output_layer.weight" in state_dict:
            cfg.graph_output_dim = int(state_dict["attentive_fp.output_layer.weight"].shape[0])
        cfg.atom_layers = _count_indexed("attentive_fp.atom_layers")
        cfg.mol_layers = _count_indexed("attentive_fp.mol_layers")
        if "attentive_fp.atom_layers.0.att" in state_dict:
            cfg.heads = int(state_dict["attentive_fp.atom_layers.0.att"].shape[1])

    # Infer FingerprintMLP dims if present
    if has_fp:
        fp_linear_pat = re.compile(r"^fingerprint_mlp\.network\.(\d+)\.weight$")
        fp_linears = []
        for k in keys:
            m = fp_linear_pat.match(k)
            if m and state_dict[k].ndim == 2:
                fp_linears.append((int(m.group(1)), state_dict[k].shape))
        fp_linears.sort(key=lambda x: x[0])
        if fp_linears:
            cfg.fp_input_dim = int(fp_linears[0][1][1])
            cfg.fp_hidden_dims = tuple(int(shape[0]) for _, shape in fp_linears[:-1])
            cfg.fp_output_dim = int(fp_linears[-1][1][0])

    # Infer TextCNN kernel sizes, filters, embedding dim, and expected vocab size
    expected_vocab_size = None
    if has_smiles:
        emb_w = state_dict["smiles_encoder.embedding.weight"]
        expected_vocab_size = int(emb_w.shape[0])
        cfg.smiles_embedding_dim = int(emb_w.shape[1])

        conv_pat = re.compile(r"^smiles_encoder\.convs\.(\d+)\.weight$")
        convs = []
        for k in keys:
            m = conv_pat.match(k)
            if m:
                convs.append((int(m.group(1)), state_dict[k].shape))
        convs.sort(key=lambda x: x[0])
        if convs:
            cfg.cnn_filters = int(convs[0][1][0])
            cfg.cnn_kernel_sizes = tuple(int(shape[2]) for _, shape in convs)
        cfg.smiles_out_dim = int(state_dict["smiles_encoder.fc.weight"].shape[0])

    # Infer num_tasks & num_classes from task towers
    n_tasks = _count_indexed("cgc.task_towers")
    if n_tasks > 0:
        cfg.num_tasks = n_tasks
        last_w_key = "cgc.task_towers.0.4.weight"
        if last_w_key in state_dict:
            cfg.num_classes = int(state_dict[last_w_key].shape[0])

    print(
        f"[Checkpoint Auto-Config] modalities={','.join(modalities)} | "
        f"experts=(G:{cfg.num_graph_experts}, S:{cfg.num_smiles_experts}, "
        f"F:{cfg.num_fp_experts}, Spec:{cfg.num_specific_experts}) | "
        f"cgc_hidden={cfg.cgc_expert_hidden} | task_hidden={cfg.task_expert_hidden} | "
        f"cnn_kernels={cfg.cnn_kernel_sizes if has_smiles else 'N/A'} | "
        f"expected_vocab={expected_vocab_size}"
    )
    return cfg, expected_vocab_size


def resolve_tokenizer(
    cfg: Config,
    model_path: Path,
    vocab_path: Path | None,
    expected_vocab_size: int | None,
) -> SmilesTokenizer:
    """Load vocabulary from JSON if compatible, otherwise rebuild from training data."""
    if not cfg.use_smiles:
        return SmilesTokenizer(max_len=cfg.smiles_max_len)

    # 1. Try explicit --vocab-path or sidecar vocab JSON files next to checkpoint
    candidate_paths: list[Path] = []
    if vocab_path is not None:
        candidate_paths.append(vocab_path)
    else:
        candidate_paths.extend([
            model_path.parent / f"{cfg.fold}_fold_smiles_vocab.json",
            model_path.parent / "smiles_vocab.json",
            cfg.vocab_save_path,
            cfg.latest_vocab_save_path,
        ])

    for cand in candidate_paths:
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                raw_vocab = json.load(f, object_pairs_hook=OrderedDict)
            if expected_vocab_size is None or len(raw_vocab) == expected_vocab_size:
                print(f"[Tokenizer] Loaded vocabulary ({len(raw_vocab)} tokens) from: {cand}")
                return SmilesTokenizer(vocab=raw_vocab, max_len=cfg.smiles_max_len)
            print(
                f"[Tokenizer] Skipping {cand}: vocab size {len(raw_vocab)} != "
                f"checkpoint embedding size {expected_vocab_size}."
            )

    # 2. Rebuild deterministically from the fold's raw training file
    print(f"[Tokenizer] Rebuilding vocabulary from training file: {cfg.train_path}")
    df_train = load_table(cfg.train_path)
    train_smiles, _ = process_dataframe(df_train, cfg, "Train (Vocab Rebuild)")
    tokenizer = SmilesTokenizer(max_len=cfg.smiles_max_len)
    tokenizer.build_vocab(train_smiles)

    if expected_vocab_size is not None and len(tokenizer.vocab) != expected_vocab_size:
        raise ValueError(
            f"Rebuilt vocabulary size ({len(tokenizer.vocab)}) does not match checkpoint "
            f"embedding size ({expected_vocab_size}). Please pass the matching --fold, "
            f"--train-file, or --vocab-path used when training {model_path.name}."
        )
    return tokenizer


def canonicalize_smiles_list(raw_smiles: list[str]) -> tuple[list[int], list[str], list[str | None]]:
    """Canonicalize SMILES while tracking original row indices for 1:1 alignment."""
    valid_row_indices: list[int] = []
    valid_smiles: list[str] = []
    canonical_all: list[str | None] = []

    for idx, smi in enumerate(raw_smiles):
        s = "" if pd.isna(smi) else str(smi).strip()
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is not None:
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            valid_row_indices.append(idx)
            valid_smiles.append(can_smi)
            canonical_all.append(can_smi)
        else:
            canonical_all.append(None)

    return valid_row_indices, valid_smiles, canonical_all


def run_inference(
    model,
    smiles_list: list[str],
    tokenizer: SmilesTokenizer,
    cfg: Config,
    device: torch.device,
    batch_size: int = 64,
    collect_gates: bool = False,
) -> tuple[np.ndarray, list[np.ndarray] | None]:
    """Run batched forward pass and return logits array of shape [N_valid, num_tasks]."""
    dummy_labels = np.full((len(smiles_list), cfg.num_tasks), -1, dtype=np.int64)
    dataset = GraphSmilesDataset(smiles_list, dummy_labels, tokenizer, cfg, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.eval()
    all_logits = [[] for _ in range(cfg.num_tasks)]
    running_gates = [None] * cfg.num_tasks if collect_gates else None

    with torch.no_grad():
        for batch in loader:
            graphs = batch[0].to(device)
            ids = batch[1].to(device)
            fps = batch[2].to(device)
            outputs, _ = model(data=graphs, fps=fps, smiles_seq=ids, modality_mask=None)
            for i, (logits, gate_w) in enumerate(outputs):
                all_logits[i].extend(logits.squeeze(-1).cpu().numpy().tolist())
                if collect_gates:
                    gw = gate_w.detach().cpu().numpy() if isinstance(gate_w, torch.Tensor) else gate_w
                    if gw.ndim > 1:
                        gw = gw.mean(axis=0)
                    running_gates[i] = gw if running_gates[i] is None else (running_gates[i] + gw)

    logits_mat = np.column_stack([np.asarray(x, dtype=np.float64) for x in all_logits])
    avg_gates = None
    if collect_gates:
        avg_gates = [
            w / max(1, len(loader)) if w is not None else np.zeros(1)
            for w in running_gates
        ]
    return logits_mat, avg_gates


def evaluate_if_labels_present(
    df: pd.DataFrame,
    valid_row_indices: list[int],
    logits_mat: np.ndarray,
    cfg: Config,
    thresholds: list[float],
) -> None:
    """If ground-truth binary label columns exist in df, print test metrics."""
    present_cols = [c for c in cfg.label_cols if c in df.columns]
    if len(present_cols) != len(cfg.label_cols):
        return

    print("\n>>> EVALUATION METRICS (Ground-truth labels detected in input file) <<<")
    metric_keys = ["acc", "prec", "rec", "spec", "mcc", "f1", "auc"]
    rows = []
    for i, (task_name, col) in enumerate(zip(cfg.task_names, cfg.label_cols)):
        raw_y = df.iloc[valid_row_indices][col].to_numpy()
        valid_mask = ~pd.isna(raw_y)
        if valid_mask.sum() == 0:
            continue
        y_true = raw_y[valid_mask].astype(int)
        y_logits = logits_mat[valid_mask, i]
        m = calculate_metrics_dict(
            y_logits,
            y_true,
            i,
            prefix="eval",
            threshold=thresholds[i],
            task_name=task_name,
        )
        rows.append({
            "Task": task_name,
            "N": int(valid_mask.sum()),
            "Thr": thresholds[i],
            **{k: round(float(m[f"eval_{task_name}_{k}"]), 4) for k in metric_keys},
        })

    if rows:
        avg_row = {
            "Task": "AVG",
            "N": "-",
            "Thr": "-",
            **{k: round(float(np.mean([r[k] for r in rows])), 4) for k in metric_keys},
        }
        rows.append(avg_row)
        print(pd.DataFrame(rows).to_string(index=False))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load a trained binary Tri-CGC checkpoint (.pth) for inference/prediction."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the .pth checkpoint. Defaults to outputs/model/{fold}_fold_best_model_trimodel_cgc.pth.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Fold index used to resolve default checkpoint / training file for vocab rebuild (default: 0).",
    )
    parser.add_argument(
        "--vocab-path",
        type=str,
        default=None,
        help="Optional path to smiles_vocab.json. Auto-detected or rebuilt from train file if omitted.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing fold Excel files (default: 代码/datasets/10_fold_v2).",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default=None,
        help="Optional training file used to rebuild SMILES vocabulary if no matching vocab JSON exists.",
    )
    parser.add_argument(
        "--smiles",
        type=str,
        nargs="+",
        default=None,
        help="One or more SMILES strings for direct CLI inference.",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="Excel/CSV/TSV file containing a SMILES column for batch inference (default: testdata.xlsx).",
    )
    parser.add_argument(
        "--smiles-col",
        type=str,
        default="SMILES",
        help="SMILES column name in --input-file (auto-detects Standardized_SMILES / smiles if missing).",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="Output .xlsx or .csv path for saving predictions.",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default="0.5,0.5,0.5",
        help="Comma-separated probability thresholds for Oral,Dermal,Inhal (default: 0.5,0.5,0.5).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--gate-analysis", action="store_true", help="Print average modality gate weights.")
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto.")
    return parser


def main() -> None:
    ignore_warnings()
    silence_rdkit_logs()
    args = build_argparser().parse_args()

    cfg = build_config(
        fold=args.fold,
        data_dir=args.data_dir,
        train_file=args.train_file,
        device=args.device,
        smiles_col=args.smiles_col,
    )
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    model_path = Path(args.model_path) if args.model_path else cfg.model_save_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}\n"
            "Pass --model-path <path/to/model.pth> (e.g. 代码/scripts/model/2_fold_best_model_trimodel_cgc.pth)."
        )

    print(f"[Model] Loading checkpoint: {model_path} (device={device})")
    state_dict = torch.load(model_path, map_location=device)
    cfg, expected_vocab_size = infer_config_from_state_dict(state_dict, cfg)

    thresholds = [float(t.strip()) for t in args.thresholds.split(",") if t.strip()]
    if len(thresholds) != cfg.num_tasks:
        raise ValueError(f"--thresholds must provide {cfg.num_tasks} values, got {len(thresholds)}.")

    vocab_path = Path(args.vocab_path) if args.vocab_path else None
    tokenizer = resolve_tokenizer(cfg, model_path, vocab_path, expected_vocab_size)

    model = build_model(cfg, tokenizer).to(device)
    model.load_state_dict(state_dict, strict=True)
    print("[Model] Weights loaded strictly with exact match.")

    # Prepare input table (either CLI --smiles or --input-file / default testdata.xlsx)
    if args.smiles:
        df_in = pd.DataFrame({cfg.smiles_col: args.smiles})
        input_desc = f"{len(args.smiles)} CLI SMILES"
        default_out = None
    else:
        in_path = Path(args.input_file) if args.input_file else cfg.test_path
        df_in = load_table(in_path)
        input_desc = str(in_path)
        default_out = cfg.output_dir / "predictions" / f"fold{cfg.fold}_{model_path.stem}_predictions.xlsx"

    smiles_col = cfg.smiles_col
    if smiles_col not in df_in.columns:
        for cand in ("SMILES", "Standardized_SMILES", "smiles", "canonical_smiles", "random_SMILES"):
            if cand in df_in.columns:
                smiles_col = cand
                break
        else:
            raise ValueError(f"SMILES column '{cfg.smiles_col}' not found. Available: {list(df_in.columns)}")

    print(f"\n[Input] Running inference on: {input_desc} (rows={len(df_in)}, smiles_col='{smiles_col}')")
    valid_idx, valid_smiles, canonical_all = canonicalize_smiles_list(df_in[smiles_col].tolist())
    if not valid_smiles:
        raise ValueError("No valid SMILES found in input.")
    print(f"[Input] Valid molecules: {len(valid_smiles)} / {len(df_in)}")

    logits_mat, avg_gates = run_inference(
        model,
        valid_smiles,
        tokenizer,
        cfg,
        device,
        batch_size=args.batch_size,
        collect_gates=args.gate_analysis,
    )
    probs_mat = sigmoid_probs(logits_mat)

    # Assemble output DataFrame aligned 1:1 with input rows
    df_out = df_in.copy()
    df_out["Canonical_SMILES"] = canonical_all
    df_out["Valid_SMILES"] = [c is not None for c in canonical_all]

    for i, task in enumerate(cfg.task_names):
        prob_col = np.full(len(df_in), np.nan, dtype=np.float64)
        pred_col = np.full(len(df_in), np.nan, dtype=np.float64)
        prob_col[valid_idx] = np.round(probs_mat[:, i], 4)
        pred_col[valid_idx] = (probs_mat[:, i] >= thresholds[i]).astype(int)
        df_out[f"{task}_prob"] = prob_col
        df_out[f"{task}_pred"] = pd.Series(pred_col, dtype="Int64")

    if args.gate_analysis and avg_gates is not None:
        print_gate_analysis(cfg, avg_gates)

    # Print preview or full CLI results
    preview_cols = [smiles_col] + [
        c for t in cfg.task_names for c in (f"{t}_prob", f"{t}_pred")
    ]
    print("\n>>> PREDICTIONS <<<")
    n_show = len(df_out) if args.smiles else min(10, len(df_out))
    print(df_out[preview_cols].head(n_show).to_string(index=False))
    if not args.smiles and len(df_out) > n_show:
        print(f"... ({len(df_out) - n_show} more rows)")

    if not args.smiles:
        evaluate_if_labels_present(df_in, valid_idx, logits_mat, cfg, thresholds)

    out_path = Path(args.output_file) if args.output_file else default_out
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".csv":
            df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
        else:
            df_out.to_excel(out_path, index=False)
        print(f"\n[Saved] Predictions written to: {out_path}")


if __name__ == "__main__":
    main()
