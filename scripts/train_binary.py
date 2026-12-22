from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tricgc.config import build_config  # noqa: E402
from tricgc.training import run_training  # noqa: E402


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train one fold of the binary Tri-CGC model from raw data."
    )
    parser.add_argument("--fold", type=int, default=0, help="Fold index (0..9). Default: 0.")
    parser.add_argument(
        "--modalities",
        type=str,
        default="graph,smiles,fp",
        help="Comma-separated modalities to enable (subset of graph,smiles,fp).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing {fold}_fold_traindata.xlsx, {fold}_fold_valdata.xlsx, testdata.xlsx.",
    )
    parser.add_argument("--train-file", type=str, default=None, help="Explicit path to raw train file.")
    parser.add_argument("--val-file", type=str, default=None, help="Explicit path to raw validation file.")
    parser.add_argument("--test-file", type=str, default=None, help="Explicit path to raw test file.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints and logs (default: <repo>/outputs).",
    )
    parser.add_argument(
        "--smiles-col",
        type=str,
        default=None,
        help="SMILES column name (default: SMILES, auto-detects Standardized_SMILES if missing).",
    )
    parser.add_argument(
        "--label-cols",
        type=str,
        default=None,
        help="Comma-separated binary label columns (default: GHS_oral,GHS_dermal,GHS_inhalation).",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=["fixed", "search"],
        default="fixed",
        help="'fixed' uses 0.5; 'search' finds F1-optimal thresholds on validation set.",
    )
    parser.add_argument(
        "--legacy-fold-hparams",
        action="store_true",
        help="Reproduce the per-fold hyper-parameters of the original Dec 2026 scripts.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--patience", type=int, default=None, help="Override early-stopping patience.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--device", type=str, default="auto", help="cuda, cpu, or auto.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    label_cols = (
        tuple(c.strip() for c in args.label_cols.split(",") if c.strip())
        if args.label_cols
        else None
    )

    cfg = build_config(
        fold=args.fold,
        modalities=args.modalities,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        test_file=args.test_file,
        legacy_fold_hparams=args.legacy_fold_hparams,
        device=args.device,
        label_cols=label_cols,
        smiles_col=args.smiles_col,
    )
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.patience is not None:
        cfg.patience = args.patience
    if args.seed is not None:
        cfg.seed = args.seed

    run_training(cfg, threshold_mode=args.threshold_mode)


if __name__ == "__main__":
    main()
