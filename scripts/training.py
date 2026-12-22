"""Training, evaluation, threshold calibration, and early-stopping logic."""

from __future__ import annotations

import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import f1_score, matthews_corrcoef
from torch_geometric.loader import DataLoader

from .config import Config
from .data import (
    GraphSmilesDataset,
    calculate_class_weights,
    calculate_pos_weights,
    load_table,
    process_dataframe,
    process_multiclass_dataframe,
)
from .losses import MaskedBCEWithLogitsLoss, MaskedCrossEntropyLoss, MaskedOrdinalCostLoss
from .metrics import (
    calculate_metrics_dict,
    calculate_multiclass_metrics_dict,
    find_optimal_threshold,
    sigmoid_probs,
    softmax_probs,
)
from .models import (
    FingerprintMLP,
    GATv2,
    Prediction_model,
    SmilesTextCNN,
    SmilesTokenizer,
    UncertaintyWeighting,
)
from .utils import ignore_warnings, set_seed, silence_rdkit_logs


# ===========================================================================
# Model / optimizer construction
# ===========================================================================

def build_model(cfg: Config, tokenizer: SmilesTokenizer) -> Prediction_model:
    """Construct the full Tri-CGC model for the enabled modalities."""
    attentive_fp = None
    if cfg.use_graph:
        attentive_fp = GATv2(
            atom_dim=cfg.atom_dim,
            bond_dim=cfg.bond_dim,
            hidden_dim=cfg.graph_hidden_dim,
            atom_layers=cfg.atom_layers,
            mol_layers=cfg.mol_layers,
            output_dim=cfg.graph_output_dim,
            dropout=cfg.graph_dropout,
            heads=cfg.heads,
        )

    smiles_encoder = None
    if cfg.use_smiles:
        smiles_encoder = SmilesTextCNN(
            vocab_size=len(tokenizer.vocab),
            embedding_dim=cfg.smiles_embedding_dim,
            output_dim=cfg.smiles_out_dim,
            kernel_sizes=cfg.cnn_kernel_sizes,
            num_filters=cfg.cnn_filters,
            dropout=cfg.cnn_dropout,
        )

    fingerprint_mlp = None
    if cfg.use_fp:
        fingerprint_mlp = FingerprintMLP(
            input_dim=cfg.fp_input_dim,
            hidden_dims=cfg.fp_hidden_dims,
            output_dim=cfg.fp_output_dim,
            dropout=cfg.fp_dropout,
        )

    return Prediction_model(
        attentive_fp=attentive_fp,
        smiles_encoder=smiles_encoder,
        fingerprint_mlp=fingerprint_mlp,
        use_graph=cfg.use_graph,
        use_smiles=cfg.use_smiles,
        use_fp=cfg.use_fp,
        graph_embed_dim=cfg.graph_output_dim,
        smiles_embed_dim=cfg.smiles_out_dim,
        fp_embed_dim=cfg.fp_output_dim,
        num_graph_experts=cfg.num_graph_experts,
        num_smiles_experts=cfg.num_smiles_experts,
        num_fp_experts=cfg.num_fp_experts,
        num_specific_experts=cfg.num_specific_experts,
        num_tasks=cfg.num_tasks,
        expert_hidden=cfg.cgc_expert_hidden,
        task_expert_hidden=cfg.task_expert_hidden,
        num_classes=cfg.num_classes,
    )


def make_optimizer(cfg: Config, model: Prediction_model, loss_weighting) -> optim.Optimizer:
    optimizer_params = []
    if model.attentive_fp is not None:
        optimizer_params.append({"params": model.attentive_fp.parameters(), "lr": cfg.lr_graph})
    if model.smiles_encoder is not None:
        optimizer_params.append({"params": model.smiles_encoder.parameters(), "lr": cfg.lr_smiles})
    if model.fingerprint_mlp is not None:
        optimizer_params.append({"params": model.fingerprint_mlp.parameters(), "lr": cfg.lr_fp})
    optimizer_params.append({"params": model.cgc.parameters(), "lr": cfg.lr_cgc})
    optimizer_params.append({"params": loss_weighting.parameters(), "lr": 1e-3})
    return optim.AdamW(optimizer_params, weight_decay=cfg.weight_decay)


def make_criterions(cfg: Config, pos_weights, device):
    return [
        MaskedBCEWithLogitsLoss(pos_weight=pw.to(device)).to(device)
        for pw in pos_weights
    ]


def _save_vocab(tokenizer: SmilesTokenizer, cfg: Config) -> None:
    for target in (cfg.vocab_save_path, cfg.latest_vocab_save_path):
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                json.dump(tokenizer.vocab, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"Warning: Failed to save vocabulary to {target}. Error: {e}")
    print(f"Vocabulary saved to: {cfg.vocab_save_path}")


# ===========================================================================
# Binary training & evaluation
# ===========================================================================

def print_gate_analysis(cfg: Config, epoch_gate_weights) -> None:
    """Print average modality/task-expert gate contributions per task."""
    print("\n[Gate Analysis] Average Modal Contribution:")
    idx = 0
    indices = {}
    if cfg.use_graph:
        indices["Graph"] = (idx, idx + cfg.num_graph_experts)
        idx += cfg.num_graph_experts
    if cfg.use_smiles:
        indices["SMILES"] = (idx, idx + cfg.num_smiles_experts)
        idx += cfg.num_smiles_experts
    if cfg.use_fp:
        indices["FP"] = (idx, idx + cfg.num_fp_experts)
        idx += cfg.num_fp_experts
    indices["Specific"] = (idx, idx + cfg.num_specific_experts)

    for task_i, weights in enumerate(epoch_gate_weights):
        task_name = cfg.task_names[task_i]
        info_str = f"  Task {task_name:<7}: "
        for name, (start, end) in indices.items():
            modal_weight = weights[start:end].sum()
            info_str += f"{name}={modal_weight:.3f} | "
        print(info_str)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterions,
    loss_weighting,
    device,
    cfg: Config,
    epoch_idx: int,
):
    """One binary training epoch; returns ``(epoch_log, train_metrics)``."""
    model.train()
    train_loss_sum = 0.0
    batches = 0
    train_task_losses = [0.0] * cfg.num_tasks
    train_logits_all = [[] for _ in range(cfg.num_tasks)]
    train_labels_all = [[] for _ in range(cfg.num_tasks)]
    running_gate_weights = [None] * cfg.num_tasks

    for batch_data in loader:
        graphs = batch_data[0].to(device)
        input_ids = batch_data[1].to(device)
        fps = batch_data[2].to(device)
        labels = batch_data[3].to(device)

        modality_mask = [0, 0, 0]
        if cfg.use_modality_dropout and epoch_idx >= cfg.modality_dropout_start_epoch:
            rand_val = random.random()
            if rand_val < cfg.graph_drop_rate:
                modality_mask = [1, 0, 0]
            elif rand_val < (cfg.graph_drop_rate + cfg.smiles_drop_rate):
                modality_mask = [0, 1, 0]
            elif rand_val < (cfg.graph_drop_rate + cfg.smiles_drop_rate + cfg.fp_drop_rate):
                modality_mask = [0, 0, 1]

        optimizer.zero_grad()
        outputs, _ = model(data=graphs, fps=fps, smiles_seq=input_ids, modality_mask=modality_mask)

        loss_list_tensor = []
        for i, (out_tuple, crit) in enumerate(zip(outputs, criterions)):
            logits, gate_w_batch = out_tuple

            curr_gate_w = gate_w_batch
            if isinstance(curr_gate_w, torch.Tensor):
                curr_gate_w = curr_gate_w.detach().cpu().numpy()
            if curr_gate_w.ndim > 1:
                curr_gate_w = curr_gate_w.mean(axis=0)
            if running_gate_weights[i] is None:
                running_gate_weights[i] = curr_gate_w
            else:
                running_gate_weights[i] += curr_gate_w

            loss = crit(logits, labels[:, i])
            loss_list_tensor.append(loss)
            train_task_losses[i] += loss.item()

            with torch.no_grad():
                mask = labels[:, i] != -1
                if mask.sum() > 0:
                    train_logits_all[i].extend(logits[mask].cpu().numpy())
                    train_labels_all[i].extend(labels[mask, i].cpu().numpy())

        total_loss_batch = loss_weighting(loss_list_tensor)
        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        train_loss_sum += total_loss_batch.item()
        batches += 1

    avg_gate_weights = []
    if batches > 0:
        for w in running_gate_weights:
            avg_gate_weights.append(w / batches if w is not None else np.zeros(1))
    print_gate_analysis(cfg, avg_gate_weights)

    epoch_log = {"epoch": epoch_idx, "train_total_loss": train_loss_sum / max(1, batches)}
    train_metrics = {}
    for i, task_name in enumerate(cfg.task_names):
        avg_task_loss = train_task_losses[i] / max(1, batches)
        epoch_log[f"train_{task_name}_loss"] = avg_task_loss
        task_metrics = calculate_metrics_dict(
            train_logits_all[i],
            train_labels_all[i],
            i,
            prefix="train",
            threshold=0.5,
            task_name=task_name,
        )
        epoch_log.update(task_metrics)
        train_metrics[f"train_{task_name}_loss"] = avg_task_loss
        train_metrics.update(task_metrics)

    return epoch_log, train_metrics


def evaluate_detailed(
    model,
    loader,
    criterions,
    device,
    cfg: Config,
    loss_weighting=None,
    prefix: str = "val",
    threshold_mode: str = "fixed",
    task_thresholds=None,
    collect_gates: bool = False,
) -> dict:
    """Evaluate binary classification metrics on a DataLoader."""
    model.eval()
    total_loss = 0.0
    task_losses_sum = [0.0] * cfg.num_tasks
    all_logits = [[] for _ in range(cfg.num_tasks)]
    all_labels = [[] for _ in range(cfg.num_tasks)]
    running_gate_weights = [None] * cfg.num_tasks if collect_gates else None

    with torch.no_grad():
        for batch_data in loader:
            graphs = batch_data[0].to(device)
            input_ids = batch_data[1].to(device)
            fps = batch_data[2].to(device)
            labels = batch_data[3].to(device)

            outputs, _ = model(data=graphs, fps=fps, smiles_seq=input_ids, modality_mask=None)

            batch_loss_list = []
            for i, (out_tuple, crit) in enumerate(zip(outputs, criterions)):
                logits, gate_w_batch = out_tuple
                loss = crit(logits, labels[:, i])
                batch_loss_list.append(loss)
                task_losses_sum[i] += loss.item()

                mask = labels[:, i] != -1
                if mask.sum() > 0:
                    all_logits[i].extend(logits[mask].cpu().numpy())
                    all_labels[i].extend(labels[mask, i].cpu().numpy())

                if collect_gates:
                    curr_gate_w = gate_w_batch
                    if isinstance(curr_gate_w, torch.Tensor):
                        curr_gate_w = curr_gate_w.detach().cpu().numpy()
                    if curr_gate_w.ndim > 1:
                        curr_gate_w = curr_gate_w.mean(axis=0)
                    if running_gate_weights[i] is None:
                        running_gate_weights[i] = curr_gate_w
                    else:
                        running_gate_weights[i] += curr_gate_w

            if loss_weighting:
                total_loss += loss_weighting(batch_loss_list).item()
            else:
                total_loss += sum(l.item() for l in batch_loss_list)

    avg_total_loss = total_loss / max(1, len(loader))
    results = {f"{prefix}_loss": avg_total_loss}

    avg_aucs, avg_f1s, avg_accs, avg_mccs = [], [], [], []
    for i in range(cfg.num_tasks):
        task_name = cfg.task_names[i]
        results[f"{prefix}_{task_name}_loss"] = task_losses_sum[i] / max(1, len(loader))

        if task_thresholds is not None:
            best_thresh = task_thresholds[i]
        elif threshold_mode == "search" and len(all_labels[i]) > 0:
            best_thresh = find_optimal_threshold(all_labels[i], sigmoid_probs(all_logits[i]))
        else:
            best_thresh = 0.5
        results[f"{prefix}_{task_name}_best_thresh"] = best_thresh

        m = calculate_metrics_dict(
            all_logits[i],
            all_labels[i],
            i,
            prefix,
            threshold=best_thresh,
            task_name=task_name,
        )
        results.update(m)
        avg_aucs.append(m[f"{prefix}_{task_name}_auc"])
        avg_f1s.append(m[f"{prefix}_{task_name}_f1"])
        avg_accs.append(m[f"{prefix}_{task_name}_acc"])
        avg_mccs.append(m[f"{prefix}_{task_name}_mcc"])

    results[f"{prefix}_avg_auc"] = float(np.mean(avg_aucs)) if avg_aucs else 0.0
    results[f"{prefix}_avg_f1"] = float(np.mean(avg_f1s)) if avg_f1s else 0.0
    results[f"{prefix}_avg_acc"] = float(np.mean(avg_accs)) if avg_accs else 0.0
    results[f"{prefix}_avg_mcc"] = float(np.mean(avg_mccs)) if avg_mccs else 0.0

    if collect_gates:
        results[f"{prefix}_gate_weights"] = [
            w / max(1, len(loader)) if w is not None else np.zeros(1)
            for w in running_gate_weights
        ]
    return results


class EarlyStopping:
    """Early stopping that saves the best checkpoint by validation metric."""

    def __init__(self, patience=7, delta=0, path="checkpoint.pth", mode="max", trace_func=print):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.mode = mode
        self.trace_func = trace_func
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        if self.mode == "min":
            self.monitor_op = np.less
            self.min_delta = -self.delta
        elif self.mode == "max":
            self.monitor_op = np.greater
            self.min_delta = self.delta
        else:
            raise ValueError(f"EarlyStopping mode must be 'min' or 'max', got {mode}")

    def __call__(self, val_score, model):
        score = val_score
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(score, model)
        elif self.monitor_op(score - self.min_delta, self.best_score):
            self.best_score = score
            self.save_checkpoint(score, model)
            self.counter = 0
        else:
            self.counter += 1
            self.trace_func(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, score, model):
        self.trace_func(f"Validation metric improved to {score:.4f}. Saving model to {self.path} ...")
        torch.save(model.state_dict(), self.path)


def load_data(cfg: Config, need_val: bool = True, need_test: bool = True, build_tokenizer: bool = True):
    """Load raw train/val/test tables, canonicalize SMILES, build tokenizer & DataLoaders."""
    pin_mem = cfg.device == "cuda"
    print(f"[Data] Train: {cfg.train_path}")
    df_train = load_table(cfg.train_path)
    df_val = None
    df_test = None
    if need_val:
        print(f"[Data] Val:   {cfg.val_path}")
        df_val = load_table(cfg.val_path)
    if need_test:
        print(f"[Data] Test:  {cfg.test_path}")
        df_test = load_table(cfg.test_path)

    train_smiles, train_labels = process_dataframe(df_train, cfg, "Train")
    val_smiles = val_labels = None
    test_smiles = test_labels = None
    if need_val:
        val_smiles, val_labels = process_dataframe(df_val, cfg, "Val")
    if need_test:
        test_smiles, test_labels = process_dataframe(df_test, cfg, "Test")

    tokenizer = None
    if build_tokenizer:
        tokenizer = SmilesTokenizer(max_len=cfg.smiles_max_len)
        tokenizer.build_vocab(train_smiles)
        _save_vocab(tokenizer, cfg)

    train_dataset = GraphSmilesDataset(train_smiles, train_labels, tokenizer, cfg, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    val_loader = None
    if need_val:
        val_dataset = GraphSmilesDataset(val_smiles, val_labels, tokenizer, cfg, augment=False)
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
        )

    test_loader = None
    if need_test:
        test_dataset = GraphSmilesDataset(test_smiles, test_labels, tokenizer, cfg, augment=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
        )

    return {
        "train_smiles": train_smiles,
        "train_labels": train_labels,
        "val_smiles": val_smiles,
        "val_labels": val_labels,
        "test_smiles": test_smiles,
        "test_labels": test_labels,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "tokenizer": tokenizer,
    }


def run_training(cfg: Config, threshold_mode: str = "fixed") -> dict | None:
    """Train a binary Tri-CGC fold model from raw Excel/CSV files and evaluate on test set."""
    ignore_warnings()
    silence_rdkit_logs()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    print(
        f"=== Training {cfg.tag} | fold {cfg.fold} | device={cfg.device} "
        f"(Graph={cfg.use_graph}, SMILES={cfg.use_smiles}, FP={cfg.use_fp}) ==="
    )
    print(
        f"Experts: G={cfg.num_graph_experts}, S={cfg.num_smiles_experts}, "
        f"F={cfg.num_fp_experts}, Spec={cfg.num_specific_experts}"
    )

    data = load_data(cfg, need_val=True, need_test=True)
    train_loader, val_loader, test_loader = (
        data["train_loader"],
        data["val_loader"],
        data["test_loader"],
    )
    tokenizer = data["tokenizer"]

    pos_weights_list = calculate_pos_weights(data["train_labels"], cfg.num_tasks)

    model = build_model(cfg, tokenizer).to(device)
    loss_weighting = UncertaintyWeighting(cfg.num_tasks).to(device)
    optimizer = make_optimizer(cfg, model, loss_weighting)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    criterions = make_criterions(cfg, pos_weights_list, device)
    early_stopping = EarlyStopping(patience=cfg.patience, path=str(cfg.model_save_path), mode="max")
    history_log = []

    print(f"\nStart Training for {cfg.epochs} epochs...")
    for epoch in range(1, cfg.epochs + 1):
        epoch_log, train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterions, loss_weighting, device, cfg, epoch
        )
        val_results = evaluate_detailed(
            model,
            val_loader,
            criterions,
            device,
            cfg,
            loss_weighting=loss_weighting,
            prefix="val",
            threshold_mode=threshold_mode,
        )
        avg_train_loss = epoch_log["train_total_loss"]

        print(
            f"\nEpoch {epoch:02d}/{cfg.epochs} | Loss: Tr {avg_train_loss:.4f} "
            f"Val {val_results['val_loss']:.4f} | Avg AUC {val_results['val_avg_auc']:.4f}"
        )
        print("-" * 115)
        print(
            f"{'Task':<8} | {'Set':<5} | {'Loss':<7} | {'Thr':<7} | {'Acc':<7} | {'Prec':<7} | "
            f"{'Rec':<7} | {'Spec':<7} | {'MCC':<7} | {'F1':<7} | {'AUC':<7}"
        )
        print("-" * 115)

        metric_keys = ["loss", "best_thresh", "acc", "prec", "rec", "spec", "mcc", "f1", "auc"]
        for task in cfg.task_names:
            t_vals = [train_metrics.get(f"train_{task}_{k}", 0) for k in metric_keys]
            v_vals = [val_results.get(f"val_{task}_{k}", 0) for k in metric_keys]
            print(f"{task:<8} | Train | " + "  ".join(f"{v:.4f}" for v in t_vals))
            print(f"{'':<8} | Val   | " + "  ".join(f"{v:.4f}" for v in v_vals))
            print("-" * 115)

        with torch.no_grad():
            sigmas = torch.exp(loss_weighting.log_vars).cpu().numpy()
            sigma_str = ", ".join(f"{t}: {s:.3f}" for t, s in zip(cfg.task_names, sigmas))
            print(f"[Learned Sigmas] {sigma_str}")

        history_log.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_results["val_loss"],
            **train_metrics,
            **val_results,
        })
        try:
            cfg.log_save_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history_log).to_excel(cfg.log_save_path, index=False)
        except PermissionError:
            pass

        scheduler.step()
        early_stopping(val_results["val_avg_auc"], model)
        if early_stopping.early_stop:
            print("Early stopping triggered. Halting training.")
            break

    print("\n" + "=" * 115)
    print("Training Completed. Loading Best Model for Test Set Evaluation...")
    try:
        model.load_state_dict(torch.load(cfg.model_save_path, map_location=device))
        print(f"Successfully loaded best model from {cfg.model_save_path}")
    except Exception as e:
        print(f"Failed to load best model: {e}")
        return None

    best_thresholds = None
    if threshold_mode == "search":
        val_results_best = evaluate_detailed(
            model,
            val_loader,
            criterions,
            device,
            cfg,
            loss_weighting=None,
            prefix="val",
            threshold_mode="search",
        )
        best_thresholds = [val_results_best[f"val_{task}_best_thresh"] for task in cfg.task_names]
        print("\n[Optimal Thresholds Computed on Validation Set using Best Model]")
        for t_name, thresh in zip(cfg.task_names, best_thresholds):
            print(f"  - {t_name}: {thresh:.4f}")

    test_results = evaluate_detailed(
        model,
        test_loader,
        criterions,
        device,
        cfg,
        loss_weighting=None,
        prefix="test",
        threshold_mode=threshold_mode,
        task_thresholds=best_thresholds,
    )

    print("\n>>> FINAL TEST SET RESULTS <<<")
    print("-" * 115)
    print(
        f"{'Task':<8} | {'Set':<5} | {'Loss':<7} | {'Thr':<7} | {'Acc':<7} | {'Prec':<7} | "
        f"{'Rec':<7} | {'Spec':<7} | {'MCC':<7} | {'F1':<7} | {'AUC':<7}"
    )
    print("-" * 115)

    metric_keys = ["loss", "best_thresh", "acc", "prec", "rec", "spec", "mcc", "f1", "auc"]
    test_agg = {k: [] for k in metric_keys}
    final_test_log = []
    for task in cfg.task_names:
        te_vals = [test_results.get(f"test_{task}_{k}", 0) for k in metric_keys]
        for k, v in zip(metric_keys, te_vals):
            test_agg[k].append(v)
        print(f"{task:<8} | Test  | " + "  ".join(f"{v:.4f}" for v in te_vals))
        task_res = {"Task": task}
        task_res.update({k: v for k, v in zip(metric_keys, te_vals)})
        final_test_log.append(task_res)
    print("-" * 115)

    te_means = [float(np.mean(test_agg[k])) for k in metric_keys]
    print(f"{'AVG':<8} | Test  | " + "  ".join(f"{v:.4f}" for v in te_means))
    print("=" * 115)

    avg_res = {"Task": "AVG"}
    avg_res.update({k: v for k, v in zip(metric_keys, te_means)})
    final_test_log.append(avg_res)
    try:
        cfg.test_result_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(final_test_log).to_excel(cfg.test_result_path, index=False)
        print(f"Test results saved to: {cfg.test_result_path}")
    except Exception as e:
        print(f"Failed to save test results: {e}")

    return test_results


# ===========================================================================
# Multiclass (GHS 3 / 5 classes) training pipeline
# ===========================================================================

def train_one_epoch_multiclass(
    model,
    loader,
    optimizer,
    criterions,
    loss_weighting,
    device,
    cfg: Config,
    epoch_idx: int,
):
    """One training pass for multiclass tasks."""
    model.train()
    train_loss_sum = 0.0
    batches = 0
    train_task_losses = [0.0] * cfg.num_tasks
    train_logits_all = [[] for _ in range(cfg.num_tasks)]
    train_labels_all = [[] for _ in range(cfg.num_tasks)]
    running_gate_weights = [None] * cfg.num_tasks

    for batch_data in loader:
        graphs = batch_data[0].to(device)
        input_ids = batch_data[1].to(device)
        fps = batch_data[2].to(device)
        labels = batch_data[3].to(device)

        modality_mask = [0, 0, 0]
        if cfg.use_modality_dropout and epoch_idx >= cfg.modality_dropout_start_epoch:
            rand_val = random.random()
            if rand_val < cfg.graph_drop_rate:
                modality_mask = [1, 0, 0]
            elif rand_val < (cfg.graph_drop_rate + cfg.smiles_drop_rate):
                modality_mask = [0, 1, 0]
            elif rand_val < (cfg.graph_drop_rate + cfg.smiles_drop_rate + cfg.fp_drop_rate):
                modality_mask = [0, 0, 1]

        optimizer.zero_grad()
        outputs, _ = model(data=graphs, fps=fps, smiles_seq=input_ids, modality_mask=modality_mask)

        loss_list_tensor = []
        for i, (out_tuple, crit) in enumerate(zip(outputs, criterions)):
            logits, gate_w_batch = out_tuple

            curr_gate_w = gate_w_batch
            if isinstance(curr_gate_w, torch.Tensor):
                curr_gate_w = curr_gate_w.detach().cpu().numpy()
            if curr_gate_w.ndim > 1:
                curr_gate_w = curr_gate_w.mean(axis=0)
            if running_gate_weights[i] is None:
                running_gate_weights[i] = curr_gate_w
            else:
                running_gate_weights[i] += curr_gate_w

            loss = crit(logits, labels[:, i])
            loss_list_tensor.append(loss)
            train_task_losses[i] += loss.item()

            with torch.no_grad():
                mask = labels[:, i] != -1
                if mask.sum() > 0:
                    train_logits_all[i].extend(logits[mask].cpu().numpy())
                    train_labels_all[i].extend(labels[mask, i].cpu().numpy())

        total_loss_batch = loss_weighting(loss_list_tensor)
        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        train_loss_sum += total_loss_batch.item()
        batches += 1

    avg_gate_weights = []
    if batches > 0:
        for w in running_gate_weights:
            avg_gate_weights.append(w / batches if w is not None else np.zeros(1))
    print_gate_analysis(cfg, avg_gate_weights)

    epoch_log = {"epoch": epoch_idx, "train_total_loss": train_loss_sum / max(1, batches)}
    train_metrics = {}
    for i, task_name in enumerate(cfg.task_names):
        avg_task_loss = train_task_losses[i] / max(1, batches)
        epoch_log[f"train_{task_name}_loss"] = avg_task_loss
        task_metrics = calculate_multiclass_metrics_dict(
            train_logits_all[i],
            train_labels_all[i],
            i,
            prefix="train",
            task_name=task_name,
            num_classes=cfg.num_classes,
        )
        epoch_log.update(task_metrics)
        train_metrics[f"train_{task_name}_loss"] = avg_task_loss
        train_metrics.update(task_metrics)
    return epoch_log, train_metrics


def evaluate_detailed_multiclass(
    model,
    loader,
    criterions,
    device,
    cfg: Config,
    loss_weighting=None,
    prefix: str = "val",
    collect_gates: bool = False,
    thresholds=None,
) -> dict:
    """Evaluate multiclass tasks on a DataLoader."""
    model.eval()
    total_loss = 0.0
    task_losses_sum = [0.0] * cfg.num_tasks
    all_logits = [[] for _ in range(cfg.num_tasks)]
    all_labels = [[] for _ in range(cfg.num_tasks)]
    running_gate_weights = [None] * cfg.num_tasks if collect_gates else None

    with torch.no_grad():
        for batch_data in loader:
            graphs = batch_data[0].to(device)
            input_ids = batch_data[1].to(device)
            fps = batch_data[2].to(device)
            labels = batch_data[3].to(device)

            outputs, _ = model(data=graphs, fps=fps, smiles_seq=input_ids, modality_mask=None)

            batch_loss_list = []
            task_iter = (
                enumerate(zip(outputs, criterions)) if criterions is not None else enumerate(outputs)
            )
            for item in task_iter:
                if criterions is not None:
                    i, (out_tuple, crit) = item
                else:
                    i, out_tuple = item
                    crit = None
                logits, gate_w_batch = out_tuple
                if crit is not None:
                    loss = crit(logits, labels[:, i])
                    batch_loss_list.append(loss)
                    task_losses_sum[i] += loss.item()

                mask = labels[:, i] != -1
                if mask.sum() > 0:
                    all_logits[i].extend(logits[mask].cpu().numpy())
                    all_labels[i].extend(labels[mask, i].cpu().numpy())

                if collect_gates:
                    curr_gate_w = gate_w_batch
                    if isinstance(curr_gate_w, torch.Tensor):
                        curr_gate_w = curr_gate_w.detach().cpu().numpy()
                    if curr_gate_w.ndim > 1:
                        curr_gate_w = curr_gate_w.mean(axis=0)
                    if running_gate_weights[i] is None:
                        running_gate_weights[i] = curr_gate_w
                    else:
                        running_gate_weights[i] += curr_gate_w

            if batch_loss_list and loss_weighting:
                total_loss += loss_weighting(batch_loss_list).item()
            elif batch_loss_list:
                total_loss += sum(l.item() for l in batch_loss_list)

    results = {f"{prefix}_loss": total_loss / max(1, len(loader))}
    avg_metrics = {k: [] for k in ["acc", "macro_f1", "weighted_f1", "kappa", "mcc", "auc"]}
    for i in range(cfg.num_tasks):
        task_name = cfg.task_names[i]
        results[f"{prefix}_{task_name}_loss"] = task_losses_sum[i] / max(1, len(loader))
        m = calculate_multiclass_metrics_dict(
            all_logits[i],
            all_labels[i],
            i,
            prefix,
            task_name=task_name,
            num_classes=cfg.num_classes,
            thresholds=thresholds[i] if thresholds is not None else None,
        )
        results.update(m)
        avg_metrics["acc"].append(m[f"{prefix}_{task_name}_acc"])
        avg_metrics["macro_f1"].append(m[f"{prefix}_{task_name}_macro_f1"])
        avg_metrics["weighted_f1"].append(m[f"{prefix}_{task_name}_weighted_f1"])
        avg_metrics["kappa"].append(m[f"{prefix}_{task_name}_kappa"])
        avg_metrics["mcc"].append(m[f"{prefix}_{task_name}_mcc"])
        if not np.isnan(m[f"{prefix}_{task_name}_auc_ovr_macro"]):
            avg_metrics["auc"].append(m[f"{prefix}_{task_name}_auc_ovr_macro"])

    for k, vals in avg_metrics.items():
        results[f"{prefix}_avg_{k}"] = float(np.mean(vals)) if vals else 0.0
    if collect_gates:
        results[f"{prefix}_gate_weights"] = [
            w / max(1, len(loader)) if w is not None else np.zeros(1)
            for w in running_gate_weights
        ]
    return results


def collect_predictions_multiclass(model, loader, device, cfg: Config):
    """Collect per-task (logits, labels) arrays over valid (non-missing) samples."""
    model.eval()
    all_logits = [[] for _ in range(cfg.num_tasks)]
    all_labels = [[] for _ in range(cfg.num_tasks)]
    with torch.no_grad():
        for batch_data in loader:
            graphs = batch_data[0].to(device)
            input_ids = batch_data[1].to(device)
            fps = batch_data[2].to(device)
            labels = batch_data[3].to(device)
            outputs, _ = model(data=graphs, fps=fps, smiles_seq=input_ids, modality_mask=None)
            for i in range(cfg.num_tasks):
                logits = outputs[i][0]
                mask = labels[:, i] != -1
                if mask.sum() > 0:
                    all_logits[i].extend(logits[mask].cpu().numpy())
                    all_labels[i].extend(labels[mask, i].cpu().numpy())
    return (
        [np.asarray(x) for x in all_logits],
        [np.asarray(x).astype(int) for x in all_labels],
    )


def calibrate_thresholds_multiclass(
    all_logits,
    all_labels,
    num_classes: int,
    metric: str = "macro_f1",
    passes: int = 3,
    grid_step: float = 0.05,
):
    """Per-class probability thresholds tuned on a validation set."""

    def _score(y_true, preds):
        if metric == "macro_f1":
            return f1_score(y_true, preds, average="macro", zero_division=0)
        return matthews_corrcoef(y_true, preds)

    thresholds, scores = [], []
    grid = np.arange(0.10, 1.0 + 1e-9, grid_step)
    for i in range(len(all_logits)):
        probs = softmax_probs(all_logits[i])
        y = all_labels[i]
        t = np.ones(num_classes)
        for _ in range(passes):
            for c in range(num_classes):
                best_t, best_s = t[c], -1.0
                for cand in grid:
                    tt = t.copy()
                    tt[c] = cand
                    preds = np.argmax(probs / (tt + 1e-8), axis=1)
                    s = _score(y, preds)
                    if s > best_s:
                        best_s, best_t = s, cand
                t[c] = best_t
        preds = np.argmax(probs / (t + 1e-8), axis=1)
        scores.append(float(_score(y, preds)))
        thresholds.append(t)
    return thresholds, scores


def load_multiclass_data(cfg: Config, need_val: bool = True, need_test: bool = True):
    """Load and process multiclass data and build DataLoaders."""
    pin_mem = cfg.device == "cuda"
    df_train = load_table(cfg.train_path)
    train_smiles, train_labels = process_multiclass_dataframe(df_train, cfg, "Train")

    tokenizer = SmilesTokenizer(max_len=cfg.smiles_max_len)
    tokenizer.build_vocab(train_smiles)
    _save_vocab(tokenizer, cfg)

    train_dataset = GraphSmilesDataset(train_smiles, train_labels, tokenizer, cfg, augment=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    val_loader = None
    if need_val:
        df_val = load_table(cfg.val_path)
        val_smiles, val_labels = process_multiclass_dataframe(df_val, cfg, "Val")
        val_dataset = GraphSmilesDataset(val_smiles, val_labels, tokenizer, cfg, augment=False)
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
        )

    test_loader = None
    if need_test:
        df_test = load_table(cfg.test_path)
        test_smiles, test_labels = process_multiclass_dataframe(df_test, cfg, "Test")
        test_dataset = GraphSmilesDataset(test_smiles, test_labels, tokenizer, cfg, augment=False)
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_mem,
        )

    return {
        "train_labels": train_labels,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "tokenizer": tokenizer,
    }


def run_training_multiclass(
    cfg: Config,
    class_weighting: str = "inverse",
    loss_type: str = "ce",
):
    """Train a multiclass fold model and evaluate on the external test set."""
    ignore_warnings()
    silence_rdkit_logs()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    print(f"=== Training {cfg.tag} (multiclass, {cfg.num_classes} classes) | fold {cfg.fold} ===")
    print(
        f"Modalities: Graph={cfg.use_graph}, SMILES={cfg.use_smiles}, FP={cfg.use_fp} | "
        f"loss={loss_type} | class-weighting={class_weighting}"
    )

    data = load_multiclass_data(cfg, need_val=True, need_test=True)
    train_loader, val_loader, test_loader = (
        data["train_loader"],
        data["val_loader"],
        data["test_loader"],
    )
    tokenizer = data["tokenizer"]

    class_weights = calculate_class_weights(data["train_labels"], cfg.num_classes, mode=class_weighting)
    model = build_model(cfg, tokenizer).to(device)
    loss_weighting = UncertaintyWeighting(cfg.num_tasks).to(device)
    optimizer = make_optimizer(cfg, model, loss_weighting)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    criterions = []
    for w in class_weights:
        w_dev = w.to(device) if w is not None else None
        if loss_type == "cost":
            crit = MaskedOrdinalCostLoss(num_classes=cfg.num_classes, class_weights=w_dev).to(device)
        elif loss_type == "ce_smooth":
            crit = MaskedCrossEntropyLoss(class_weights=w_dev, label_smoothing=0.1).to(device)
        else:
            crit = MaskedCrossEntropyLoss(class_weights=w_dev).to(device)
        criterions.append(crit)

    early_stopping = EarlyStopping(patience=cfg.patience, path=str(cfg.model_save_path), mode="max")
    history_log = []

    print(f"\nStart Training for {cfg.epochs} epochs (monitor: val MCC)...")
    for epoch in range(1, cfg.epochs + 1):
        epoch_log, train_metrics = train_one_epoch_multiclass(
            model, train_loader, optimizer, criterions, loss_weighting, device, cfg, epoch
        )
        val_results = evaluate_detailed_multiclass(
            model,
            val_loader,
            criterions,
            device,
            cfg,
            loss_weighting=loss_weighting,
            prefix="val",
        )
        avg_train_loss = epoch_log["train_total_loss"]

        print(
            f"\nEpoch {epoch:02d}/{cfg.epochs} | Loss: Tr {avg_train_loss:.4f} "
            f"Val {val_results['val_loss']:.4f} | Val MCC {val_results['val_avg_mcc']:.4f}"
        )
        print("-" * 115)
        print(
            f"{'Task':<8} | {'Set':<5} | {'Acc':<7} | {'MacroF1':<8} | {'WF1':<7} | "
            f"{'Kappa':<7} | {'MCC':<7} | {'AUC-OVR':<8}"
        )
        print("-" * 115)
        for task in cfg.task_names:
            t_vals = [
                train_metrics.get(f"train_{task}_{k}", 0)
                for k in ["acc", "macro_f1", "weighted_f1", "kappa", "mcc", "auc_ovr_macro"]
            ]
            v_vals = [
                val_results.get(f"val_{task}_{k}", 0)
                for k in ["acc", "macro_f1", "weighted_f1", "kappa", "mcc", "auc_ovr_macro"]
            ]
            print(f"{task:<8} | Train | " + "  ".join(f"{v:.4f}" for v in t_vals))
            print(f"{'':<8} | Val   | " + "  ".join(f"{v:.4f}" for v in v_vals))
            print("-" * 115)

        history_log.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_results["val_loss"],
            **train_metrics,
            **val_results,
        })
        try:
            cfg.log_save_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history_log).to_excel(cfg.log_save_path, index=False)
        except PermissionError:
            pass

        scheduler.step()
        early_stopping(val_results["val_avg_mcc"], model)
        if early_stopping.early_stop:
            print("Early stopping triggered. Halting training.")
            break

    print("\n" + "=" * 115)
    print("Training Completed. Loading Best Model for Test Set Evaluation...")
    try:
        model.load_state_dict(torch.load(cfg.model_save_path, map_location=device))
    except Exception as e:
        print(f"Failed to load best model: {e}")
        return None

    metric_keys = ["acc", "macro_f1", "weighted_f1", "kappa", "mcc", "auc_ovr_macro"]

    print("\nCalibrating per-class thresholds on the validation set...")
    val_logits, val_labs = collect_predictions_multiclass(model, val_loader, device, cfg)
    thresholds, cal_scores = calibrate_thresholds_multiclass(
        val_logits, val_labs, cfg.num_classes, metric="macro_f1"
    )
    for i, task in enumerate(cfg.task_names):
        print(
            f"  {task}: thresholds = {np.round(thresholds[i], 3).tolist()} "
            f"| val macro-F1 = {cal_scores[i]:.4f}"
        )

    test_results = evaluate_detailed_multiclass(
        model, test_loader, criterions, device, cfg, loss_weighting=None, prefix="test"
    )
    test_results_cal = evaluate_detailed_multiclass(
        model,
        test_loader,
        criterions,
        device,
        cfg,
        loss_weighting=None,
        prefix="test",
        thresholds=thresholds,
    )

    final_test_log = []
    for idx, task in enumerate(cfg.task_names):
        row = {"Task": task}
        row.update({k: test_results_cal.get(f"test_{task}_{k}", 0) for k in metric_keys})
        row["n_valid"] = int(test_results_cal.get(f"test_{task}_n_valid", 0))
        row["thresholds"] = ",".join(f"{x:.3f}" for x in np.round(thresholds[idx], 3))
        final_test_log.append(row)
    avg_row = {"Task": "AVG"}
    avg_row.update({
        k: float(np.mean([test_results_cal.get(f"test_{t}_{k}", 0) for t in cfg.task_names]))
        for k in metric_keys
    })
    avg_row["thresholds"] = ""
    final_test_log.append(avg_row)

    try:
        cfg.test_result_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(final_test_log).to_excel(cfg.test_result_path, index=False)
        print(f"Calibrated test results saved to: {cfg.test_result_path}")
    except Exception as e:
        print(f"Failed to save test results: {e}")

    try:
        thr_path = os.path.join(
            cfg.output_dir, "log", f"{cfg.fold}_fold_best_thresholds{cfg.class_suffix}.json"
        )
        os.makedirs(os.path.dirname(thr_path), exist_ok=True)
        with open(thr_path, "w", encoding="utf-8") as f:
            json.dump(
                {task: [round(float(x), 3) for x in thresholds[i]] for i, task in enumerate(cfg.task_names)},
                f,
                indent=2,
            )
        print(f"Thresholds saved to: {thr_path}")
    except Exception as e:
        print(f"Failed to save thresholds: {e}")

    return test_results_cal
