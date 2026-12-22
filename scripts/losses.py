"""Loss functions used by the Tri-CGC pipeline."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEWithLogitsLoss(nn.Module):
    """BCE-with-logits that ignores missing labels (coded as -1)."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

    def forward(self, logits, targets):
        valid_mask = (targets != -1).float().unsqueeze(1)
        safe_targets = targets.clone()
        safe_targets[safe_targets == -1] = 0
        target_float = safe_targets.float().unsqueeze(1)

        loss = self.bce(logits, target_float)
        loss = loss * valid_mask
        return loss.sum() / (valid_mask.sum() + 1e-8)


class MaskedCrossEntropyLoss(nn.Module):
    """Cross-entropy for multiclass tasks that ignores missing labels (-1)."""

    def __init__(self, class_weights=None, label_smoothing: float = 0.0):
        super().__init__()
        if class_weights is not None and not isinstance(class_weights, torch.Tensor):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits, targets):
        valid = targets != -1
        if not valid.any():
            return logits.sum() * 0.0

        log_probs = F.log_softmax(logits, dim=1)
        t = targets.clamp(min=0)

        if self.label_smoothing > 0.0:
            n = log_probs.size(1)
            eps = self.label_smoothing
            dist = torch.full_like(log_probs, eps / n)
            dist.scatter_(1, t.unsqueeze(1), 1.0 - eps + eps / n)
            per_sample = -(dist * log_probs).sum(dim=1)
        else:
            per_sample = -log_probs.gather(1, t.unsqueeze(1)).squeeze(1)

        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)[t]
            per_sample = per_sample * w

        return (per_sample * valid.float()).sum() / valid.float().sum()


class MaskedOrdinalCostLoss(nn.Module):
    """Cost-sensitive loss exploiting the ordinal severity order of GHS classes."""

    def __init__(self, num_classes: int = 3, cost_matrix=None, class_weights=None):
        super().__init__()
        if cost_matrix is None:
            idx = torch.arange(num_classes, dtype=torch.float32)
            cost_matrix = torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0))
        else:
            cost_matrix = torch.tensor(cost_matrix, dtype=torch.float32)
        self.register_buffer("cost_matrix", cost_matrix)
        if class_weights is not None and not isinstance(class_weights, torch.Tensor):
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        valid = targets != -1
        if not valid.any():
            return logits.sum() * 0.0

        probs = F.softmax(logits, dim=1)
        t = targets.clamp(min=0)
        cost_row = self.cost_matrix.to(logits.device)[t]
        per_sample = (probs * cost_row).sum(dim=1)

        if self.class_weights is not None:
            w = self.class_weights.to(logits.device)[t]
            per_sample = per_sample * w

        return (per_sample * valid.float()).sum() / valid.float().sum()
