import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..models.behaviorground import BehaviorGroundModel
from .losses import BehaviorGroundLoss


def train_one_epoch(model, dataloader, optimizer, loss_fn, device="cpu"):
    """Train for one epoch. Returns average loss components."""
    model.train()
    total_components = {}
    num_batches = 0

    for batch in dataloader:
        acc_window, acc_mask, ema_daily, labels, obj_targets, subj_targets = batch

        acc_window = acc_window.to(device)
        acc_mask = acc_mask.to(device)
        ema_daily = ema_daily.to(device)
        labels = labels.to(device)
        obj_targets = obj_targets.to(device)
        subj_targets = subj_targets.to(device)

        optimizer.zero_grad()
        logits, obj_concepts, subj_preds = model(acc_window, acc_mask, ema_daily)
        loss, components = loss_fn(logits, labels, obj_concepts, obj_targets, subj_preds, subj_targets)
        loss.backward()
        optimizer.step()

        for k, v in components.items():
            total_components[k] = total_components.get(k, 0.0) + v
        num_batches += 1

    if num_batches == 0:
        return {}
    return {k: v / num_batches for k, v in total_components.items()}


def build_model(config):
    """Construct model from config dict."""
    return BehaviorGroundModel(
        acc_input_dim=config.get("acc_input_dim", 3),
        d_model=config.get("d_model", 64),
        acc_nhead=config.get("acc_nhead", 4),
        acc_num_layers=config.get("acc_num_layers", 4),
        ema_input_dim=config.get("ema_input_dim", 6),
        d_ema=config.get("d_ema", 32),
        num_obj_concepts=config.get("num_obj_concepts", 3),
        num_subj_concepts=config.get("num_subj_concepts", 8),
        grl_lambda=config.get("grl_lambda", 1.0),
        num_classes=config.get("num_classes", 2),
    )


def build_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config.get("lr", 1e-3))
