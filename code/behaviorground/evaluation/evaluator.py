import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

from ..data.splits import loso_splits
from ..training.trainer import build_model, build_optimizer, train_one_epoch
from ..training.losses import BehaviorGroundLoss


def evaluate_model(model, dataloader, device="cpu"):
    """Run model on a dataloader and return predictions + labels."""
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            acc_window, acc_mask, ema_daily, labels = batch[:4]
            acc_window = acc_window.to(device)
            acc_mask = acc_mask.to(device)
            ema_daily = ema_daily.to(device)

            logits, _, _ = model(acc_window, acc_mask, ema_daily)
            probs = torch.softmax(logits, dim=-1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_probs), np.array(all_labels)


def compute_metrics(probs, labels):
    """Compute standard binary classification metrics."""
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }
    if len(np.unique(labels)) > 1:
        metrics["auc"] = roc_auc_score(labels, probs)
    else:
        metrics["auc"] = float("nan")
    return metrics


def run_loso_evaluation(participant_ids, build_fold_dataloaders_fn, config, device="cpu"):
    """Full LOSO evaluation loop.

    Args:
        participant_ids: list of all participant IDs with valid labels
        build_fold_dataloaders_fn: callable(train_ids, test_id) -> (train_loader, test_loader)
        config: dict with model and training hyperparameters
        device: "cpu" or "cuda"

    Returns:
        per_fold_metrics: list of metric dicts, one per fold
        summary: dict with mean and std of each metric
    """
    per_fold_metrics = []

    for fold_idx, (train_ids, test_id) in enumerate(loso_splits(participant_ids)):
        train_loader, test_loader = build_fold_dataloaders_fn(train_ids, test_id)

        if len(test_loader.dataset) == 0:
            continue

        model = build_model(config).to(device)
        optimizer = build_optimizer(model, config)
        loss_fn = BehaviorGroundLoss(
            alpha=config.get("alpha", 0.5),
            beta=config.get("beta", 0.3),
        )

        num_epochs = config.get("num_epochs", 30)
        for epoch in range(num_epochs):
            train_one_epoch(model, train_loader, optimizer, loss_fn, device)

        probs, labels = evaluate_model(model, test_loader, device)
        fold_metrics = compute_metrics(probs, labels)
        fold_metrics["test_subject"] = test_id
        per_fold_metrics.append(fold_metrics)

        print(f"  Fold {fold_idx + 1}: subject {test_id} — AUC={fold_metrics['auc']:.3f}")

    metric_keys = ["auc", "accuracy", "precision", "recall", "f1"]
    summary = {}
    for key in metric_keys:
        values = [m[key] for m in per_fold_metrics if not np.isnan(m.get(key, float("nan")))]
        if values:
            summary[f"{key}_mean"] = np.mean(values)
            summary[f"{key}_std"] = np.std(values)
        else:
            summary[f"{key}_mean"] = float("nan")
            summary[f"{key}_std"] = float("nan")

    return per_fold_metrics, summary
