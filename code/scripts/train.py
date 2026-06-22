"""Main training script for BehaviorGround.

Usage:
    python scripts/train.py --config configs/default.yaml
"""
import sys
import os
import argparse

import yaml
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from behaviorground.data.labels import load_labels
from behaviorground.data.datasets import (
    AccelerometerDataset, EMADataset, get_subjective_features,
    OBJECTIVE_EMA_FEATURES,
)
from behaviorground.data.splits import loso_splits
from behaviorground.models.behaviorground import BehaviorGroundModel
from behaviorground.training.trainer import build_model, build_optimizer, train_one_epoch
from behaviorground.training.losses import BehaviorGroundLoss
from behaviorground.evaluation.evaluator import evaluate_model, compute_metrics


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_combined_dataset(acc_windows, acc_masks, acc_labels, acc_pids,
                           ema_features_by_pid, subj_features_by_pid,
                           num_obj_concepts, num_subj_concepts):
    """Align ACC windows with per-participant EMA and subjective features."""
    all_acc = []
    all_masks = []
    all_ema = []
    all_labels = []
    all_obj_targets = []
    all_subj_targets = []

    for i in range(len(acc_windows)):
        pid = acc_pids[i]
        if pid not in ema_features_by_pid:
            continue
        if pid not in subj_features_by_pid:
            continue

        all_acc.append(acc_windows[i])
        all_masks.append(acc_masks[i])
        all_ema.append(ema_features_by_pid[pid])
        all_labels.append(acc_labels[i])
        all_obj_targets.append(np.zeros(num_obj_concepts, dtype=np.float32))
        all_subj_targets.append(subj_features_by_pid[pid])

    if not all_acc:
        return None

    return TensorDataset(
        torch.from_numpy(np.stack(all_acc)),
        torch.from_numpy(np.stack(all_masks)),
        torch.from_numpy(np.stack(all_ema)),
        torch.tensor(all_labels, dtype=torch.long),
        torch.from_numpy(np.stack(all_obj_targets)),
        torch.from_numpy(np.stack(all_subj_targets)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None,
                        help="Root directory containing the data CSVs")
    args = parser.parse_args()

    config = load_config(args.config)
    data_root = args.data_root or os.path.join(os.path.dirname(__file__), "..", "..", "..")
    device = config.get("device", "cpu")

    print("Loading data...")
    acc_path = os.path.join(data_root, config["data"]["acc_csv"])
    ema_path = os.path.join(data_root, config["data"]["ema_csv"])
    baseline_path = os.path.join(data_root, config["data"]["baseline_csv"])

    labels = load_labels(baseline_path)
    print(f"  Labels loaded: {len(labels)} participants "
          f"({sum(labels.values())} SCD, {len(labels) - sum(labels.values())} normal)")

    acc_df = pd.read_csv(acc_path)
    ema_df = pd.read_csv(ema_path)
    print(f"  ACC data: {len(acc_df)} rows, {acc_df['id'].nunique()} participants")
    print(f"  EMA data: {len(ema_df)} rows, {ema_df['id'].nunique()} participants")

    participant_ids = sorted(set(labels.keys()) & set(acc_df["id"].unique()) & set(ema_df["id"].unique()))
    print(f"  Participants with all data: {len(participant_ids)}")

    print("\nPreprocessing datasets...")
    acc_dataset = AccelerometerDataset(acc_df, labels, participant_ids, config.get("window_size", 120))
    subj_by_pid = get_subjective_features(ema_df, participant_ids)

    ema_ds = EMADataset(ema_df, labels, participant_ids, config.get("max_days", 14))
    ema_by_pid = {}
    for i in range(len(ema_ds)):
        pid = ema_ds.ema_pids[i]
        ema_by_pid[pid] = ema_ds.features[i]

    print(f"  ACC windows: {len(acc_dataset)}")
    print(f"  EMA participants: {len(ema_by_pid)}")

    print("\nRunning LOSO evaluation...")
    per_fold_metrics = []

    for fold_idx, (train_ids, test_id) in enumerate(loso_splits(participant_ids)):
        train_acc = AccelerometerDataset(acc_df, labels, train_ids, config.get("window_size", 120))
        test_acc = AccelerometerDataset(acc_df, labels, [test_id], config.get("window_size", 120))

        train_ds = build_combined_dataset(
            train_acc.windows, train_acc.masks, train_acc.window_labels, train_acc.window_pids,
            ema_by_pid, subj_by_pid,
            config.get("num_obj_concepts", 3), config.get("num_subj_concepts", 8),
        )
        test_ds = build_combined_dataset(
            test_acc.windows, test_acc.masks, test_acc.window_labels, test_acc.window_pids,
            ema_by_pid, subj_by_pid,
            config.get("num_obj_concepts", 3), config.get("num_subj_concepts", 8),
        )

        if train_ds is None or test_ds is None or len(test_ds) == 0:
            continue

        train_loader = DataLoader(train_ds, batch_size=config.get("batch_size", 8), shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=config.get("batch_size", 8))

        model = build_model(config).to(device)
        optimizer = build_optimizer(model, config)
        loss_fn = BehaviorGroundLoss(alpha=config.get("alpha", 0.5), beta=config.get("beta", 0.3))

        for epoch in range(config.get("num_epochs", 30)):
            train_one_epoch(model, train_loader, optimizer, loss_fn, device)

        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in test_loader:
                acc_w, mask, ema, lbl, _, _ = batch
                logits, _, _ = model(acc_w.to(device), mask.to(device), ema.to(device))
                probs = torch.softmax(logits, dim=-1)[:, 1]
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(lbl.numpy())

        fold_metrics = compute_metrics(np.array(all_probs), np.array(all_labels))
        fold_metrics["test_subject"] = test_id
        per_fold_metrics.append(fold_metrics)
        print(f"  Fold {fold_idx + 1}/{len(participant_ids)}: "
              f"subject {test_id} — AUC={fold_metrics['auc']:.3f}, Acc={fold_metrics['accuracy']:.3f}")

    print("\n=== LOSO Results ===")
    for key in ["auc", "accuracy", "precision", "recall", "f1"]:
        values = [m[key] for m in per_fold_metrics if not np.isnan(m.get(key, float("nan")))]
        if values:
            print(f"  {key}: {np.mean(values):.3f} +/- {np.std(values):.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
