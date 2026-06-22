import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset


ACC_CHANNELS = ["dchan1", "dchan2", "dchan3"]

OBJECTIVE_EMA_FEATURES = [
    "go_nogo.dprime",
    "go_nogo.median.rt.hit_trials",
    "symbol_search.median.rt.accurate_trials",
    "symbol_search.n.accurate.trials",
    "dot_memory.median.error.distance.overall",
    "dot_memory.count.perfect.trials",
]

SUBJECTIVE_EMA_FEATURES = [
    "mindsharp", "anxious", "energetic", "stressed",
    "tired", "depressed", "lonely", "pain",
]


class AccelerometerDataset(Dataset):
    """Sliding-window dataset over raw tri-axial accelerometer data."""

    def __init__(self, acc_df, labels, participant_ids=None, window_size=120):
        self.windows = []
        self.masks = []
        self.window_labels = []
        self.window_pids = []

        if participant_ids is not None:
            acc_df = acc_df[acc_df["id"].isin(participant_ids)]

        grouped = acc_df.groupby("id")
        for pid, group in grouped:
            pid = int(pid)
            if pid not in labels:
                continue

            channels = group[ACC_CHANNELS].values.astype(np.float32)

            for start in range(0, len(channels), window_size):
                window = channels[start : start + window_size]
                real_len = len(window)

                if real_len < window_size:
                    pad_len = window_size - real_len
                    window = np.pad(window, ((0, pad_len), (0, 0)), mode="constant")

                mask = np.ones(window_size, dtype=np.float32)
                mask[real_len:] = 0.0

                self.windows.append(window)
                self.masks.append(mask)
                self.window_labels.append(labels[pid])
                self.window_pids.append(pid)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = torch.from_numpy(self.windows[idx])
        mask = torch.from_numpy(self.masks[idx])
        label = torch.tensor(self.window_labels[idx], dtype=torch.long)
        return window, mask, label


class EMADataset(Dataset):
    """Per-participant dataset of daily objective EMA features."""

    def __init__(self, ema_df, labels, participant_ids=None, max_days=14):
        self.features = []
        self.ema_labels = []
        self.ema_pids = []

        if participant_ids is not None:
            ema_df = ema_df[ema_df["id"].isin(participant_ids)]

        obj_cols = [c for c in OBJECTIVE_EMA_FEATURES if c in ema_df.columns]

        grouped = ema_df.groupby("id")
        for pid, group in grouped:
            pid = int(pid)
            if pid not in labels:
                continue

            daily = group[obj_cols].values.astype(np.float32)

            daily = np.nan_to_num(daily, nan=0.0)

            if len(daily) > max_days:
                daily = daily[:max_days]
            elif len(daily) < max_days:
                pad_len = max_days - len(daily)
                daily = np.pad(daily, ((0, pad_len), (0, 0)), mode="constant")

            self.features.append(daily)
            self.ema_labels.append(labels[pid])
            self.ema_pids.append(pid)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        features = torch.from_numpy(self.features[idx])
        label = torch.tensor(self.ema_labels[idx], dtype=torch.long)
        return features, label


def get_subjective_features(ema_df, participant_ids=None):
    """Extract subjective EMA features per participant (for adversarial targets only)."""
    if participant_ids is not None:
        ema_df = ema_df[ema_df["id"].isin(participant_ids)]

    subj_cols = [c for c in SUBJECTIVE_EMA_FEATURES if c in ema_df.columns]
    grouped = ema_df.groupby("id")

    result = {}
    for pid, group in grouped:
        pid = int(pid)
        means = group[subj_cols].mean().values.astype(np.float32)
        means = np.nan_to_num(means, nan=0.0)
        result[pid] = means

    return result
