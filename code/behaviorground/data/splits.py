import numpy as np


def loso_splits(participant_ids):
    """Leave-One-Subject-Out cross-validation.

    Yields (train_ids, test_id) for each fold. Each fold holds out
    exactly one participant for testing.
    """
    unique_ids = sorted(set(participant_ids))
    for test_id in unique_ids:
        train_ids = [pid for pid in unique_ids if pid != test_id]
        yield train_ids, test_id


def grouped_kfold_splits(participant_ids, n_folds=5, seed=42):
    """Grouped K-Fold as a comparison baseline.

    Each fold holds out a group of participants (not individual records).
    """
    unique_ids = sorted(set(participant_ids))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_ids)

    folds = [[] for _ in range(n_folds)]
    for i, pid in enumerate(unique_ids):
        folds[i % n_folds].append(pid)

    for fold_idx in range(n_folds):
        test_ids = folds[fold_idx]
        train_ids = [pid for f_idx, fold in enumerate(folds)
                     if f_idx != fold_idx for pid in fold]
        yield train_ids, test_ids
