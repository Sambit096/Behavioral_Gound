# BehaviorGround — Pipeline Architecture

## Overview

The pipeline has 5 layers. Data flows top to bottom:

```
Raw CSV Files
     |
     v
┌─────────────────────────────────────────────────┐
│  DATA LAYER                                     │
│  - Load accelerometer, EMA, and baseline survey │
│  - Build SCD labels from survey scores          │
│  - Split features into objective vs subjective  │
│  - Generate LOSO train/test folds               │
└────────────────────┬────────────────────────────┘
                     |
          ┌──────────┴──────────┐
          v                     v
┌──────────────────┐  ┌──────────────────┐
│  ACC ENCODER     │  │  EMA ENCODER     │
│  1D-CNN +        │  │  MLP on daily    │
│  Transformer on  │  │  objective task  │
│  raw accel data  │  │  scores only     │
└────────┬─────────┘  └────────┬─────────┘
         │                     │
         └──────────┬──────────┘
                    v
┌─────────────────────────────────────────────────┐
│  CONCEPT BOTTLENECK                             │
│  - Objective head: gait, sleep, cognitive slope │
│  - Adversarial head (GRL): blocks subjective   │
│    complaint signal from leaking through        │
└────────────────────┬────────────────────────────┘
                     |
                     v
┌─────────────────────────────────────────────────┐
│  CLASSIFIER                                     │
│  - Takes objective concept vector               │
│  - Outputs SCD prediction (binary)              │
└────────────────────┬────────────────────────────┘
                     |
                     v
┌─────────────────────────────────────────────────┐
│  EVALUATION                                     │
│  - LOSO cross-validation loop                   │
│  - AUC, accuracy, precision, recall per fold    │
│  - Aggregated metrics + confidence intervals    │
└─────────────────────────────────────────────────┘
```

---

## Module Breakdown

### 1. Data Layer (`behaviorground/data/`)

#### `datasets.py` — PyTorch Dataset classes

**AccelerometerDataset**
- Input: `acc_data.csv` (columns: id, timestamp, dchan1, dchan2, dchan3, stepcount, sleep, etc.)
- Groups by participant ID
- Creates sliding windows (default 120 minutes)
- Pads short sequences with zeros + generates a padding mask
- Output per sample: `(window_tensor [seq_len, 3], pad_mask [seq_len], subject_id, label)`

**EMADataset**
- Input: `healthy aging EMA study dataset.csv`
- Splits into objective features only:
  - `go_nogo.dprime`, `go_nogo.median.rt.hit_trials`
  - `symbol_search.median.rt.accurate_trials`, `symbol_search.n.accurate.trials`
  - `dot_memory.median.error.distance.overall`, `dot_memory.count.perfect.trials`
- Groups by participant, creates a daily sequence per person
- Output per sample: `(daily_features [num_days, num_features], subject_id, label)`

#### `labels.py` — Label construction

- Reads baseline survey CSV
- Sums CERAD items (CERAD_B01 through CERAD_B17) + HSA items (HSA_B01–HSA_B04) + GDS_B01
- Threshold: sum > 6 = SCD-positive (1), else normal (0)
- Returns dict: `{participant_id: label}`

#### `splits.py` — LOSO cross-validation

- Takes list of unique participant IDs
- Yields (train_ids, test_id) for each fold
- Each fold: one person held out, all others used for training
- Never mixes the same person's data across train/test

---

### 2. Encoder Layer (`behaviorground/models/`)

#### `acc_encoder.py` — Accelerometer Encoder

```
Input: (batch, seq_len, 3)       ← tri-axial accelerometer window
  │
  ├─ Conv1D(3 → d_model, kernel=5, padding=2)
  ├─ ReLU + BatchNorm
  ├─ Conv1D(d_model → d_model, kernel=3, padding=1)
  ├─ ReLU + BatchNorm
  │
  ├─ TransformerEncoder(d_model, nhead=4, layers=4)
  │     with padding mask support
  │
  ├─ Global Average Pooling (over time)
  │
Output: (batch, d_model)          ← one vector per window
```

Config defaults: d_model=64, nhead=4, num_layers=4
Later: SSL pretraining via masked-window reconstruction

#### `ema_encoder.py` — Objective EMA Encoder

```
Input: (batch, num_days, num_obj_features)    ← daily objective scores
  │
  ├─ Linear(num_obj_features → d_ema)
  ├─ ReLU
  ├─ Linear(d_ema → d_ema)
  ├─ ReLU
  │
  ├─ Mean pooling over days
  │
Output: (batch, d_ema)            ← one vector per participant
```

Config defaults: d_ema=32
Designed as MLP first; can upgrade to Transformer later if needed.

#### `fusion.py` — Two-Tower Fusion

```
ACC vector (batch, d_model)  +  EMA vector (batch, d_ema)
          │                              │
          └──────── concatenate ─────────┘
                         │
                   (batch, d_model + d_ema)
```

Simple concatenation for now. Cross-attention fusion is a later ablation.

---

### 3. Concept Bottleneck (`behaviorground/models/concept_bottleneck.py`)

```
Fused vector: (batch, d_model + d_ema)
  │
  ├─ Objective Concept Head
  │     Linear → (batch, num_obj_concepts)
  │     Supervised targets: gait_variability, sleep_fragmentation, dprime_slope
  │
  ├─ Adversarial Subjective Head (with Gradient Reversal Layer)
  │     GRL → Linear → (batch, num_subj_concepts)
  │     Tries to predict: mindsharp, anxious, tired, etc.
  │     Gradient reversal forces encoder to REMOVE this signal
  │
Output: objective_concepts (batch, num_obj_concepts)  ← fed to classifier
        subj_predictions  (batch, num_subj_concepts)  ← used only for adversarial loss
```

The Gradient Reversal Layer (GRL) flips the sign of gradients during backprop. The encoder learns to make subjective features unpredictable from its output.

---

### 4. Classifier (`behaviorground/models/classifier.py`)

```
Objective concepts: (batch, num_obj_concepts)
  │
  ├─ Linear(num_obj_concepts → 16)
  ├─ ReLU + Dropout(0.3)
  ├─ Linear(16 → 2)
  │
Output: (batch, 2)   ← logits for [Normal, SCD]
```

Later: add IRM (Invariant Risk Minimization) across age/education strata.

---

### 5. Training & Evaluation (`behaviorground/training/`, `behaviorground/evaluation/`)

#### `trainer.py` — Training loop

Combined loss function:
```
total_loss = classification_loss
           + alpha * objective_concept_loss
           + beta * adversarial_subjective_loss (gradient-reversed)
```

- `classification_loss`: CrossEntropy on SCD prediction
- `objective_concept_loss`: MSE between predicted and computed objective concepts
- `adversarial_subjective_loss`: MSE on subjective predictions (gradient reversed into encoder)
- Default weights: alpha=0.5, beta=0.3

#### `evaluator.py` — LOSO evaluation

- Loops over each participant as the held-out test subject
- Trains fresh model each fold (or fine-tunes from pretrained checkpoint)
- Collects per-fold: AUC, accuracy, precision, recall, F1
- Reports: mean, std, 95% confidence interval across folds

---

## File Structure

```
code/
├── ARCHITECTURE.md              ← this file
├── configs/
│   └── default.yaml             ← hyperparameters and data paths
├── scripts/
│   ├── train.py                 ← main training entry point
│   └── evaluate.py              ← run evaluation on saved model
└── behaviorground/
    ├── __init__.py
    ├── data/
    │   ├── __init__.py
    │   ├── datasets.py          ← AccelerometerDataset, EMADataset
    │   ├── labels.py            ← SCD label builder from baseline survey
    │   └── splits.py            ← LOSO cross-validation splitter
    ├── models/
    │   ├── __init__.py
    │   ├── acc_encoder.py       ← 1D-CNN + Transformer
    │   ├── ema_encoder.py       ← MLP on objective EMA features
    │   ├── fusion.py            ← two-tower concatenation
    │   ├── concept_bottleneck.py ← objective + adversarial heads
    │   ├── grl.py               ← Gradient Reversal Layer
    │   └── classifier.py        ← final SCD classifier
    ├── training/
    │   ├── __init__.py
    │   ├── trainer.py           ← training loop with combined loss
    │   └── losses.py            ← loss function definitions
    └── evaluation/
        ├── __init__.py
        └── evaluator.py         ← LOSO evaluation loop + metrics
```

---

## Data Paths (relative to EvoSci_Project root)

| File | Path |
|------|------|
| Accelerometer | `Project4_Deep_ACC_Learning/data/acc_data.csv` |
| EMA | `Project4_Deep_ACC_Learning/data/healthy aging EMA study dataset.csv` |
| Baseline survey | `Project4_Deep_ACC_Learning/data/Healthy+Aging+Study_+Baseline+Survey_March+12,+2026_16.30.csv` |

---

## What Can Be Built Now (without TalkBank data)

Everything above. The full pipeline runs on the existing accelerometer + EMA + baseline survey data. When TalkBank data arrives, we add a third encoder tower (speech/language) and connect it to the fusion layer — the rest of the pipeline stays the same.
