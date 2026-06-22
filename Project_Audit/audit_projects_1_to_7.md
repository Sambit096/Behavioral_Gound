# Audit of EvoSci Projects 1--7 — Findings That Motivate the NeurIPS 2026 Submission

This audit reads each project's code, written paper, and reported numbers,
and flags methodological problems that the new submission must fix. It is
the empirical evidence that justifies the framing in `Overleaf/main.tex`.

## Project 1 — Multimodal Ablation (Random Forest / GBM / LR)
- Reported: Combined RF F1 = 0.793, EMA-only RF F1 = 0.781, ACC-only GBM F1 = 0.711.
- **Mismatch**: `research_goal.md` specifies Leave-One-Subject-Out CV, but
  `03_modeling.py` and the paper actually use GroupKFold by Participant ID.
  Acceptable, but the paper text should not call it LOSO.
- **Granularity loss**: minute-level accelerometer is collapsed to daily
  statistical moments before modeling. All temporal structure (circadian,
  fragmentation, micro-movement) is discarded.
- **Marginal multimodal gain**: Combined RF (0.793) only beats EMA-only RF
  (0.781) by 1.2 F1 points. The "multimodal" story is weaker than claimed.

## Project 2 — Within-Person Variability Features (N=64)
- Reported: RF AUC = 0.638, F1 = 0.631.
- **Sample size**: N = 64 is too small for a 5-fold CV with 68 features.
- **Imputation**: median imputation only — weaker than Project 1's MICE.
- **Top features are subjective**: `anxious_mean`, `lonely_mean`, `pain_std`
  rank in the top 10. These overlap with the GDS items used to construct
  the SCD label → label leakage risk.

## Project 3 — Auto-Researched Ablation with Proxy Labels (N=110)
- Reported: Combined GBM AUC = 0.824, EMA-only GBM AUC = 0.818,
  Sensor-only RF AUC = 0.541.
- **Critical: Proxy-label circularity**. A Random Forest is trained on EMA
  features to predict baseline SCD on the 60 labeled subjects, then those
  predictions are used as labels for the remaining 50. The downstream
  classifier is then trained on EMA features to predict the same expanded
  label set. The classifier and the label generator share the feature
  space, so a non-trivial fraction of "AUC = 0.82" is the model recovering
  its own proxy.
- **Critical: 5-fold StratifiedKFold, not grouped**. The same participant's
  daily records appear in both train and test folds → record-level leakage.
- **Internal inconsistency**: The sensor-only AUC ($\approx 0.54$) is barely
  above chance, while the EMA-only AUC ($\approx 0.82$) is sky-high. With
  a real signal you would expect both to move together. The gap is most
  parsimoniously explained by self-report-to-self-report regression.

## Project 4 — 1D-CNN + Transformer on Raw Accelerometry
- Reported: AUC = 0.72, accuracy = 0.75 under LOSO.
- Generally the most defensible result in the suite.
- **Padding bias**: short sequences are zero-padded to the window size;
  zero-padding is also a valid signal in actigraphy ("no movement"), so
  padded windows can spuriously look like sedentary periods. A pad mask
  in the attention layers is needed.

## Project 5 — DTW + Latent Growth Curves on EMA Trajectories
- Reported: AUC = 0.745 with LOOCV on N = 28.
- **Inconsistent label**: SCD is defined here from a single GDS item
  (`GDS_B01`), unlike all other projects (sum of CERAD/HSA/GDS items > 6).
  Cross-project comparisons are therefore invalid.
- **N = 28 with LOOCV** produces unstable AUC; CIs are wide.
- **Ffill/bfill imputation** smooths over exactly the day-to-day variability
  the paper claims to study.

## Project 6 — Cross-Attention Multimodal Fusion (CNN-Transformer + LSTM)
- Reported: AUC = 0.854, accuracy = 0.81.
- **No validation protocol stated**. The paper says "trained and evaluated
  using independent multimodal datasets previously analyzed in isolated
  modules", which is not a CV scheme. Without LOSO or grouped folds, the
  AUC almost certainly reflects record-level leakage.
- The architecture is sound; the *evaluation* is not.

## Project 7 — Multi-Agent Two-Tower with PU Learning, SHAP, Captum
- Reported in `main.tex`: Optuna trial val_loss = 0.0068 with LR = 1e-4,
  hidden_dim = 32; final retraining val_loss = 14.87.
- **Critical: training–evaluation pipeline is broken**. A 2,200x divergence
  between the search val_loss and the retraining val_loss means the trial
  evaluation and the final evaluation are not measuring the same thing.
  The ML Agent should have flagged this, but the Critic Agent passed it.
- **Critical: contamination passed off as a feature**. SHAP attributes
  importance 0.65 to `mindsharp` (self-rated mental sharpness), 0.25 to
  ACC variance, 0.05 to age, 0.02 to race. The paper concludes this is
  evidence the model is not biased. But `mindsharp` is itself a near-
  paraphrase of the items used to *define* the SCD label. The Critic
  Agent's adversarial bias check measured demographic bias, not target
  leakage. The model has learned: "if the patient self-reports low
  sharpness, predict that the patient self-reports cognitive decline."
- **PU-Learning is a good idea**, but it is applied to the labels, not
  the features, so it does not address the core contamination problem.

## Convergent Conclusion
Across Projects 2, 3, 6, and 7, the multimodal gains over Project 4's raw
accelerometry are largely attributable to:
1. **Subjective-complaint contamination** — EMA self-report features
   predict self-report-derived labels.
2. **Record-level CV leakage** — same participant in train and test.
3. **Proxy-label circularity** (Project 3 only).

Project 4's deep accelerometry result (AUC = 0.72, LOSO) is the only
finding that survives a strict audit. The NeurIPS 2026 submission must
build on Project 4's evaluation rigor, formalize the contamination
problem, and propose a method that demonstrably extracts behavioral
signal rather than complaint-to-complaint regression.
