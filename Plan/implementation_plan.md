# NeurIPS 2026 Implementation Plan — `BehaviorGround`

This is the post-abstract roadmap. The abstract (in `Overleaf/main.tex`)
sets the contract; this document is what we execute to defend it.

## 0. Story (One Paragraph)
Digital-phenotyping pipelines for Subjective Cognitive Decline (SCD)
report ever-rising AUCs by fusing wearable accelerometry with EMA. Our
audit of seven internal pipelines and a survey of recent literature
shows that most of those gains are an artifact: SCD labels come from
self-report instruments, and the EMA features driving the predictions
(`mindsharp`, anxious mood, fatigue) are near-paraphrases of those same
self-report items. We formalize this as *subjective-complaint
contamination*, propose `BehaviorGround` to remove it, and release a
benchmark protocol where state-of-the-art numbers collapse and our
method retains a meaningful, behaviorally grounded signal.

## 1. Contributions (what reviewers will cite)
1. **Diagnosis.** Formal definition + empirical demonstration of
   subjective-complaint contamination on Healthy Aging EMA data.
2. **Protocol.** "Behavior-Grounded SCD" — a leakage-controlled
   leave-one-subject-out evaluation that excludes self-report features
   correlated with the label-defining items.
3. **Method.** `BehaviorGround`: SSL pretraining on raw ACC + a causal
   concept-bottleneck that adversarially separates objective behavior
   from subjective complaint.
4. **Negative result on the field.** Re-evaluation of Project 3 / 6 / 7
   architectures under the new protocol (AUC drops $0.82{-}0.85 \to 0.55{-}0.62$).
5. **Positive result.** `BehaviorGround` retains $\approx 0.77$ AUC on
   Behavior-Grounded SCD and produces interpretable behavioral
   biomarkers (nocturnal fragmentation, intra-day activity entropy,
   Go/No-Go $d'$ practice slope).

## 2. Data
- **Cohort.** Healthy Aging EMA Study (N = 110, used in Projects 1, 3,
  4, 6, 7). Same baseline survey, same 14-day EMA window, same
  minute-level tri-axial accelerometer.
- **Label.** SCD = (sum of CERAD + HSA + GDS subjective items > 6),
  using the strict upper-bound logic from Project 1 / 3, *no proxy
  labels*. Subjects with unresolvable label uncertainty are placed in a
  held-out unlabeled split usable only for SSL pretraining.
- **Feature partitioning** (this is the new bit):
  - **Objective behavior**: tri-axial ACC (X, Y, Z), step count, sleep
    duration, Go/No-Go $d'$, Symbol Search RT, Dot Memory accuracy.
  - **Subjective complaint**: `mindsharp`, anxious, lonely, tired, pain,
    energetic, depressed.
  - **Demographics (confounders)**: age, sex, education, race, BMI.
  Features in the *subjective complaint* set are excluded from training
  inputs and used only as held-out probes for the contamination audit.

## 3. Method — `BehaviorGround`

### 3.1 Self-supervised ACC encoder
- 1D-CNN (3 layers) + Transformer (4 heads, 4 layers).
- Pretraining task: masked-window reconstruction
  ([Yuan et al., 2024]) on 60-minute sliding windows.
- Pretrain on the full unlabeled cohort *before* any label is used.

### 3.2 Objective EMA encoder
- Small Transformer over the daily sequence of objective task metrics
  ($d'$, Symbol Search median RT, Dot Memory error). No subjective
  features enter this tower.

### 3.3 Causal concept bottleneck
- Concept layer with two heads: (a) objective-behavior concepts (gait
  variability, sleep fragmentation, $d'$ slope), (b) subjective-complaint
  concepts (predicted only as an *adversarial* head whose gradient is
  reversed into the encoder).
- Loss: classification CE + concept-supervision loss + GRL adversarial
  loss against subjective concepts. The encoder is therefore explicitly
  trained to retain objective concepts while *destroying* subjective-
  complaint information.

### 3.4 Confounder-robust head
- Final classifier uses the objective concept vector and applies
  Invariant Risk Minimization across age and education strata to
  prevent demographic shortcuts.

## 4. Experiments
1. **Audit experiment.** Re-run Project 3, 6, 7 under strict LOSO on the
   "Behavior-Grounded" feature set (subjective complaint excluded).
   Demonstrate the AUC collapse.
2. **Main result.** `BehaviorGround` vs. baselines (RF, XGB, Project 4
   CNN-Transformer, Project 6 cross-attention) under LOSO.
3. **Ablations.** No SSL pretraining; no concept bottleneck; no
   adversarial head; no IRM. Each component should be load-bearing.
4. **Interpretability.** Captum attribution on ACC windows, SHAP on
   objective concepts. Show that the model uses behavioral, not
   complaint, signal.
5. **External validity (stretch).** Replicate on a public ambulatory
   cohort (e.g., NHANES actigraphy or UK Biobank accelerometer subset)
   for the camera-ready.

## 5. Engineering Schedule
- **Week 1 (post-abstract).** Refactor data loaders so subjective vs.
  objective features are partitioned at source. Reproduce Project 4's
  AUC = 0.72 from scratch as a regression test.
- **Week 2.** Implement SSL pretraining of the ACC encoder. Match or
  exceed published self-supervised actigraphy baselines.
- **Week 3.** Implement the concept-bottleneck and GRL adversary.
  Verify that subjective-complaint probes drop to chance on the encoder
  output.
- **Week 4.** Run the audit experiment (re-evaluating Projects 3 / 6 / 7).
- **Week 5.** Run the main result + ablations under strict LOSO.
- **Week 6.** Interpretability figures, write methods + experiments
  sections, package code for release.
- **Final week before paper deadline.** Camera-ready polish, push
  external-validity replication if cohort access lands.

## 6. Risks and Mitigations
- *Risk*: encoder destroys too much information when forced to ignore
  subjective complaint. *Mitigation*: tune adversarial weight; report
  Pareto curve of subjective-probe AUC vs. SCD AUC.
- *Risk*: AUC of $\approx 0.77$ is too modest to publish. *Mitigation*:
  the contribution is the *correct* number, not the largest number;
  pair it with the negative result on prior architectures (which is the
  more cited finding).
- *Risk*: NeurIPS reviewers see this as primarily a benchmarking paper.
  *Mitigation*: the concept-bottleneck + GRL training scheme is the
  technical contribution and is novel for clinical time-series.

## 7. What to do today (May 4, 2026)
- Submit the abstract from `Overleaf/main.tex` to OpenReview / NeurIPS
  CMT before the abstract deadline.
- Do **not** modify the abstract scope after submission — the title and
  abstract become immutable for the paper deadline (typically one week
  later).
- Open a tracking branch and start Week 1's data refactor in parallel.
