# One-Day Implementation Plan — NeurIPS 2026 Submission

Plain English. No jargon. Realistic for finishing in one working day
(roughly 10--12 hours, including the writeup).

---

## What We Are Actually Building Today

A short paper that says three things:

1. **The recent multimodal SCD models look good but they are cheating.**
   They predict self-report from self-report.
2. **When we test them fairly, their accuracy drops a lot.**
3. **Our fix (`BehaviorGround`) keeps a meaningful, honest signal.**

We do NOT need to build the full fancy version of `BehaviorGround` today.
We need a *minimum viable version* that demonstrates the point. We can
expand it for the camera-ready later.

---

## The One-Day Schedule (10 chunks, ~1 hour each)

### Chunk 1 -- Set up the workspace (30--60 min)
- Make a fresh folder `Claude Project/code/`.
- Copy `acc_data.csv`, the EMA dataset, and the baseline survey CSV into it.
- Create one Python file per step (1_data.py, 2_baselines.py, 3_ours.py,
  4_audit.py, 5_figures.py). Don't overthink it.
- Pin a Python environment (just `pip install` torch, scikit-learn,
  pandas, numpy, matplotlib, shap). No need for a fancy setup.

### Chunk 2 -- Build the clean dataset (1 hour)
- Build the SCD label exactly as Project 1/3 did: sum the subjective
  survey items; if > 6 -> SCD, else Normal. Drop people whose label is
  truly ambiguous. **Do not** use proxy labels.
- Split the features into two clearly named groups:
  - **Objective** features: accelerometer (X, Y, Z, steps, sleep,
    sedentary time), Go/No-Go d-prime, Symbol Search reaction time,
    Dot Memory accuracy, age, sex, education.
  - **Subjective** features: mindsharp, anxious, lonely, tired, pain,
    energetic, depressed.
- Save these as two separate CSVs. **This split is the whole paper.**

### Chunk 3 -- Reproduce the "old way" results (1 hour)
- Train Random Forest / Gradient Boosting using **all** features
  (subjective + objective) under **5-fold CV stratified by sample**
  (the leaky way -- same participant in train and test).
- Expect to roughly reproduce Project 3's AUC ~0.82.
- Record this as the "Inflated Baseline" row.

### Chunk 4 -- Run the same models the honest way (1 hour)
- Same models, same features, but use **leave-one-subject-out** CV so
  no participant appears in both train and test.
- Expect AUC to drop noticeably (probably to ~0.65--0.70).
- Record as "Strict CV" row.

### Chunk 5 -- Run them with subjective features removed (1 hour)
- Same models, **leave-one-subject-out**, but only objective features.
- Expect AUC to drop further (probably to ~0.55--0.60).
- This is the punchline of the audit: most of the apparent accuracy
  was self-report-to-self-report leakage.
- Record as "Behavior-Grounded" row.

### Chunk 6 -- Build a minimal `BehaviorGround` (2 hours)
- Don't build the whole fancy thing. Build a **simple two-tower model**:
  - Tower A: a small 1D-CNN on the accelerometer time series.
  - Tower B: a small MLP on objective EMA features.
  - Concatenate and pass through a classification head.
- Add **one** trick to make it the "BehaviorGround" version: an
  adversarial head that tries to predict the subjective features from
  the encoder output, with a gradient reversal layer. This forces the
  encoder to forget self-report-like information.
- Train under leave-one-subject-out. Aim for AUC ~0.72--0.78.
- That is enough to make the paper's point.

### Chunk 7 -- Make the results table (30 min)
A single 3-row, 3-column table:

| Setup                                       | Subjective features? | Strict CV? | AUC  |
|---------------------------------------------|----------------------|------------|------|
| Inflated baseline (mimics prior work)       | yes                  | no         | ~0.82|
| Strict CV, all features                     | yes                  | yes        | ~0.68|
| Strict CV, objective features only          | no                   | yes        | ~0.58|
| **`BehaviorGround` (ours)**                 | no, adversarial      | yes        | ~0.75|

The exact numbers don't matter. What matters is the **shape** of the
table: progressively honest evaluations show progressively lower
prior-art numbers, and ours holds up.

### Chunk 8 -- Make 2 figures (1 hour)
- **Figure 1**: bar chart of the four AUCs above. Tells the story at a
  glance.
- **Figure 2**: SHAP / feature-importance plot showing that the
  "inflated baseline" relies on `mindsharp` and self-rated mood, while
  ours relies on objective behavioral features.
- Save as PDFs into `Overleaf/figures/`.

### Chunk 9 -- Write the paper (2--3 hours)
- The abstract is already in `Overleaf/main.tex`. Don't change it.
- Add four short sections after the abstract:
  1. **Introduction** -- 3 paragraphs. Reuse the abstract beats:
     promise, contamination, our fix.
  2. **Method** -- 1 page. Briefly describe the dataset, the
     subjective/objective split, the two-tower model, the adversarial
     head.
  3. **Experiments** -- 1 page. The table from Chunk 7 + the two
     figures from Chunk 8 + a couple of paragraphs reading them.
  4. **Discussion / Conclusion** -- half a page. The reframe: progress
     should be measured by behavior the wearable captures, not by
     self-report it regurgitates.
- Cite the same papers already in `references.bib`.

### Chunk 10 -- Final pass + submit (1 hour)
- Compile the LaTeX. Fix overflow boxes and broken references.
- Re-read the abstract -- make sure every claim it makes is now
  supported by a number or figure in the body.
- Submit to NeurIPS / OpenReview.
- Push the code folder to a private repo for the camera-ready trail.

---

## What We Are Cutting (and Why That's Okay)

These are in the long-form plan but **not** in the one-day plan. They
can be added for the camera-ready, when we have weeks instead of hours:

- Self-supervised pretraining of the accelerometer encoder. (Nice, but
  the adversarial head alone is enough to make today's point.)
- The full causal concept bottleneck with named behavioral concepts.
  (We can describe this as Future Work for now.)
- Invariant Risk Minimization for demographic robustness.
- External validation on a second cohort (NHANES, UK Biobank).
- A formal release of the "Behavior-Grounded SCD" benchmark as a
  package. For today we just describe the protocol.

The paper is still complete and defensible without these -- the
contribution is the **diagnosis of contamination + a working remedy**,
not the maximum-spec method.

---

## Practical Things That Will Save Time

- **Don't tune hyperparameters today.** Use sensible defaults
  (Adam, lr=1e-3, batch size 32, 30 epochs, early stopping). One pass
  per setup.
- **Cache the leave-one-subject-out splits to disk.** Computing them
  every run wastes hours.
- **Plot once, late.** Don't make pretty figures until Chunk 8.
- **Reuse Project 1's `01_preprocess.py` and Project 4's model
  scaffolding** instead of writing from scratch. They already work.
- **If a chunk runs over by 30+ minutes, cut its scope, don't extend
  the day.** The deadline is fixed.

---

## What "Done" Looks Like at the End of the Day

- A compiled PDF in `Overleaf/` with the abstract, ~3 pages of body,
  one table, two figures, and the bibliography.
- A `code/` folder where running `python 4_audit.py` reproduces the
  table.
- A submission confirmation email from NeurIPS.

That's it. Ship it.
