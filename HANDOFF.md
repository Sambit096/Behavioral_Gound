# HANDOFF.md — Session Log

Read this file at the start of every session to know where things left off and what to do next.

---

## Session 1 — June 22, 2026

### What Was Done
- Explored the full project structure (Claude Project + parent EvoSci_Project with Projects 1–7)
- Created `CLAUDE.md` with project overview, master task checklist, and rules
- Created this `HANDOFF.md` for session-to-session tracking
- Established the priority order: build pipeline first, write paper after

### Key Decisions
- Conference target is **not yet decided** — keep flexible
- **TalkBank data** is pending — design everything to work without it for now, but make it easy to add later
- **No paper writing** until the pipeline architecture is fully built and tested
- The pipeline must be modular so new data sources (like TalkBank) can plug in without rewriting everything

### What Was NOT Done
- No model code written yet — the pipeline exists only in planning documents
- No data loading or preprocessing code created
- No experiments re-run under corrected protocols

### What to Do Next Session
1. Review existing Project 4 code (cleanest prior work, AUC 0.72 with LOSO) as a starting point
2. Design the full pipeline architecture — define each module with clear inputs and outputs
3. Set up the code folder structure for the new pipeline
4. Start building the data loader that cleanly separates objective from subjective features

### Open Questions for the User
- Which framework to use? (PyTorch is the likely default)
- Is GPU access available for training?
- Any timeline pressure or soft deadlines to be aware of?

---

## Session 1 (continued) — June 22, 2026

### What Was Done
- Reviewed Project 4 code (1D-CNN + Transformer) — it's skeletal (mock labels, no LOSO, 50 lines of model code)
- Reviewed the 7-week implementation plan, 1-day plan, and full audit of Projects 1–7
- Inspected all three data CSVs to get exact column names for accelerometer, EMA, and baseline survey
- **Designed the full pipeline architecture** — documented in `code/ARCHITECTURE.md` with ASCII diagrams, module breakdown, tensor shapes, and data flow
- **Built the complete code structure** with all core modules:
  - `code/behaviorground/data/` — datasets.py (AccelerometerDataset + EMADataset with objective/subjective split), labels.py (SCD label builder from CERAD+HSA+GDS), splits.py (LOSO + grouped K-fold)
  - `code/behaviorground/models/` — acc_encoder.py (1D-CNN + Transformer with padding mask), ema_encoder.py (MLP), fusion.py (two-tower concat), grl.py (Gradient Reversal Layer), concept_bottleneck.py (objective + adversarial heads), classifier.py (SCD head), behaviorground.py (full end-to-end model)
  - `code/behaviorground/training/` — losses.py (combined classification + concept + adversarial loss), trainer.py (training loop + model builder)
  - `code/behaviorground/evaluation/` — evaluator.py (LOSO loop + metrics: AUC, accuracy, precision, recall, F1)
  - `code/scripts/train.py` — main entry point that loads data, runs LOSO, reports results
  - `code/configs/default.yaml` — all hyperparameters and data paths
- Updated the CLAUDE.md checklist — 6 of 8 Phase 1 items checked off

### Key Decisions
- **PyTorch** is the framework (matching Project 4)
- Architecture is a **two-tower model**: ACC encoder (1D-CNN + Transformer) + EMA encoder (MLP) → fusion → concept bottleneck → classifier
- The concept bottleneck has two heads: **objective** (supervised) and **adversarial** (gradient-reversed to destroy subjective signal)
- Combined loss: `classification + 0.5*objective_concept + 0.3*adversarial`
- Data loader creates a **padding mask** for ACC windows (fixing the zero-padding bias flagged in Project 4's audit)
- EMA features split at the source: only objective features (Go/No-Go, Symbol Search, Dot Memory) enter the model

### What Was NOT Done
- **SSL pretraining module** not built yet — this is the masked-window reconstruction task for the ACC encoder
- **End-to-end integration test** not run yet — need to verify the pipeline actually trains on the real data
- No experiments re-run under corrected protocols
- Objective concept targets (gait variability, sleep fragmentation, d' slope) need to be computed from raw data — currently zeros

### What to Do Next Session
1. **Run the integration test** — execute `train.py` on the real data to verify the pipeline trains end-to-end without errors
2. **Compute objective concept targets** — derive gait variability from ACC, sleep fragmentation from sleep column, d' slope from Go/No-Go across days
3. **Build the SSL pretraining module** — masked-window reconstruction on raw accelerometry
4. **Fix label loading** — the baseline survey CSV has a multi-row header that needs careful parsing; verify labels match expected counts
5. If time: start the audit experiments (re-run Projects 3/6/7 under strict LOSO)

### Open Questions for the User
- Is GPU available? The full 93-participant LOSO with ACC data (~2M rows) will be slow on CPU
- Should we start with a smaller subset (e.g., 20 participants) for faster iteration?
- Any preference on how to compute the objective concept targets (gait variability, sleep fragmentation)?

---

<!--
Copy this template for each new session:

## Session [N] — [Date]

### What Was Done
-

### Key Decisions
-

### What Was NOT Done
-

### What to Do Next Session
1.
2.
3.

### Open Questions for the User
-
-->
