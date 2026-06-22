# CLAUDE.md — BehaviorGround Project Guide

> **Start of every session:** Read `HANDOFF.md` first. It tracks what was done in previous sessions and what to focus on next.

---

## What This Project Is

BehaviorGround is a research project that exposes and fixes a critical flaw in how the field detects early cognitive decline (Subjective Cognitive Decline, or SCD) in older adults. Current models unknowingly "cheat" — they predict self-reported complaints using other self-reported complaints, instead of learning from actual behavior captured by wearables.

This project audits 7 prior experiments and builds a new, honest pipeline that relies only on objective behavioral signals.

**Target venue:** Top-tier ML/AI conference (to be determined).

---

## The Problem

Across 7 prior projects (Projects 1–7), three issues inflated results:

1. **Self-report contamination** — Survey answers predicting a label defined by similar survey answers (circular)
2. **Data leakage** — Same person's data in both training and test sets
3. **Proxy-label circularity** — Models generating labels from the same features they learn from

Reported AUC 0.82–0.85 collapses to 0.55–0.62 under honest evaluation.

---

## The Fix: BehaviorGround

- **Wearable data only** — Raw accelerometer signals (movement, sleep, activity patterns)
- **Objective cognitive tasks** — Reaction time, memory accuracy (not self-ratings)
- **Adversarial training** — Blocks the model from using self-report shortcuts
- **Fair evaluation** — Leave-One-Subject-Out cross-validation

Expected honest AUC: ~0.75.

---

## Master Task Checklist

Check off each item as it is completed. Work top-to-bottom — later phases depend on earlier ones.

### Phase 1: Pipeline Architecture (do this FIRST)
- [x] Design full architecture diagram (modules, inputs, outputs, data flow)
- [x] Build data loader that separates objective vs. subjective features at the source
- [ ] Build SSL pretraining module for the accelerometer encoder
- [x] Build objective EMA processing tower
- [x] Build causal concept bottleneck with adversarial gradient reversal
- [x] Build the final classifier head
- [x] Build LOSO evaluation harness
- [ ] End-to-end integration test on existing data

### Phase 2: Audit Experiments
- [ ] Re-run Project 3 under strict LOSO + objective-only features
- [ ] Re-run Project 6 under strict LOSO + objective-only features
- [ ] Re-run Project 7 under strict LOSO + objective-only features
- [ ] Document the AUC drop for each project (before vs. after correction)

### Phase 3: TalkBank Integration (when data is available)
- [ ] Receive TalkBank data access
- [ ] Explore and preprocess TalkBank speech/language features
- [ ] Add speech modality tower to the pipeline
- [ ] Re-run experiments with the expanded feature set

### Phase 4: Write the Paper (AFTER pipeline works)
- [ ] Write Methods section based on the built pipeline
- [ ] Write Results section from actual experiment outputs
- [ ] Write Introduction and Related Work
- [ ] Create figures and tables
- [ ] Write Discussion and Conclusion
- [ ] Final editing and formatting for target conference

### Phase 5: Presentation & Submission
- [ ] Update slide deck with final results
- [ ] Prepare supplementary materials
- [ ] Submit to target conference

---

## Data Situation

**Available now:**
- Code, notebooks, and results from Projects 1–7 (in parent `EvoSci_Project/` directory)
- Original dataset: 110 older adults, 14-day EMA + accelerometry

**Pending:**
- TalkBank data — requested, not yet granted

**What can be done without TalkBank:**
- Build the full model pipeline using existing data
- Complete the methodological audit
- Design the evaluation protocol
- Prepare architecture diagrams and method descriptions

---

## Dataset Details

- **110 older adults**, 14 days each
- **Accelerometer** — Minute-level tri-axial (X, Y, Z) wearable readings
- **Objective EMA tasks** — Go/No-Go (d-prime), Symbol Search (RT), Dot Memory (accuracy)
- **Subjective EMA** — mindsharp, anxious, lonely, tired, pain, energetic, depressed (EXCLUDED from pipeline)
- **SCD label** — CERAD + HSA + GDS sum > 6 = SCD-positive

---

## File Layout

| Location | Contents |
|----------|----------|
| `Overleaf/` | LaTeX manuscript, references, style file |
| `Plan/` | 7-week roadmap and 1-day rapid plan |
| `Project_Audit/` | Audit findings for Projects 1–7 |
| `Slides/` | Presentation slide generator + deck |
| Root PDFs | Abstract explanation, dataset documentation |

Original experiment code/data: `C:\Users\sambit\Downloads\EvoSci_Project-20260526T184635Z-3-001\EvoSci_Project\`

---

## Rules for Claude

- **Read `HANDOFF.md` at the start of every session** before doing anything else
- Always use **LOSO cross-validation** — never record-level folds
- Never include subjective EMA features in model inputs
- Objective EMA features (Go/No-Go d-prime, Symbol Search RT, Dot Memory accuracy) are allowed
- Keep the pipeline modular and **pivot-ready** for TalkBank data
- Architecture first, paper second — don't jump ahead to writing before the pipeline works
- Check off completed items in the Master Task Checklist above
