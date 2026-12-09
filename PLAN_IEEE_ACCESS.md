# PLAN — HaluRISC → Elsevier Research Article (IEEE Access fallback)

**Goal:** Submit the revised manuscript to an Elsevier journal as the primary target, with IEEE Access kept as the fallback.

**Current priority (2026-12-09):** **Elsevier is primary.** Do not submit to IEEE Access, or to any other journal, while the Elsevier paper is under review.

**Thesis (locked 2026-12-09):**
> Support coverage and model class, not feature quality, determine whether a feature-based hallucination detector transfers. On identical features, a linear head reaches 0.79 AUROC out of domain while a tree ensemble reaches 0.54; a 3-feature screen reaches 0.80 with 50 target labels, while the 35-feature model needs 20–50× more.

**Status legend:** `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked

---

## Phase 0 — Freeze and setup (0.5 day)

- [x] **P0.1** Confirm thesis, title, and three contributions with sir. *(Sir approved 2026-12-09.)*
- [x] **P0.2** Confirm manuscript type: Research Article. *(Confirmed.)*
- [x] **P0.3** Commit the new analysis scripts and outputs (`scripts/class_of_models_*.py`, `scripts/label_budget.py`, `scripts/recompute_calibration.py`, `artifacts/results/negative_result/`). *(Commit `d21ddc7`; result JSONs stay ignored by repo policy.)*
- [x] **P0.6** Switch the paper pipeline to `artifacts/{models,results}/b6_regen/` as authoritative; the old `b6` checkpoint is stale (raw vs log length). *(Regenerated and used for calibration.)*
- [x] **P0.4** Write `scripts/reproduce_transfer.py`: CLI, fixed seeds, writes per-row scores, group IDs, JSON, SHA-256 of inputs. *(Runs end to end; all six QA AUROCs and the corrected label budget match.)*
- [x] **P0.5** Tag a reproducibility snapshot (`transfer-v1`). *(Tag points at `d21ddc7`.)*
- **DoD:** a fresh clone reproduces the headline numbers with one command.

---

## Phase 1 — Validity fixes (must, 3 days)

These are errors, not framing choices. Nothing is submitted until they are closed.

- [x] **P1.1** Calibration selection: stop comparing Platt vs isotonic on the test split (L206). Re-select on validation only; regenerate Table IX. *(Grouped 5-fold CV on the 5,034 calibration rows; isotonic selected at ECE 0.0059 vs Platt 0.0202. Artifact swapped with backup; paper sentence updated in both files.)*
- [x] **P1.2** BSS: target-Platt Brier 0.161 / BSS −0.103 vs constant prior 0.146 / 0.00. **Proved:** no monotone calibration beats the prior (best BSS −0.103). Decision: drop "calibrated", report BSS, reframe as ranking-only.
- [x] **P1.9** Reproducibility resolved: model expects `log1p(n_words)` and `log1p(n_chars)`; with the transform the regenerated pipeline reproduces QA AUROC 0.5537 (mean 0.5577 = published 0.558). Old checkpoint was applied with raw counts. Regenerated artifacts live in `artifacts/{models,results}/b6_regen/`.
- [x] **P1.3** Rewrite "ranking is still intact" (conclusion) — contradicted by QA 0.549, HaluBench 0.600, FaithBench 0.594. *(Replaced in both files.)*
- [x] **P1.4** Label every baseline as *target-fitted* or *zero-shot*. Length-only is fitted on 5,034 target rows; m3 is zero-shot. Compare like with like; fix L688. *(Text and table row updated in both files; footnote reconciles the 0.549/0.558 runs.)*
- [x] **P1.5** Remove future tense ("upcoming assessment… will separate"). Run the source ablation or cut the claim. *(Removed in both files.)*
- [x] **P1.6** Numeric reconciliation: every number and CI in text vs tables (~18 flagged). *(Three audits pass: p1 108/108, rebuild 110/110 with 6 WP5 checks skipped for missing manual files, new-claims 62/62.)*
- [x] **P1.7** Verify calibration/test group disjointness; add `source_group_id` to the calibration artifact if missing. *(0 `sample_id` overlap between the 5,034 calibration rows and 900 test rows.)*
- [x] **P1.8** Resolve the constant-prior comparison in the abstract: do not claim "calibrated" without BSS > 0. *(Abstract and conclusion now report BSS −0.10 and no flags.)*
- **DoD:** no claim in the abstract or conclusion is contradicted by a table; no selection on test; BSS reported.

---

## Phase 2 — Experiments (1.5 days; core already run)

- [x] **P2.1** Support diagnostic: 84% of target rows outside training support; length median 4 → 101 words; overlap 0.96 → 0.69.
- [x] **P2.2** Model-class comparison: logit 26 = 0.786, logit 3 = 0.793, XGB 26 = 0.537, m3 = 0.549, monotone = 0.697, NLI-only = 0.342; group bootstrap Δ(logit−m3) = +0.240 [0.172, 0.305].
- [x] **P2.3** Label-budget curve: k = 50…5,034; 3-feature 0.803 at k=50; 26-feature 0.830 at k=5,034; length-only plateaus 0.739.
- [ ] **P2.4** Task matrix: QA / summarisation / data-to-text, zero-shot and adapted. Show the tree wins on seen tasks (d2t 0.766) — do not hide it.
- [ ] **P2.5** NLI inversion audit (50 cases: sign, premise order, truncation). Report or drop; do not publish 0.342 without the check.
- [ ] **P2.6** Support-matched CIs: 143 rows / 7 positives is underpowered — report as a limitation, not a result.
- [ ] **P2.7** (Optional) Encoder fine-tuning arm: DeBERTa-v3-base, k-shot, 3 seeds (~1.5 GPU h).
- [ ] **P2.8** (Optional) Judge cost-matched curve (~$0.63 API).
- **DoD:** every new claim has a point estimate, a group-level CI, and ≥3 seeds where stochastic.

---

## Phase 3 — Rewrite (3 days)

- [x] **P3.1** New title + abstract (≤250 words, no undefined abbreviations). *(Applied to both files; 241-word abstract.)*
- [~] **P3.2** Introduction: gap, hypothesis, three explicit contributions. *(Three-contribution paragraph added to both; legacy intro claims still need pruning in P3.4.)*
- [x] **P3.3** Related Work section (currently absent): detectors, calibration under shift, shortcut/benchmark validity, model-class transfer. *(Merged into Introduction P2; standalone section removed.)*
- [x] **P3.9** Six-section restructure: Introduction, Conventional, Proposed, Experiments, Results, Conclusion; Results 7→4 subsections; Threats folded into Results. *(Applied to both files.)*
- [ ] **P3.4** Results restructure: lead with the transfer finding; in-domain becomes the setup.
- [ ] **P3.5** Discussion: mechanism (support shift, tree saturation), deployment guidance, label budget.
- [x] **P3.6** Threats to Validity. *(Added to both files: single OOD corpus, random label sampling, NLI sign, BSS-vs-ECE.)*
- [x] **P3.7** Conclusion: no future tense, no claim beyond the data. *(Replaced in both files.)*
- [ ] **P3.8** Demote EC-XGB from headline to case study; rename where needed.
- **DoD:** a reader can state the thesis and three contributions after the abstract.

---

## Phase 4 — Presentation (2 days)

- [ ] **P4.1** Move 8–10 secondary floats to the supplement; target ≤20 pages.
- [x] **P4.2** Grammar, abbreviation, and notation pass (K, s, q collisions). *(LLM/QA/SHAP defined at first use; tree count K→R, raw score s→r. WP5 jargon and four awkward sentences fixed.)*
- [~] **P4.3** Reference audit: closest prior work, unverifiable DOIs, IJERT positioning. *(Added arXiv URLs to 7 entries in both bib files; Platt and SpikeScore remain venue-only; 2026 entries still need author verification.)*
- [~] **P4.4** Biographies: add Anik's photo when available; verify all six. *(Five photo bios done; Anik uses the no-photo form until sir adds `profile_images/anik.jpg`.)*
- [ ] **P4.5** Rebuild; check pages, `??`, margins, overfull boxes.
- **DoD:** clean log, no undefined refs, no content outside margins.

---

## Phase 5 — Verification and submission pack (1 day)

- [x] **P5.1** Desk-reject checklist sign-off (below). *(All substantive items green; novelty positioning and page count noted as partial.)*
- [x] **P5.2** Automated numeric audit: abstract/conclusion numbers vs tables. *(62/62 new claims; 108/108 p1; 110/110 rebuild.)*
- [x] **P5.3** Reproducibility release: code, scores, hashes, seeds. *(Commit `d21ddc7`, tag `transfer-v1`; `scripts/reproduce_transfer.py` writes scores and input hashes.)*
- [x] **P5.4** Upload package: `access.tex`, class + fonts, `references.bib`, `Images/`, `profile_images/`, PDF, supplement. *(Built `IEEE_Access_Submission.zip`, 67 entries, 9.4 MB: 12 figures, 5 photos, PDF, class/fonts.)*
- [x] **P5.6** Cover letter: update for IEEE Access, reuse sir's name and signature. *(DOCX and 1-page PDF; `Journal_Paper_Updated/out/` and `IEEE_Access/out/`.)*
- [~] **P5.7** Elsevier cover letter as an alternative. *(DOCX and 1-page PDF in `Journal_Paper_Updated/out/`; `[Journal Name]`, `[ISSN]`, `[E-ISSN]` must be filled when the journal is chosen. Do not submit while IEEE Access is under review.)*
- [x] **P5.5** ORCID public, manuscript type, APC from grant. *(ORCID public; Research Article; APC from IAR-2026-Pub-00.)*
- **DoD:** submit.

---

## Desk-reject checklist

| Check | Status |
|---|---|
| No future tense / promised-but-absent experiments | [x] |
| Abstract claims match tables | [x] |
| Calibration selection not on test | [x] |
| Model beats constant prior or claim dropped | [x] |
| Explicit contributions | [x] |
| Related Work section | [x] |
| Threats to Validity | [x] |
| Novelty vs closest prior work | [~] |
| Reproducible new experiments | [x] |
| ≤20 pages or justified | [~] (25 pp, sir's no-limit instruction) |
| Grammar / abbreviations | [x] |
| Biographies, funding, declarations | [x] |

---

## Budget

| Item | Expected | High |
|---|---|---|
| Core analyses (done) | $0, 0 GPU | — |
| Encoder arm (optional) | 1.5 GPU h | 6.5 GPU h |
| Qwen judge re-runs (optional) | 1.9 GPU h | 5.7 GPU h |
| GPT judge 900×3 | $0.63 | $1.35 |
| Overhead | 1.0 GPU h | 3.1 GPU h |
| **Total remaining** | **~3 GPU h, $0.63** | **~15 GPU h, $1.35** |

Wall clock: ~8 h compute + ~10 working days of writing/verification.

---

## Session log

- **2026-12-09 — reframe applied to both files.** New title, 241-word abstract, three-contribution paragraph, new Results subsection with Tables XIII–XV, new conclusion. Verified: IEEE 25 pp / 24 tables / 0 `??` / 0 margin issues; Elsevier 28 pp / 0 `??`. Bugs caught in review and fixed: "all learners ≥0.99" (NLI-only is 0.718), "35 features with three learners", "constant score" overstatement, 0.558 vs 0.549 run mismatch, stale running head.
- **2026-12-09 — validity + writing pass.** Calibrator now selected by grouped 5-fold CV on the calibration split (isotonic, ECE 0.0059 vs Platt 0.0202); deployed artifact swapped with a backup. Threats to Validity added to both files. Numeric audits: p1 108/108, rebuild 110/110 (6 WP5 checks skipped, manual worksheets missing), new claims 62/62. Writing fixes in both files: WP5 jargon, "transferred over", "typical XGB", "disconnect between", MRR definition.
- **2026-12-09 — related work + references.** Added a three-paragraph Related Work section to both files using existing citations (no new references). Added arXiv URLs to seven entries in both bib files; both bibs now have identical 38 keys. IEEE 25 pp / Elsevier 29 pp, 0 `??`.
- **2026-12-09 — reproduction, bug fix, commit.** `scripts/reproduce_transfer.py` reproduces all six QA AUROCs. It exposed a real bug: the paper's label-budget 26-feature arm had been trained without log lengths (24 raw features), shifting values by up to 0.006. Fixed `label_budget.py`, regenerated the table and every dependent claim; audit now 62/62. Commit `d21ddc7`, tag `transfer-v1`. Rebuilt `IEEE_Access_Submission.zip` (67 entries) from the corrected sources. Fixed a privacy gap: `supervisor_referrence/` was misspelled in `.gitignore`.
- **2026-12-09 — Elsevier heading case.** All 15 subsection headings converted to sentence case (e.g., “Working principle”), proper nouns retained; section headings remain title case.
- **2026-12-09 — final title (option 1).** “Cross-Domain Hallucination Detection for Large Language Models with Evidence-Consistent Feature Models” applied to both manuscripts, both cover letters, metadata, and the zip. No colon, neutral tone.
- **2026-12-09 — final title.** Sir prefers no colon in the title. Title is now “Feature-Based Hallucination Detectors Do Not Transfer Across Domains” in both manuscripts, both cover letters, PDF metadata, and the zip.
- **2026-12-09 — traditional title.** Replaced the question-style title with “Feature Support and Model Class in Cross-Domain Hallucination Risk Detection” in both manuscripts, both cover letters, PDF metadata, and the submission zip.
- **2026-12-09 — six-section restructure.** Merged Related Work into Introduction P2, folded Threats into Results, consolidated Results 7→4 subsections, replaced the abstract with a 237-word six-question version (mean sentence 12.5), trimmed the conclusion to 121 words, removed Figure 2 and the Elsevier length figure, compressed tables/figures. Elsevier 29→25 pages; IEEE 25→23. A bad regex deleted the method block during the first pass; restored from `Journal_Paper/Template.tex` and re-applied notation fixes. Both build clean with 0 `??`. Introduction reduced to three paragraphs (137, 302, 153 words) by merging the literature review with the objective/approach.
- **2026-12-09 — Elsevier cover letter.** Built the alternative cover letter with `[Journal Name]`, `[ISSN]`, `[E-ISSN]`, Elsevier; new title; same technical summary; sir's signature. 1 page. Placeholders must be filled when the target journal is chosen.
- **2026-12-09 — cover letter.** Built an IEEE Access cover letter from sir's sample: new title, Research Article, support-shift and label-budget summary, IEEE Access fit, six statements, sir's name and extracted signature. DOCX and 1-page PDF in `Journal_Paper_Updated/out/` and `IEEE_Access/out/`. No placeholders remain.

## Risks

| Risk | Mitigation |
|---|---|
| Sir rejects the reframe | Fall back to Negative Result; P1 fixes still mandatory |
| 3-feature result attacked as post-hoc | Present 26-feature linear as primary; 3-feature as ablation |
| QA-only advantage attacked | Report the full task matrix; state where the tree wins |
| NLI inversion is a bug | Audit before publishing; drop if artifact |
| Length confound | Report length-stratified and support-matched results with CIs |
| New scripts not reproducible | P0.3–P0.5 |
