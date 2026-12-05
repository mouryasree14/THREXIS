# PROJECT_AUDIT.md — THREXIS: Beyond Known Threats (Phase 1)

Audit date: 2026-12-05. Scope: the three files supplied. **No repository was supplied or found** in the working
environment (searched for `.git`, `package.json`, datasets, `*.pkl`, `*.joblib`: nothing).

## 1. Inventory of what exists

| Item | Status | Notes |
|---|---|---|
| Implementation Prompt Pack (.docx) | read in full | 10 phases; each has stop conditions |
| Research report (PDF, 19 pp.) | read in full | IEEE-style paper + screenshots of notebook runs |
| Notebook `ransomware_mendeley_v3` (.ipynb, 30 cells, 489 KB) | read in full (code + saved outputs) | v3 "clean protocol" |
| Existing repository (frontend/backend/DB/tests) | **ABSENT** | cannot audit, preserve or extend |
| Dataset CSV (`combined_without_3gram.csv`, 2,675 × 1,573) | **ABSENT** | notebook points at `C:\Users\Harini Sai\Downloads\CSVs\...` |
| Individual feature CSVs (`header/imported_dll/function_call/entropy.csv`) | **ABSENT** | needed for feature-group membership |
| `ransomware_pipeline.joblib` and other `results_mendeley_v3/*` | **ABSENT** | the notebook *writes* them; none were supplied |
| MASTER UI/UX DESIGN PROMPT | **ABSENT** | Pack says to attach it from Prompt 3/5 onward |

## 2. ML audit (from the notebook, not from the report)

* Data: 2,675 raw → 2,665 after dropping 10 exact duplicates (0 label conflicts); 1,567 features; `RG` 0/1; families 1–40
  (`FAM` dict, cell 2). Original split: train = families 1–25 (+1,134 goodware), test = families 26–40 (+133 goodware).
* Feature groups (cell 15 output): header 77, imported_dll 275, function_call 1,084, entropy 131 = 1,567.
  **The 1,567 feature names are not printed anywhere in the supplied files.**
* Preprocessing: features already min-max scaled by the dataset authors (provenance unverified);
  each model is `Pipeline([VarianceThreshold(0.0), clf])`; no other scaling.
* Stage 1: 6 candidates (RF, ET, XGB, LGBM, SVM, SoftVote), threshold fixed 0.5. Selected: LGBM (P), RF (U).
* Stage 2: 25 classes, `LabelEncoder` order (alphabetical), `classes = arange(25)`. Selected: LGBM.
* Stage 3: rule "SoftVote conf", score `1 − max p` of the mean of the five stage-2 models, threshold
  `0.7163312272682193` (full precision, printed in cell 21), calibrated on `K_cal` (n=163), models not refitted afterwards.
* Report numbers cross-checked against saved notebook outputs (all found): 2,665/1,567; P-LGBM 0.8535 bal-acc, 0.9916 recall,
  0.2846 FPR; U-RF 0.8703 / 0.7558; Stage-2 LGBM 0.8390 acc, 0.7301 macro-F1, 0.7620 bal-acc; Stage-3 0.4545 unseen flagged,
  0.1268 known rejected; pipeline 0.8049 correct-family.

### 2.1 Critical finding — deployment bundle ≠ strictly evaluated pipeline (cell 24 vs cell 27)

| | Strict evaluation (cell 24) | Deployment bundle (cell 27) |
|---|---|---|
| Stage-1 detector | experiment **U** model (RF), fit on `dev_U` | experiment **P** model (LGBM per report), **refit on ALL 2,665 rows** |
| Stage-2 models, threshold | `K_fit`, `thr_all` | identical objects (not refitted) |

Consequences: (1) the bundle's detector has **no held-out evaluation** — it has seen every sample incl. families 26–40 and every
test row; (2) the end-to-end figures (80.49 % / 24.42 % / 24.42 % / 51.17 %) and the 75.58 % unseen recall describe a *different*
detector than the one in the bundle; (3) the closest honest reference for the bundled detector is the P-experiment result
(99.16 % recall but **28.46 % false-positive rate on goodware**), i.e. expect many goodware flagged as ransomware;
(4) the 0.7163… threshold remains valid because the stage-2 models are the same objects it was calibrated on.
The package encodes this in `model_manifest.json` (`stage1_detector.evaluated_as_deployed = false`).

### 2.2 Other risks
* The pickle contains `SoftVote` defined in `__main__`; loading needs the shim in `threxis_ml.runtime` (tested). Pickles execute
  code on load → checksum verified against the manifest before loading; only load artifacts you built.
* Provisional unseen-family results (families 26–40 inspected earlier) — keep the report's caveat on every benchmark view.
* **Raw-EXE scanning is blocked**: feature semantics/extraction code of the dataset authors (Moreira et al.) and the exact
  feature names are not available; therefore no EXE support may be claimed.

## 3. Gap analysis (11 screens)

| Screen | Status |
|---|---|
| Landing, Auth | absent (no repo); buildable |
| Dashboard, History, Incidents, Reports, Settings, Admin | absent; buildable (do not depend on model artifacts) |
| Detection (feature CSV), Classification, File Analysis | **blocked**: need exported artifacts + schema |
| Threat Intelligence (25 families) | partly buildable: family names + K_test support from report; per-family metrics from notebook output cell 21 |
| Model Analytics | buildable from verified notebook/report values; SHAP unverified (needs real model) |

## 4. Decisions needed — see PROJECT_STATUS.md §"Decisions & inputs required".
