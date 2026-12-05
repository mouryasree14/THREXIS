# PROJECT_STATUS.md — THREXIS: Beyond Known Threats

_Last updated: 2026-12-05_

## Summary
**Not a runnable application yet.** Phase 1 is done; Phase 2 is partly done and **blocked on artifacts that were not supplied**.
Phases 3–10 were deliberately **not started**: the Prompt Pack forbids fake predictions and forbids proceeding past an unresolved
critical dependency, and the working environment has no network access (FastAPI, SQLAlchemy, LightGBM, XGBoost, pytest could not be
installed), so a backend could not be run or tested here.

| Phase | Status | Evidence |
|---|---|---|
| 1 Audit & architecture | Done (no repo existed to audit) | PROJECT_AUDIT.md, ARCHITECTURE.md |
| 2 ML validation | Partial: package, exporter, contract, tests done; **real artifacts, golden tests vs real notebook, schema names: BLOCKED** | `ml/` |
| 3–10 | Not started | — |

## Tests actually run
* `python3 -m unittest tests.test_inference` → **22 passed** (synthetic fixture; sklearn 1.9.1, Python 3.12).
* Cross-process unpickle test of a `__main__.SoftVote` → passed (fails without shim, loads with it, `__main__` restored).
* Not run: anything against the real model, real data, a backend, a frontend, a database, a browser.

## Decisions & inputs required from you
1. **Repository**: none attached. Attach it (zip) or confirm this is greenfield.
2. **Artifacts**: run the notebook + `export(...)` (see ML_INFERENCE_CONTRACT.md §1) and provide `artifacts/threxis_v1/`
   (or the CSVs + `results_mendeley_v3/`). Without the 1,567 real feature names no schema, upload validation or inference can exist.
3. **Which Stage-1 detector to deploy** — your call, not mine:
   (a) notebook bundle: pooled LGBM refit on all rows — never held-out evaluated; reference P-result 99.16 % recall / 28.46 % goodware FPR;
   (b) strictly evaluated U-RF — 75.58 % unseen recall, 1.53 % FPR, but would need to be exported/fit and versioned separately;
   (c) other. I will not silently pick one.
4. **MASTER UI/UX DESIGN PROMPT** — referenced by the pack, not attached.
5. **"11 screens"** — the pack never lists them. My proposal: Landing, Auth, Dashboard, Detection, Classification, Threat Intelligence,
   Incidents, File Analysis, Model Analytics, Reports, Settings (+ admin Users/Audit). Confirm or correct.
6. **Name**: THREXIS vs. RansomShield AI (pack/report). Which appears in the UI, API titles and PDFs?
7. **Where to build Phases 3–10**: these need a network-enabled environment with the repo (e.g. Claude Code locally). Confirm.

## Known limitations (carried from report/audit)
Unseen-family results provisional (families 26–40 inspected earlier); deployed detector unevaluated; raw-EXE scanning not possible
(extractor + feature names unavailable) — will be shown as unavailable, never simulated; static precomputed features only.

## Acceptance checklist (honest)
Audit ✔ (no repo) · discrepancy documented ✔ · schema versioned ✘ (names missing; format defined) · golden tests ✘ (generator written, untested on real data)
· everything else ✘ not started.

## Next phase
Phase 2 completion (after item 2/3 above), then Phase 3 backend.
