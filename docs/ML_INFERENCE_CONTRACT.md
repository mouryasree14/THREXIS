# ML_INFERENCE_CONTRACT.md (v0.1, package `threxis_ml`)

## 1. Producing the artifacts (must be done on the machine with the data)
1. Run `ransomware_mendeley_v3.ipynb` end to end (including cell 15 `groups_map` and cell 27 bundle). Requires
   `combined_without_3gram.csv` + `Individual/*.csv`, scikit-learn 1.8.0, XGBoost 3.4.1, LightGBM 4.7.0 (per report).
2. New last cell:
   ```python
   import sys; sys.path.insert(0, r"<repo>/ml")
   from threxis_ml.export import export
   export(globals(), out_dir="artifacts/threxis_v1")
   ```
3. Output: `ransomware_pipeline.joblib`, `model_manifest.json`, `feature_schema.json` (1,567 names, order, groups),
   `golden_inputs.csv`, `golden_expected.json`, `research_metrics.json`, `split_ids.json`.
   Use the *same* library versions in the backend environment (pickles are version-sensitive).
   The exporter was tested against a synthetic fixture mirroring the notebook's variable names; it has **not** been run on the real notebook.

## 2. Input contract (schema `fs-1`)
Exactly the 1,567 named numeric columns, matched **by name** (reordering is safe and reported). Metadata columns `ID, filename, RG, family`
are dropped and reported. Rejected with a machine code: `MISSING_COLUMNS`, `EXTRA_COLUMNS`, `DUPLICATE_COLUMNS`, `NON_NUMERIC`,
`NON_FINITE` (NaN/inf; no imputation), `EMPTY_INPUT`, `TOO_MANY_ROWS`, `NOT_TEXT`, `MALFORMED_CSV`, `FILE_TOO_LARGE`.
No value-range check (min-max provenance unverified; observed range is recorded informationally).

## 3. Stages
* Stage 1: bundle detector `predict_proba[:,1] ≥ 0.5` → ransomware. Metrics for *this* detector: **unverified** (audit §2.1).
* Stage 2 (only for stage-1 positives): frozen stage-2 model argmax over 25 classes (alphabetical order); returns top-1 + top-3 probabilities.
* Stage 3 (only for stage-1 positives): score = `1 − max p` of **SoftVote over the stage-2 models**; reject if `> 0.7163312272682193`.
  The loader refuses to start if rule, stage-2 model, class order, feature order or threshold (full precision) differ from the manifest.
* Stage-2 probabilities (frozen LGBM) and the stage-3 score (SoftVote) are different quantities and must be labelled as such in the UI.

## 4. Safety
Checksum verified before unpickling; no retraining; no fallback model; failures surface as `failed`/`analysis_failed`, never as a guess.

## 5. Tests (`python3 -m unittest tests.test_inference` from `ml/`)
22 tests: golden round-trip, tampered bundle, order/threshold mismatch, missing artifact, all schema error codes, stage semantics,
novelty-score definition, stage-1 failure handling, CSV edge cases. Fixture is synthetic and proves code paths only.
