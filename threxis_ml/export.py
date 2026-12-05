"""NOTEBOOK-SIDE ARTIFACT EXPORTER (run once, on the machine that has the dataset).

Usage, as a NEW LAST CELL of ransomware_mendeley_v3.ipynb (after the deployment-bundle cell):

    import sys; sys.path.insert(0, r"<path to threxis>/ml")
    from threxis_ml.export import export
    export(globals(), out_dir="artifacts/threxis_v1")

It does not retrain anything. It reads the already-fitted objects in the notebook namespace and writes:
  ransomware_pipeline.joblib   (copied from RESULTS)      model_manifest.json      feature_schema.json
  golden_inputs.csv + golden_expected.json                research_metrics.json    split_ids.json (copied)
Golden expectations come from the NOTEBOOK's own predict_all/apply_rule/knn_dist/predict_samples.
"""
from __future__ import annotations
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _need(ns: dict, *names):
    miss = [n for n in names if n not in ns]
    if miss:
        raise RuntimeError(f"notebook variables missing (run all cells first): {miss}")


VARIANTS = ("deployment_P", "strict_U")

# Counts printed in the report (Table VIII) for the strict pipeline. Used only to CHECK a reproduction.
REPORT_COUNTS = {"known_correct": 165, "known_rejected": 24, "known_wrong_family": 13, "known_missed_stage1": 3,
                 "unseen_unknown": 94, "unseen_missed_stage1": 94, "unseen_known_label": 197,
                 "goodware_correct": 129, "goodware_flagged": 2}


def reproduce_strict(ns: dict, b: dict) -> dict:
    """Re-run the strict-pipeline test set (K_test + original test partition) through bundle `b` and compare with the
    notebook's own cell-24 output `out`. Raises if any prediction differs; reports (does not hide) report-count diffs."""
    _need(ns, "pipe_test", "out", "predict_samples", "feat_cols")
    out, X = ns["out"], ns["pipe_test"][list(ns["feat_cols"])]
    got = ns["predict_samples"](X, bundle=b)
    lab_bad = int((got["label"].values != out["final"].values).sum())
    pdiff = float(np.max(np.abs(got["ransomware_prob"].values - out["ransomware_prob"].values)))
    if lab_bad or pdiff > 1e-9:
        raise RuntimeError(f"strict bundle does NOT reproduce notebook cell 24: {lab_bad} label mismatches, max |dp|={pdiff:.3g}")
    unk, gw = "Unknown / new family", "Goodware"
    kn, un, gd = (out[out.group_type == t] for t in ("known ransomware", "unseen ransomware", "goodware"))
    counts = {"known_correct": int((kn["final"] == kn["fam_name"]).sum()), "known_rejected": int((kn["final"] == unk).sum()),
              "known_wrong_family": int(((kn["final"] != kn["fam_name"]) & ~kn["final"].isin([unk, gw])).sum()),
              "known_missed_stage1": int((kn["final"] == gw).sum()), "unseen_unknown": int((un["final"] == unk).sum()),
              "unseen_missed_stage1": int((un["final"] == gw).sum()), "unseen_known_label": int((~un["final"].isin([unk, gw])).sum()),
              "goodware_correct": int((gd["final"] == gw).sum()), "goodware_flagged": int((gd["final"] != gw).sum())}
    diffs = {k: {"got": counts[k], "report": REPORT_COUNTS[k]} for k in counts if counts[k] != REPORT_COUNTS[k]}
    return {"n_rows": int(len(out)), "label_mismatches": lab_bad, "max_abs_prob_diff": pdiff, "counts": counts,
            "report_counts": REPORT_COUNTS, "matches_report": not diffs, "diffs": diffs}


def export(ns: dict, out_dir: str, n_golden_per_group: int = 8, variant: str = "deployment_P") -> dict:
    """variant="deployment_P" (default, unchanged behaviour): the cell-27 bundle (pooled-P detector refit on ALL rows).
    variant="strict_U": same family models + threshold, but the Stage-1 detector is the strictly evaluated U detector
    (`det`, cell 24, fit on dev_U only). Nothing is retrained; `det` is read from the notebook namespace."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    _need(ns, "bundle", "feat_cols", "df", "K_test", "test_U", "RESULTS", "RS", "THR1", "final",
          "resP", "resU", "S2_MODEL", "REJECT_RULE", "predict_all", "apply_rule", "knn_dist", "predict_samples")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    feat_cols = list(ns["feat_cols"])
    repro = None
    if variant == "strict_U":
        _need(ns, "det", "SoftVote", "BIN", "pipe_test", "out")
        import joblib
        b = {**ns["bundle"], "detector": ns["SoftVote"](ns["det"], ns["BIN"])}
        bundle_name = "ransomware_pipeline_strict.joblib"
        joblib.dump(b, out / bundle_name)
        repro = reproduce_strict(ns, b)
    else:
        b = ns["bundle"]
        bundle_name = "ransomware_pipeline.joblib"
        src_joblib = Path(ns["RESULTS"]) / bundle_name
        if not src_joblib.is_file():
            raise RuntimeError(f"{src_joblib} not found; run the deployment-bundle cell first")
        shutil.copy2(src_joblib, out / bundle_name)
    assert list(b["feature_columns"]) == feat_cols, "bundle feature order != notebook feat_cols"
    rule = b["rejection_rule"]; thr = b["rejection_thresholds"][rule]
    if isinstance(thr, tuple):
        raise RuntimeError("frozen rule is the combined rule; extend the exporter before deploying it")

    # ---- feature schema (exact names + order + groups + observed ranges, informational only)
    gm = ns.get("groups_map")
    dfX = ns["df"][feat_cols]
    schema = {"schema_version": "fs-1", "n_features": len(feat_cols), "feature_names": feat_cols,
              "dtype": "float64", "missing_values": "rejected (training data had 0 NaN; no imputation)",
              "scaling": "features are min-max scaled by the dataset authors (Mendeley V3); scaling provenance not verified; "
                         "the model applies no further scaling, only a VarianceThreshold(0) filter fitted inside each pipeline",
              "metadata_columns_not_features": ["ID", "filename", "RG", "family"],
              "feature_groups": gm if gm else None,
              "feature_groups_note": None if gm else "group membership unavailable (individual CSVs not found when exporting)",
              "observed_training_range": {"min": float(dfX.min().min()), "max": float(dfX.max().max()),
                                          "note": "informational; not enforced"},
              "constant_features_in_training": int((dfX.nunique() <= 1).sum())}
    (out / "feature_schema.json").write_text(json.dumps(schema, indent=1), encoding="utf-8")

    # ---- golden cases (fixed seed; computed with the notebook's own functions)
    rs = np.random.RandomState(ns["RS"])
    kt, tu = ns["K_test"], ns["test_U"]
    pick = lambda frame: frame.iloc[rs.choice(len(frame), size=min(n_golden_per_group, len(frame)), replace=False)]
    g = pd.concat([pick(kt), pick(tu[tu.RG == 1]), pick(tu[tu.RG == 0])])
    Xg = g[feat_cols]
    p1 = b["detector"].predict_proba(Xg)[:, 1]
    Pm = ns["predict_all"](b["family_models"], Xg, b["classes"])
    dist = ns["knn_dist"](b["nn_reference"], Xg.values)
    fl = ns["apply_rule"](rule, Pm, dist, b["rejection_thresholds"])
    fam = b["family_names"][Pm[b["stage2_model"]].argmax(1)]
    ref = ns["predict_samples"](Xg, bundle=b)  # the notebook's own end-to-end function, on the bundle being exported
    m = rule.replace(" conf", "")
    cases = []
    for k in range(len(g)):
        cases.append({"id": int(g["ID"].iloc[k]), "label": str(ref["label"].iloc[k]),
                      "ransomware_prob": float(ref["ransomware_prob"].iloc[k]) if "ransomware_prob" in ref else float(p1[k]),
                      "family_pred": str(fam[k]), "novelty_score": float(1 - Pm[m][k].max()), "rejected": bool(fl[k])})
    inp = g[["ID"] + feat_cols].copy()
    inp.to_csv(out / "golden_inputs.csv", index=False)
    (out / "golden_expected.json").write_text(json.dumps({
        "variant": variant,
        "note": ("generated by the notebook's own functions from the exported bundle. " +
                 ("These rows are HELD OUT for every model in the bundle (K_test + original test partition)." if variant == "strict_U"
                  else "The detector was refit on ALL rows, so these cases test reproducibility of the artifact, not generalisation.")),
        "cases": cases}, indent=1),
        encoding="utf-8")

    # ---- research metrics (verbatim from the notebook's `final` dict)
    (out / "research_metrics.json").write_text(json.dumps({
        "source": "final_results.json produced by ransomware_mendeley_v3 notebook",
        "caveat": "families 26-40 were inspected in earlier project iterations; unseen-family results are provisional",
        "results": json.loads(json.dumps(ns["final"], default=float))}, indent=1), encoding="utf-8")
    sp = Path(ns["RESULTS"]) / "split_ids.json"
    if sp.is_file():
        shutil.copy2(sp, out / "split_ids.json")

    # ---- manifest
    digest = _sha(out / bundle_name)
    import sklearn
    libs = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
            "pandas": pd.__version__}
    for mod in ("lightgbm", "xgboost", "joblib", "scipy"):
        try:
            libs[mod] = __import__(mod).__version__
        except Exception:
            pass
    manifest = {
        "manifest_version": 1, "model_id": f"threxis-{digest[:12]}", "created_utc": datetime.now(timezone.utc).isoformat(),
        "variant": variant, "bundle_file": bundle_name, "bundle_sha256": digest,
        "feature_schema_version": "fs-1", "n_features": len(feat_cols),
        "dataset_sha256": ns.get("DATA_SHA256"), "dataset_rows_clean": int(len(ns["df"])),
        "stage1_threshold": float(b["stage1_threshold"]),
        "stage1_detector": ({
            "model": ns["resU"]["selected"], "experiment": "U (strict unseen families)", "fit_data": "dev_U (excludes K_test and families 26-40)",
            "evaluated_as_deployed": True, "reference_metrics_key": "binary_strict_U",
            "note": "Identical to the detector evaluated end to end in notebook cell 24; report Tables IV/VIII describe this detector."}
            if variant == "strict_U" else {
            "model": ns["resP"]["selected"], "experiment": "P (pooled 40 families)", "fit_data": "ALL cleaned rows (refit for deployment)",
            "evaluated_as_deployed": False, "reference_metrics_key": "binary_pooled_P",
            "note": "The strict end-to-end evaluation used the U-experiment detector "
                    f"({ns['resU']['selected']}, fit on dev_U). Reported U / pipeline metrics do NOT describe this detector."}),
        "strict_reproduction": repro,
        "stage2_model": b["stage2_model"], "stage2_fit_data": "K_fit", "family_names": [str(x) for x in b["family_names"]],
        "class_indices": [int(x) for x in b["classes"]],
        "rejection_rule": rule, "rejection_threshold": float(thr), "rejection_threshold_repr": repr(float(thr)),
        "rejection_calibration": "K_cal (grouped slice of K_dev), target 10% known rejection, family models not refitted",
        "preprocessing_version": "make_pipe: VarianceThreshold(0.0) inside each pipeline; no global scaling",
        "libraries": libs, "protocol_seed": int(ns["RS"])}
    (out / "model_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest
