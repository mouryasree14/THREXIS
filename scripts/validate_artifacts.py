#!/usr/bin/env python3
"""Validate an exported THREXIS artifact directory against the research report's invariants.

    python ml/scripts/validate_artifacts.py artifacts/threxis_strict_v1 [--json]

Exit code 0 only if every FAIL-level check passes. Run it inside the BACKEND virtualenv: loading the bundle there is
itself the proof that the pickle is compatible with the deployment environment.
Expected values below are copied from the report / notebook outputs (they are checks, never model inputs).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from threxis_ml import ArtifactError, ThrexisPipeline, verify_golden

FAM = {1: 'Avaddon', 2: 'Babuk', 3: 'Blackmatter', 4: 'Conti', 5: 'Darkside', 6: 'Dharma', 7: 'Doppelpaymer', 8: 'Exorcist',
       9: 'Gandcrab', 10: 'Lockbit', 11: 'Makop', 12: 'Maze', 13: 'Mountlocker', 14: 'Nefilim', 15: 'Netwalker', 16: 'Phobos',
       17: 'Pysa', 18: 'Ragnarok', 19: 'RansomeXX', 20: 'Revil', 21: 'Ryuk', 22: 'Stop', 23: 'Thanos', 24: 'Wastedlocker', 25: 'Zeppelin'}
EXPECTED_FAMILIES = sorted(FAM.values())              # LabelEncoder order
EXPECTED_THRESHOLD_REPR = "0.7163312272682193"       # notebook cell 21 output
EXPECTED_GROUPS = {"header": 77, "imported_dll": 275, "function_call": 1084, "entropy": 131}   # notebook cell 15 output
# (experiment key, metric, expected value rounded to 4 dp) -- report Tables III/IV/VII, notebook cell 26 output
EXPECTED_METRICS = [("binary_pooled_P", "balanced_acc", .8535), ("binary_pooled_P", "recall", .9916), ("binary_pooled_P", "fpr", .2846),
                    ("binary_strict_U", "balanced_acc", .8703), ("binary_strict_U", "recall", .7558), ("binary_strict_U", "fpr", .0153),
                    ("stage2_known", "accuracy", .8390), ("stage2_known", "macro_f1", .7301), ("stage2_known", "balanced_acc", .7620),
                    ("stage3_rejection", "unknown_flagged", .4545), ("stage3_rejection", "known_rejected", .1268)]


def run(art: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    add = lambda name, ok, detail="", warn=False: rows.append((name, "PASS" if ok else ("WARN" if warn else "FAIL"), detail))
    try:
        pipe = ThrexisPipeline.load(art)          # checksum, feature order, class order, threshold gates
        add("load: checksum + schema + manifest consistency", True, pipe.identity["model_id"])
    except ArtifactError as e:
        add("load: checksum + schema + manifest consistency", False, str(e)); return rows
    m, sch = pipe.manifest, pipe.schema
    add("variant declared", m.get("variant") in ("strict_U", "deployment_P"), str(m.get("variant")))
    add("1,567 unique feature names", len(sch.feature_names) == 1567 and len(set(sch.feature_names)) == 1567, f"n={len(sch.feature_names)}")
    if sch.groups:
        got = {k: len(v) for k, v in sch.groups.items()}
        add("feature groups 77/275/1084/131", got == EXPECTED_GROUPS, str(got))
    else:
        add("feature groups present", False, "missing (re-run notebook cell 15 before exporting)", warn=True)
    add("25 known families, LabelEncoder order", list(m["family_names"]) == EXPECTED_FAMILIES, f"n={len(m['family_names'])}")
    add("Stage-1 cutoff == 0.5", float(m["stage1_threshold"]) == 0.5, str(m["stage1_threshold"]))
    add("rule == 'SoftVote conf' and stage-2 == LGBM", (m["rejection_rule"], m["stage2_model"]) == ("SoftVote conf", "LGBM"),
        f"{m['rejection_rule']} / {m['stage2_model']}")
    add("threshold == 0.7163312272682193 (full precision)", m.get("rejection_threshold_repr") == EXPECTED_THRESHOLD_REPR,
        str(m.get("rejection_threshold_repr")))
    try:
        g = verify_golden(pipe, art); add("golden cases reproduce notebook outputs", True, f"{g['cases']} cases")
    except Exception as e:
        add("golden cases reproduce notebook outputs", False, str(e))
    s1 = m["stage1_detector"]
    if m.get("variant") == "strict_U":
        r = m.get("strict_reproduction") or {}
        add("strict pipeline reproduces notebook cell 24 exactly", r.get("label_mismatches") == 0 and (r.get("max_abs_prob_diff") or 1) <= 1e-9,
            f"n={r.get('n_rows')}, max|dp|={r.get('max_abs_prob_diff')}")
        add("strict pipeline counts == report Table VIII", bool(r.get("matches_report")), json.dumps(r.get("diffs")) if r.get("diffs") else "all 9 counts equal")
        add("Stage-1 detector is RF fit on dev_U, evaluated as deployed", s1.get("model") == "RF" and s1.get("evaluated_as_deployed") is True, str(s1.get("model")))
    else:
        add("deployment_P: detector evaluated as deployed", False,
            "NO: refit on all rows; reference metrics are experiment P (FPR 28.46%). Needs explicit sign-off (DEC-001).", warn=True)
    try:
        rm = json.loads((art / "research_metrics.json").read_text())["results"]
        bad = [f"{k}.{mt}: got {round(float(rm[k][mt]), 4)} want {w}" for k, mt, w in EXPECTED_METRICS if round(float(rm[k][mt]), 4) != w]
        add("research_metrics.json == report values", not bad, "; ".join(bad) if bad else f"{len(EXPECTED_METRICS)} metrics equal")
    except Exception as e:
        add("research_metrics.json == report values", False, f"{type(e).__name__}: {e}")
    import importlib
    for lib in ("sklearn", "lightgbm", "xgboost", "joblib", "numpy", "pandas"):
        key = "scikit-learn" if lib == "sklearn" else lib
        want = m.get("libraries", {}).get(key)
        try:
            have = importlib.import_module(lib).__version__
        except Exception:
            have = None
        add(f"library version {key}", want is not None and have == want, f"manifest={want} installed={have}", warn=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("artifact_dir"); ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = run(Path(a.artifact_dir))
    if a.json:
        print(json.dumps([dict(check=n, status=s, detail=d) for n, s, d in rows], indent=1))
    else:
        for n, s, d in rows:
            print(f"[{s}] {n}" + (f"  -- {d}" if d else ""))
        print(f"\n{sum(s=='PASS' for _,s,_ in rows)} pass, {sum(s=='WARN' for _,s,_ in rows)} warn, {sum(s=='FAIL' for _,s,_ in rows)} fail")
    return 1 if any(s == "FAIL" for _, s, _ in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
