"""Tests for export(variant="strict_U"). Synthetic fixture: proves exporter logic only, says nothing about model quality."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_inference import build_ns, pipe, RS
from threxis_ml import ThrexisPipeline, verify_golden
from threxis_ml.export import export, reproduce_strict
from threxis_ml.runtime import SoftVote, apply_rule, knn_dist, predict_all


def add_strict_vars(ns: dict) -> dict:
    """Mimic notebook cell 24 variables: det (dict of fitted models), pipe_test, out."""
    cols, df = ns["feat_cols"], ns["df"]
    dev = df[df.ID < 100]
    det = {"RF": pipe(RandomForestClassifier(30, random_state=RS + 7)).fit(dev[cols], dev.RG)}   # differs from deployment detector
    pipe_test = pd.concat([ns["K_test"], ns["test_U"]])
    b = ns["bundle"]
    p1 = SoftVote(det, np.array([0, 1])).predict_proba(pipe_test[cols])[:, 1]
    Pf = predict_all(b["family_models"], pipe_test[cols], b["classes"])
    flag = apply_rule(b["rejection_rule"], Pf, knn_dist(b["nn_reference"], pipe_test[cols].values), b["rejection_thresholds"])
    fam = b["family_names"][Pf[b["stage2_model"]].argmax(1)]
    out = pipe_test[["ID", "fam_name", "RG", "family"]].copy()
    out["ransomware_prob"] = p1
    out["final"] = np.where(p1 < 0.5, "Goodware", np.where(flag, "Unknown / new family", fam))
    out["group_type"] = np.where(out.RG == 0, "goodware", np.where(out.family <= 3, "known ransomware", "unseen ransomware"))
    ns.update(det=det, SoftVote=SoftVote, BIN=np.array([0, 1]), pipe_test=pipe_test, out=out)
    return ns


class TestStrictExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(); cls.tmp = Path(cls._td.name)
        cls.ns = add_strict_vars(build_ns(cls.tmp))
        cls.art = cls.tmp / "strict"
        cls.m = export(cls.ns, str(cls.art), n_golden_per_group=6, variant="strict_U")
        cls.pipe = ThrexisPipeline.load(cls.art)

    @classmethod
    def tearDownClass(cls): cls._td.cleanup()

    def test_manifest_marks_detector_as_evaluated_as_deployed(self):
        d = self.m["stage1_detector"]
        self.assertEqual((self.m["variant"], self.m["bundle_file"]), ("strict_U", "ransomware_pipeline_strict.joblib"))
        self.assertTrue(d["evaluated_as_deployed"]); self.assertEqual(d["reference_metrics_key"], "binary_strict_U")

    def test_loads_and_golden_round_trip(self):
        self.assertEqual(verify_golden(self.pipe, self.art)["mismatches"], 0)
        g = json.loads((self.art / "golden_expected.json").read_text()); self.assertEqual(g["variant"], "strict_U")

    def test_reproduction_is_exact_and_report_diffs_are_reported_not_hidden(self):
        r = self.m["strict_reproduction"]
        self.assertEqual(r["label_mismatches"], 0); self.assertLessEqual(r["max_abs_prob_diff"], 1e-9)
        self.assertFalse(r["matches_report"])            # synthetic data cannot match the report's counts
        self.assertTrue(r["diffs"])

    def test_strict_detector_is_really_swapped_in(self):
        deploy = build_ns(Path(tempfile.mkdtemp()))["bundle"]["detector"]
        X = self.ns["df"][self.ns["feat_cols"]]
        self.assertFalse(np.allclose(deploy.predict_proba(X)[:, 1], self.pipe.b["detector"].predict_proba(X)[:, 1]))

    def test_tampered_notebook_output_is_caught(self):
        ns = dict(self.ns); out = ns["out"].copy(); i = out.index[0]
        out.loc[i, "final"] = "Zeppelin-not-real"; ns["out"] = out
        with self.assertRaisesRegex(RuntimeError, "does NOT reproduce"):
            reproduce_strict(ns, self.pipe.b)

    def test_missing_notebook_variable_fails_clearly(self):
        ns = {k: v for k, v in self.ns.items() if k != "det"}
        with self.assertRaisesRegex(RuntimeError, "missing"):
            export(ns, str(self.tmp / "x"), variant="strict_U")

    def test_default_variant_unchanged_and_bad_variant_rejected(self):
        ns = build_ns(Path(tempfile.mkdtemp()))
        m = export(ns, str(self.tmp / "dflt"), n_golden_per_group=3)
        self.assertEqual((m["variant"], m["bundle_file"], m["stage1_detector"]["evaluated_as_deployed"]),
                         ("deployment_P", "ransomware_pipeline.joblib", False))
        with self.assertRaises(ValueError): export(ns, str(self.tmp / "y"), variant="nope")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestValidateScript(unittest.TestCase):
    """The validator must NOT rubber-stamp synthetic artifacts."""
    def test_fixture_artifacts_fail_real_invariants(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import validate_artifacts as v
        with tempfile.TemporaryDirectory() as td:
            ns = add_strict_vars(build_ns(Path(td))); art = Path(td) / "a"
            export(ns, str(art), n_golden_per_group=3, variant="strict_U")
            rows = {n: s for n, s, _ in v.run(art)}
            self.assertEqual(rows["load: checksum + schema + manifest consistency"], "PASS")
            self.assertEqual(rows["golden cases reproduce notebook outputs"], "PASS")
            for must_fail in ("1,567 unique feature names", "25 known families, LabelEncoder order",
                              "threshold == 0.7163312272682193 (full precision)", "strict pipeline counts == report Table VIII",
                              "research_metrics.json == report values"):
                self.assertEqual(rows[must_fail], "FAIL", must_fail)
            self.assertEqual(v.main([str(art)]), 1)
