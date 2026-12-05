"""Unit/regression tests. The fixture is SYNTHETIC and exists only to exercise code paths
(loader, schema gates, stage logic, exporter round-trip). It says nothing about model quality."""
import io, json, sys, tempfile, unittest
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from threxis_ml import ArtifactError, SchemaError, ThrexisPipeline, read_feature_csv, validate_features, verify_golden
from threxis_ml.export import export
from threxis_ml.runtime import SoftVote, apply_rule, knn_dist, predict_all

RS, NF, NFAM = 42, 20, 4
FAMS = np.array(["Alpha", "Beta", "Gamma", "Delta"])


def pipe(clf):
    return Pipeline([("var", VarianceThreshold(0.0)), ("clf", clf)])


def build_ns(tmp: Path) -> dict:
    rng = np.random.RandomState(RS)
    cols = [f"f{i}" for i in range(NF)]
    rows = []
    for fam in range(NFAM):                       # ransomware families 1..4, each a blob
        c = rng.rand(NF)
        for _ in range(60):
            rows.append((1, fam + 1, np.clip(c + rng.normal(0, .08, NF), 0, 1)))
    for _ in range(120):                           # goodware
        rows.append((0, 0, np.clip(rng.rand(NF) * .4, 0, 1)))
    df = pd.DataFrame([r[2] for r in rows], columns=cols)
    df["f3"] = 0.5                                 # a constant feature, as in the real data
    df.insert(0, "ID", np.arange(len(df))); df["RG"] = [r[0] for r in rows]; df["family"] = [r[1] for r in rows]
    df["fam_name"] = df["family"].map(lambda f: FAMS[f - 1] if f else "Goodware")
    idx = rng.permutation(len(df)); K = df[df.RG == 1]
    k_test, k_fit, k_cal = K.iloc[:40], K.iloc[40:180], K.iloc[180:]
    det = SoftVote({"RF": pipe(RandomForestClassifier(50, random_state=RS)).fit(df[cols], df.RG)}, [0, 1])
    y = pd.Categorical(k_fit.fam_name, categories=sorted(FAMS)).codes
    fam_models = {"RF": pipe(RandomForestClassifier(50, random_state=RS)).fit(k_fit[cols], y),
                  "ET": pipe(ExtraTreesClassifier(50, random_state=RS)).fit(k_fit[cols], y)}
    classes = np.arange(NFAM)
    nn = NearestNeighbors(n_neighbors=3).fit(k_fit[cols].values)
    Pc = predict_all(fam_models, k_cal[cols], classes)
    thr = float(np.quantile(1 - Pc["SoftVote"].max(1), 0.9))
    bundle = {"detector": det, "stage1_threshold": 0.5, "family_models": fam_models, "classes": classes,
              "family_names": np.array(sorted(FAMS)), "stage2_model": "RF", "rejection_rule": "SoftVote conf",
              "rejection_thresholds": {"SoftVote conf": thr}, "nn_reference": nn, "feature_columns": cols}
    res = tmp / "res"; res.mkdir()
    joblib.dump(bundle, res / "ransomware_pipeline.joblib")

    def predict_samples(X, bundle=bundle):        # same logic as notebook cell 27
        X = X[bundle["feature_columns"]]
        p1 = bundle["detector"].predict_proba(X)[:, 1]
        Pm = predict_all(bundle["family_models"], X, bundle["classes"])
        flag = apply_rule(bundle["rejection_rule"], Pm, knn_dist(bundle["nn_reference"], X.values), bundle["rejection_thresholds"])
        fam = bundle["family_names"][Pm[bundle["stage2_model"]].argmax(1)]
        label = np.where(p1 < bundle["stage1_threshold"], "Goodware", np.where(flag, "Unknown / new family", fam))
        return pd.DataFrame({"ransomware_prob": p1, "label": label}, index=X.index)

    return dict(bundle=bundle, feat_cols=cols, df=df, K_test=k_test, test_U=df[df.ID >= 100], RESULTS=str(res), RS=RS,
                THR1=0.5, final={"fixture": True}, resP={"selected": "LGBM"}, resU={"selected": "RF"}, S2_MODEL="RF",
                REJECT_RULE="SoftVote conf", predict_all=predict_all, apply_rule=apply_rule, knn_dist=knn_dist,
                predict_samples=predict_samples, DATA_SHA256="fixture")


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(); cls.tmp = Path(cls._td.name)
        cls.ns = build_ns(cls.tmp)
        cls.art = cls.tmp / "art"
        cls.manifest = export(cls.ns, str(cls.art), n_golden_per_group=6)
        cls.pipe = ThrexisPipeline.load(cls.art)

    @classmethod
    def tearDownClass(cls): cls._td.cleanup()

    def frame(self, n=5):
        return self.ns["df"][self.ns["feat_cols"]].head(n).copy()


class TestArtifacts(Base):
    def test_golden_matches_notebook_functions(self):
        self.assertEqual(verify_golden(self.pipe, self.art)["mismatches"], 0)

    def test_manifest_records_detector_provenance_and_full_precision_threshold(self):
        m = self.manifest
        self.assertFalse(m["stage1_detector"]["evaluated_as_deployed"])
        self.assertEqual(float(m["rejection_threshold_repr"]), self.ns["bundle"]["rejection_thresholds"]["SoftVote conf"])

    def test_missing_artifact(self):
        with self.assertRaises(ArtifactError): ThrexisPipeline.load(self.tmp / "nope")

    def test_tampered_bundle_refused(self):
        import shutil; d = self.tmp / "tamper"; shutil.copytree(self.art, d)
        with open(d / "ransomware_pipeline.joblib", "ab") as f: f.write(b"x")
        with self.assertRaisesRegex(ArtifactError, "checksum"): ThrexisPipeline.load(d)

    def test_schema_order_mismatch_refused(self):
        import shutil; d = self.tmp / "order"; shutil.copytree(self.art, d)
        s = json.loads((d / "feature_schema.json").read_text()); s["feature_names"][0], s["feature_names"][1] = s["feature_names"][1], s["feature_names"][0]
        (d / "feature_schema.json").write_text(json.dumps(s))
        with self.assertRaisesRegex(ArtifactError, "feature order"): ThrexisPipeline.load(d)

    def test_threshold_mismatch_refused(self):
        import shutil; d = self.tmp / "thr"; shutil.copytree(self.art, d)
        m = json.loads((d / "model_manifest.json").read_text()); m["rejection_threshold"] += 1e-6
        (d / "model_manifest.json").write_text(json.dumps(m))
        with self.assertRaisesRegex(ArtifactError, "threshold"): ThrexisPipeline.load(d)


class TestValidation(Base):
    def code(self, df, **kw):
        with self.assertRaises(SchemaError) as c: self.pipe.predict(df, **kw)
        return c.exception.code

    def test_missing_column(self): self.assertEqual(self.code(self.frame().drop(columns=["f5"])), "MISSING_COLUMNS")
    def test_extra_column(self):
        f = self.frame(); f["bogus"] = 1; self.assertEqual(self.code(f), "EXTRA_COLUMNS")
    def test_metadata_columns_allowed_and_reported(self):
        f = self.frame(); f["ID"] = 1; f["filename"] = "a.exe"
        r = self.pipe.predict(f); self.assertEqual(sorted(r["validation"]["dropped_metadata_columns"]), ["ID", "filename"])
    def test_nan(self):
        f = self.frame(); f.iloc[0, 2] = np.nan; self.assertEqual(self.code(f), "NON_FINITE")
    def test_inf(self):
        f = self.frame(); f.iloc[1, 4] = np.inf; self.assertEqual(self.code(f), "NON_FINITE")
    def test_nonnumeric(self):
        f = self.frame().astype(object); f["f1"] = "abc"; self.assertEqual(self.code(f), "NON_NUMERIC")
    def test_duplicate_columns(self):
        f = self.frame(); f = pd.concat([f, f[["f1"]]], axis=1); self.assertEqual(self.code(f), "DUPLICATE_COLUMNS")
    def test_empty(self): self.assertEqual(self.code(self.frame(0)), "EMPTY_INPUT")
    def test_too_many_rows(self): self.assertEqual(self.code(self.frame(10), max_rows=5), "TOO_MANY_ROWS")
    def test_reordered_columns_are_safe_and_reported(self):
        f = self.frame(); a = self.pipe.predict(f)
        g = f[list(reversed(f.columns))]; b = self.pipe.predict(g)
        self.assertTrue(b["validation"]["reordered"]); self.assertFalse(a["validation"]["reordered"])
        self.assertEqual([r["final_label"] for r in a["results"]], [r["final_label"] for r in b["results"]])
    def test_csv_duplicate_header_detected(self):
        with self.assertRaises(SchemaError) as c: read_feature_csv(b"f0,f1,f0\n1,2,3\n", self.pipe.schema)
        self.assertEqual(c.exception.code, "DUPLICATE_COLUMNS")
    def test_csv_binary_rejected(self):
        with self.assertRaises(SchemaError) as c: read_feature_csv(b"MZ\x90\x00\x03\x00", self.pipe.schema)
        self.assertEqual(c.exception.code, "NOT_TEXT")
    def test_csv_roundtrip(self):
        buf = self.frame().to_csv(index=False).encode()
        r = self.pipe.predict(read_feature_csv(buf, self.pipe.schema)); self.assertEqual(len(r["results"]), 5)


class TestStages(Base):
    def test_stage_semantics(self):
        df = self.ns["df"]; X = pd.concat([df[df.RG == 0].head(3), df[df.RG == 1].head(3)])[self.ns["feat_cols"]]
        for r in self.pipe.predict(X)["results"]:
            s1 = r["stage1"]; self.assertEqual(s1["status"], "completed")
            if s1["decision"] == "goodware":
                self.assertEqual((r["stage2"]["status"], r["stage3"]["status"], r["verdict"]), ("skipped", "skipped", "goodware"))
            else:
                self.assertEqual(r["stage2"]["status"], "completed"); self.assertEqual(r["stage3"]["status"], "completed")
                self.assertEqual(r["stage3"]["threshold"], self.ns["bundle"]["rejection_thresholds"]["SoftVote conf"])
                self.assertEqual(r["verdict"], "unknown_family_candidate" if r["stage3"]["rejected_as_unknown"] else "known_family_ransomware")
    def test_novelty_score_definition(self):
        X = self.ns["df"][self.ns["df"].RG == 1][self.ns["feat_cols"]].head(4)
        P = predict_all(self.ns["bundle"]["family_models"], X, self.ns["bundle"]["classes"])["SoftVote"]
        for r, p in zip(self.pipe.predict(X)["results"], P):
            if r["stage3"]["status"] == "completed": self.assertAlmostEqual(r["stage3"]["novelty_score"], 1 - p.max(), places=12)
    def test_stage1_failure_is_reported_not_faked(self):
        class Boom:
            def predict_proba(self, X): raise RuntimeError("x")
        b = dict(self.ns["bundle"]); b["detector"] = Boom()
        p = ThrexisPipeline(b, self.pipe.schema, self.pipe.manifest)
        r = p.predict(self.frame(2))["results"][0]
        self.assertEqual((r["stage1"]["status"], r["verdict"], r["final_label"]), ("failed", "analysis_failed", None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
