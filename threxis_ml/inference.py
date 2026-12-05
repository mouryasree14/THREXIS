"""Stage 1 / Stage 2 / Stage 3 inference over the frozen bundle. See ML_INFERENCE_CONTRACT.md."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from .runtime import apply_rule, knn_dist, notebook_namespace, predict_all
from .schema import FeatureSchema, SchemaError, validate_features

UNKNOWN_LABEL = "Unknown / new family"
GOODWARE_LABEL = "Goodware"
# stage status vocabulary: completed | skipped | unsupported | failed | not_run


class ArtifactError(RuntimeError):
    """Artifact missing, unreadable, tampered with, or inconsistent with its manifest/schema."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ThrexisPipeline:
    def __init__(self, bundle: dict, schema: FeatureSchema, manifest: dict):
        self.b, self.schema, self.manifest = bundle, schema, manifest

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifact_dir: str | Path) -> "ThrexisPipeline":
        d = Path(artifact_dir)
        try:
            manifest = json.loads((d / "model_manifest.json").read_text(encoding="utf-8"))
            schema = FeatureSchema.load(d / "feature_schema.json")
        except FileNotFoundError as e:
            raise ArtifactError(f"required artifact missing: {Path(e.filename).name}") from e
        except (json.JSONDecodeError, SchemaError, KeyError) as e:
            raise ArtifactError("manifest or schema is unreadable/corrupt") from e
        bundle_path = d / manifest["bundle_file"]
        if not bundle_path.is_file():
            raise ArtifactError(f"model bundle missing: {bundle_path.name}")
        digest = _sha256(bundle_path)
        if digest != manifest["bundle_sha256"]:  # pickle is code execution: never load an unverified file
            raise ArtifactError("bundle checksum does not match manifest; refusing to load")
        try:
            with notebook_namespace():
                bundle = joblib.load(bundle_path)
        except Exception as e:
            raise ArtifactError(f"bundle failed to load: {type(e).__name__}") from e
        cls._check_consistency(bundle, schema, manifest)
        return cls(bundle, schema, manifest)

    @staticmethod
    def _check_consistency(b: dict, schema: FeatureSchema, m: dict) -> None:
        need = ("detector", "stage1_threshold", "family_models", "classes", "family_names", "stage2_model",
                "rejection_rule", "rejection_thresholds", "nn_reference", "feature_columns")
        miss = [k for k in need if k not in b]
        if miss:
            raise ArtifactError(f"bundle missing keys: {miss}")
        if list(b["feature_columns"]) != list(schema.feature_names):
            raise ArtifactError("bundle feature order differs from feature_schema.json")
        if list(b["family_names"]) != list(m["family_names"]):
            raise ArtifactError("family class order differs from manifest")
        if float(b["stage1_threshold"]) != float(m["stage1_threshold"]):
            raise ArtifactError("stage-1 threshold differs from manifest")
        if b["rejection_rule"] != m["rejection_rule"] or b["stage2_model"] != m["stage2_model"]:
            raise ArtifactError("rejection rule / stage-2 model differ from manifest")
        thr = b["rejection_thresholds"][b["rejection_rule"]]
        if not isinstance(thr, tuple) and float(thr) != float(m["rejection_threshold"]):
            raise ArtifactError("rejection threshold differs from manifest (full precision required)")

    # ------------------------------------------------------------------ identity
    @property
    def identity(self) -> dict:
        m = self.manifest
        return {"model_id": m["model_id"], "feature_schema_version": self.schema.version,
                "bundle_sha256": m["bundle_sha256"], "stage1_detector": m["stage1_detector"],
                "stage2_model": m["stage2_model"], "rejection_rule": m["rejection_rule"]}

    # ------------------------------------------------------------------ prediction
    def validate(self, df: pd.DataFrame, **kw) -> tuple[pd.DataFrame, dict]:
        return validate_features(df, self.schema, **kw)

    def predict(self, df: pd.DataFrame, **kw) -> dict[str, Any]:
        """Validate then run all stages. Raises SchemaError on invalid input (never partially predicts)."""
        X, report = self.validate(df, **kw)
        return {"model": self.identity, "validation": report, "results": self._run(X)}

    def _run(self, X: pd.DataFrame) -> list[dict]:
        b = self.b
        thr1 = float(b["stage1_threshold"])
        n = len(X)
        out: list[dict] = [{"index": i} for i in range(n)]
        # ---- Stage 1
        try:
            p1 = b["detector"].predict_proba(X)[:, 1]
        except Exception as e:
            for r in out:
                r["stage1"] = {"status": "failed", "error": type(e).__name__}
                r["stage2"] = {"status": "not_run"}; r["stage3"] = {"status": "not_run"}
                r["final_label"] = None; r["verdict"] = "analysis_failed"
            return out
        pos = np.flatnonzero(p1 >= thr1)
        for i, r in enumerate(out):
            r["stage1"] = {"status": "completed", "ransomware_probability": float(p1[i]), "threshold": thr1,
                           "decision": "ransomware" if p1[i] >= thr1 else "goodware"}
        # ---- Stage 2 + 3 only for stage-1 positives
        fam_idx = np.full(n, -1)
        flag = np.zeros(n, dtype=bool)
        s2: dict[int, dict] = {}; s3: dict[int, dict] = {}
        if len(pos):
            try:
                Xp = X.iloc[pos]
                Pm = predict_all(b["family_models"], Xp, b["classes"])
                top = Pm[b["stage2_model"]]
                rule = b["rejection_rule"]
                dist = knn_dist(b["nn_reference"], Xp.values)
                fl = apply_rule(rule, Pm, dist, b["rejection_thresholds"])
                for k, i in enumerate(pos):
                    order = np.argsort(top[k])[::-1][:3]
                    s2[i] = {"status": "completed", "model": b["stage2_model"],
                             "family": str(b["family_names"][top[k].argmax()]),
                             "probability": float(top[k].max()),
                             "top3": [{"family": str(b["family_names"][j]), "probability": float(top[k][j])} for j in order]}
                    fam_idx[i] = int(top[k].argmax()); flag[i] = bool(fl[k])
                    if rule.endswith(" conf"):
                        m = rule.replace(" conf", "")
                        s3[i] = {"status": "completed", "rule": rule, "score_definition": f"1 - max class probability ({m})",
                                 "novelty_score": float(1 - Pm[m][k].max()),
                                 "threshold": float(b["rejection_thresholds"][rule]), "rejected_as_unknown": bool(fl[k])}
                    elif rule == "kNN dist":
                        s3[i] = {"status": "completed", "rule": rule, "score_definition": "mean distance to 3 nearest fitted samples",
                                 "novelty_score": float(dist[k]), "threshold": float(b["rejection_thresholds"][rule]),
                                 "rejected_as_unknown": bool(fl[k])}
                    else:  # combined rule: decision available, single score not defined
                        s3[i] = {"status": "unsupported", "rule": rule, "reason": "combined rule has no single novelty score",
                                 "rejected_as_unknown": bool(fl[k])}
            except Exception as e:
                for i in pos:
                    s2[i] = {"status": "failed", "error": type(e).__name__}
                    s3[i] = {"status": "not_run"}
        for i, r in enumerate(out):
            if i in s2:
                r["stage2"], r["stage3"] = s2[i], s3[i]
                if s2[i]["status"] == "failed":
                    r["final_label"], r["verdict"] = None, "analysis_failed"
                elif flag[i]:
                    r["final_label"], r["verdict"] = UNKNOWN_LABEL, "unknown_family_candidate"
                else:
                    r["final_label"], r["verdict"] = s2[i]["family"], "known_family_ransomware"
            else:
                r["stage2"] = {"status": "skipped", "reason": "stage 1 decided goodware"}
                r["stage3"] = {"status": "skipped", "reason": "stage 1 decided goodware"}
                r["final_label"], r["verdict"] = GOODWARE_LABEL, "goodware"
        return out


def verify_golden(pipe: ThrexisPipeline, artifact_dir: str | Path, atol: float = 1e-9) -> dict:
    """Re-run the notebook-generated golden cases through the package. Returns a summary; raises on mismatch."""
    d = Path(artifact_dir)
    inp = pd.read_csv(d / "golden_inputs.csv")
    exp = json.loads((d / "golden_expected.json").read_text(encoding="utf-8"))
    res = pipe.predict(inp)["results"]
    if len(res) != len(exp["cases"]):
        raise ArtifactError("golden case count mismatch")
    bad = []
    for r, e in zip(res, exp["cases"]):
        ok = r["final_label"] == e["label"] and abs(r["stage1"]["ransomware_probability"] - e["ransomware_prob"]) <= atol
        if "family_pred" in e and r["stage2"]["status"] == "completed":
            ok = ok and r["stage2"]["family"] == e["family_pred"]
            ok = ok and abs(r["stage3"].get("novelty_score", e["novelty_score"]) - e["novelty_score"]) <= atol
        if not ok:
            bad.append(e["id"])
    if bad:
        raise ArtifactError(f"golden mismatch for cases {bad}")
    return {"cases": len(res), "mismatches": 0}
