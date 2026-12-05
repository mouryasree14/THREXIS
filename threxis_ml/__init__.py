"""THREXIS ML inference package (Phase 2).

Deterministic, schema-validated wrapper around the frozen three-stage research pipeline
(ransomware_mendeley_v3 notebook). It never trains, never substitutes models, and refuses to
run when the artifact bundle, manifest, schema or checksum do not agree.
"""
from .schema import FeatureSchema, SchemaError, validate_features, read_feature_csv
from .inference import ThrexisPipeline, ArtifactError, verify_golden

__all__ = ["FeatureSchema", "SchemaError", "validate_features", "read_feature_csv",
           "ThrexisPipeline", "ArtifactError", "verify_golden"]
__version__ = "0.1.0"
