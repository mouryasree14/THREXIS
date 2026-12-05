# ARCHITECTURE.md — proposed (greenfield; no repo supplied)

```
Browser (Next.js/TS, Tailwind, shadcn/ui, Recharts; R3F only on landing)
   │  HTTPS, typed API client, bearer/cookie auth
   ▼
FastAPI (routers → services → repositories)  ── PostgreSQL (SQLAlchemy + Alembic)
   │  routers: auth analyses detection classification files dashboard families incidents models reports settings audit
   │  security: RBAC deps, rate limits, upload validation, audit writer
   ├── threxis_ml  (THIS PACKAGE, implemented)  ← artifacts/threxis_v1/{bundle, manifest, schema, golden}
   └── file store (outside web root, random names, 0600), reports store
```

Data flow (feature CSV): upload → size/type/signature gate → `read_feature_csv` → `validate_features` (schema fs-1) →
`ThrexisPipeline.predict` → persist analysis + per-stage results + model_id/schema_version (one transaction) → API response.
Stage outputs are explicit: `completed | skipped | unsupported | failed | not_run`. Verdicts: `goodware`,
`known_family_ransomware`, `unknown_family_candidate`, `analysis_failed`.

Folder structure: `ml/threxis_ml` (done), `ml/tests` (done), `backend/app/{routers,services,repos,models,schemas,security}`,
`frontend/src/{app,components,lib/api}`, `artifacts/`, `docker/`, docs at root.

Boundaries: research metrics (`research_metrics.json`, static, labelled by experiment) are served by `/api/models`; live metrics
come only from persisted analyses (`/api/dashboard`). They are never merged. Raw EXE endpoint: not built (blocked).

Assumptions to confirm: PostgreSQL via Docker; JWT bearer; PDF via ReportLab; Alembic migrations.
Risks: unevaluated deployed detector (audit §2.1); high goodware FPR with P-detector; pickle trust; precomputed-feature-only input.
