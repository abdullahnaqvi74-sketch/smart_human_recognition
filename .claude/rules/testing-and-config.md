---
paths:
  - "smart-human-recognition/tests/**"
  - "smart-human-recognition/config/**"
  - "smart-human-recognition/shr/config.py"
  - "smart-human-recognition/pyproject.toml"
  - "smart-human-recognition/requirements*.txt"
---

# Tests and configuration rules

## Tests
- Use the fixtures in `tests/conftest.py`: `settings` (temp SQLite DB, a fresh Fernet key through env
  vars, and `snapshot_dir` in tmp),
  `services`, `admin_id`, `rng` (seeded). Never point a test at `data/`, `models/` or the real `.env`.
- No camera, network, GPU or real model weights. Write small fakes (see `FakeTracker`, `FakeEmbedder`,
  `FakePose`, `FakeActivity` in `tests/test_pipeline.py`) and inject them through constructor keywords.
- Drive time explicitly (`now=1000.0 + i * 0.1`). No `sleep`, no wall-clock assertions.
- Settings objects are mutable in tests. Change the fixture's copy (e.g. `settings.alerts.object_min_seconds = 0`)
  instead of editing `settings.yaml`.
- One behaviour per test, named `test_<what>_<expected>`. Keep the suite fast: currently it runs in seconds.
- Never delete, skip or loosen an existing safeguard test (consent, thresholds, confirmations, roles, audit)
  to make a change pass.

## Configuration
- `settings.yaml` and `shr/config.py` must stay in sync. Each section model uses `extra="forbid"`, so a key
  in one and not the other is an error. Use the same default value in both, and add a short comment in the YAML.
  Exception: `zones` defaults to `[]` in code, while the YAML ships two example zones.
- Validate ranges with `Field(ge=..., gt=...)` and cross-field rules with `model_validator(mode="after")`.
- Secrets and machine-specific values come from `.env` (`SHR_TEMPLATE_KEY`, `SHR_DATABASE_URL`, `SHR_CONFIG`)
  and are documented in `.env.example` with placeholder values only.
- Dependencies: runtime ones go in `requirements.txt` with a `>=` floor. New lines also get a short
  comment on why; some existing basics such as numpy and pandas have none.
  dev tools go in `requirements-dev.txt`. `pyproject.toml` keeps `dependencies = []`. Optional heavy deps
  (torch, pymysql) stay out of `requirements.txt` and are imported lazily.
- Ruff settings live in `pyproject.toml` (line length 100, target py310, rules E F I B UP).
