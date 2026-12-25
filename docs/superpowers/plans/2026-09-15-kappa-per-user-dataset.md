# Per-User Kappa Dataset Mapping Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scope Kappa dataset selection to the authenticated Kappa user, so each user writes to their own dataset (a new user gets one auto-created) instead of hitting another user's dataset with a 403.

**Architecture:** Add `user_id` to the dataset-mapping key (`{user_id}:{lesion_type}:{prep}` + `:current`) in `configs/kappa_datasets.yaml`; thread `user_id` through the mapping accessors, the uploader, and the lesion-types endpoint (resolved from `kappa_session_id` via `kappa_auth.get_session`); the frontend sends its stored session id; existing datasets 249/158 are migrated to their owner (user 26).

**Tech Stack:** Python 3.12, PyYAML, FastAPI, pytest (backend tests live at `backend/test_*.py`), React + axios (frontend).

**Spec:** `docs/superpowers/specs/2026-09-15-kappa-per-user-dataset-design.md`

## Global Constraints

- Mapping key scheme: `{user_id}:{lesion_type}:{preprocessing_id}` and `{user_id}:{lesion_type}:current`. Verbatim, colon-separated (YAML already uses colon-in-key form).
- `user_id` may be `None` (no/expired session): every accessor must return `None`/empty gracefully, never raise.
- Owner of existing datasets: **249 (glioblastoma) and 158 (multiple_sclerosis) belong to user_id 26**.
- Backend tests are plain `backend/test_*.py` (NOT under `tests/`, so not gitignored). Run from the backend dir: `cd backend && python -m pytest <file> -v`.
- `kappa_auth.get_session(session_id)` returns `{"kappa_token", "user_id", "user_type_id"}` or `None`.
- Do not change Kappa auth, the upload/entity format, or dedup logic.

---

### Task 1: User-scope the dataset-mapping accessors

**Files:**
- Modify: `backend/kappa_dataset_mapping.py` (`get_dataset_id`, `set_dataset_id`, `get_lesion_types`)
- Create: `backend/test_kappa_dataset_mapping.py`
- Modify: `backend/test_preprocessing_version.py` (`test_dataset_mapping`, ~lines 146-177)

**Interfaces:**
- Produces:
  - `get_dataset_id(user_id: Optional[int], lesion_type: str, preprocessing_id: str) -> Optional[int]`
  - `set_dataset_id(user_id: Optional[int], lesion_type: str, preprocessing_id: str, dataset_id: int) -> None`
  - `get_lesion_types(user_id: Optional[int]) -> List[Dict[str, Any]]`

- [ ] **Step 1: Write the failing test** — `backend/test_kappa_dataset_mapping.py`

```python
import importlib
import pytest


@pytest.fixture
def mapping(tmp_path, monkeypatch):
    import kappa_dataset_mapping as m
    monkeypatch.setattr(m, "MAPPING_FILE", tmp_path / "kappa_datasets.yaml")
    return m


def test_set_then_get_exact_and_current(mapping):
    mapping.set_dataset_id(26, "glioblastoma", "3a183dc7", 249)
    assert mapping.get_dataset_id(26, "glioblastoma", "3a183dc7") == 249
    # any other prep for the same user falls back to :current
    assert mapping.get_dataset_id(26, "glioblastoma", "whatever") == 249


def test_users_are_isolated(mapping):
    mapping.set_dataset_id(26, "glioblastoma", "3a183dc7", 249)
    # a different user has no mapping yet -> miss (triggers create upstream)
    assert mapping.get_dataset_id(52, "glioblastoma", "3a183dc7") is None
    assert mapping.get_dataset_id(52, "glioblastoma", "current") is None


def test_missing_user_id_returns_none(mapping):
    mapping.set_dataset_id(26, "glioblastoma", "3a183dc7", 249)
    assert mapping.get_dataset_id(None, "glioblastoma", "3a183dc7") is None


def test_get_lesion_types_attaches_per_user_dataset_id(mapping):
    mapping.set_dataset_id(26, "glioblastoma", "3a183dc7", 249)
    # seed the lesion_types list the file normally carries
    data = mapping._load_mapping()
    data["lesion_types"] = [{"id": "glioblastoma", "name": "Глиобластома"},
                            {"id": "multiple_sclerosis", "name": "РС"}]
    mapping._save_mapping(data)

    for lt in mapping.get_lesion_types(26):
        if lt["id"] == "glioblastoma":
            assert lt["dataset_id"] == 249
        else:
            assert lt["dataset_id"] is None
    # a fresh user sees no datasets yet
    assert all(lt["dataset_id"] is None for lt in mapping.get_lesion_types(52))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest test_kappa_dataset_mapping.py -v`
Expected: FAIL — `get_dataset_id`/`set_dataset_id` still take `(lesion_type, preprocessing_id[, dataset_id])`, so calls with a leading `user_id` raise `TypeError`.

- [ ] **Step 3: Rewrite the three accessors in `backend/kappa_dataset_mapping.py`**

Replace `get_lesion_types`, `get_dataset_id`, and `set_dataset_id` (lines 32-86) with:

```python
def get_lesion_types(user_id: Optional[int]) -> List[Dict[str, Any]]:
    """Список типов поражений с dataset_id, привязанным к текущему пользователю."""
    data = _load_mapping()
    types = data.get("lesion_types", [])
    enriched = []
    for lt in types:
        item = dict(lt)
        item["dataset_id"] = get_dataset_id(user_id, lt["id"], "current")
        enriched.append(item)
    return enriched


def get_dataset_id(
    user_id: Optional[int], lesion_type: str, preprocessing_id: str
) -> Optional[int]:
    """
    dataset_id для (user_id, lesion_type, preprocessing_id).
    Сначала точное совпадение, затем ключ 'current' — всё в рамках user_id.
    Нет user_id (нет сессии) → None, чтобы вызывающий создал новый датасет.
    """
    if user_id is None:
        return None
    data = _load_mapping()
    datasets = data.get("datasets", {})

    exact_key = f"{user_id}:{lesion_type}:{preprocessing_id}"
    if exact_key in datasets:
        return datasets[exact_key]

    current_key = f"{user_id}:{lesion_type}:current"
    if current_key in datasets:
        return datasets[current_key]

    return None


def set_dataset_id(
    user_id: Optional[int], lesion_type: str, preprocessing_id: str, dataset_id: int
) -> None:
    """Сохранить dataset_id для (user_id, lesion_type, preprocessing_id) + 'current'."""
    if user_id is None:
        logger.warning(
            "set_dataset_id called without user_id (lesion=%s) — not stored",
            lesion_type,
        )
        return
    data = _load_mapping()
    if "datasets" not in data:
        data["datasets"] = {}

    key = f"{user_id}:{lesion_type}:{preprocessing_id}"
    data["datasets"][key] = dataset_id
    current_key = f"{user_id}:{lesion_type}:current"
    data["datasets"][current_key] = dataset_id

    _save_mapping(data)
    logger.info(
        "Dataset mapping updated: %s → %d (also set as current)", key, dataset_id,
    )
```

- [ ] **Step 4: Update the stale `test_dataset_mapping` in `backend/test_preprocessing_version.py`**

Replace the body (lines 146-177) with the user-scoped, hermetic version:

```python
def test_dataset_mapping():
    """Маппинг (user_id + lesion_type + preprocessing_id) → dataset_id."""
    from kappa_dataset_mapping import (
        get_dataset_id,
        set_dataset_id,
        get_lesion_types,
        MAPPING_FILE,
    )

    # smoke: does not crash for a user with no datasets
    get_lesion_types(user_id=1)

    original = MAPPING_FILE.read_text() if MAPPING_FILE.exists() else None
    try:
        set_dataset_id(1, "glioblastoma", "abc12345", 999)
        assert get_dataset_id(1, "glioblastoma", "abc12345") == 999
        assert get_dataset_id(1, "glioblastoma", "other") == 999   # :current fallback
        assert get_dataset_id(2, "glioblastoma", "abc12345") is None  # user isolation
        print("OK: user-scoped mapping round-trips")
    finally:
        if original is not None:
            MAPPING_FILE.write_text(original)
        elif MAPPING_FILE.exists():
            MAPPING_FILE.unlink()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd backend && python -m pytest test_kappa_dataset_mapping.py test_preprocessing_version.py::test_dataset_mapping -v`
Expected: PASS (4 new + 1 updated).

- [ ] **Step 6: Commit**

```bash
git add backend/kappa_dataset_mapping.py backend/test_kappa_dataset_mapping.py backend/test_preprocessing_version.py
git commit -m "feat(kappa): user-scope dataset mapping keys (user_id:lesion:prep)"
```

---

### Task 2: Thread user_id through the uploader

**Files:**
- Modify: `backend/kappa_uploader.py` (`_resolve_dataset_id`, the two call sites ~lines 134, 170)
- Create: `backend/test_kappa_uploader_resolve.py`

**Interfaces:**
- Consumes: `get_dataset_id(user_id, lesion_type, prep)`, `set_dataset_id(user_id, lesion_type, prep, id)` (Task 1); `self.user_id` (already set in `__init__`, line 47).

- [ ] **Step 1: Write the failing test** — `backend/test_kappa_uploader_resolve.py`

```python
import asyncio
from pathlib import Path

import kappa_uploader


def _make_uploader():
    cfg = str(Path(__file__).resolve().parents[1] / "configs" / "preprocessing_config.yaml")
    return kappa_uploader.KappaUploader(
        run_id="r1",
        output_path="/tmp",
        token="tok",
        user_id=52,
        user_type_id=4,
        lesion_type="glioblastoma",
        preprocessing_config_path=cfg,
    )


def test_resolve_passes_user_id_to_get_dataset_id(monkeypatch):
    seen = {}

    def fake_get(user_id, lesion_type, prep):
        seen["args"] = (user_id, lesion_type, prep)
        return 777  # hit -> no network, returns immediately

    monkeypatch.setattr(kappa_uploader, "get_dataset_id", fake_get)

    up = _make_uploader()
    result = asyncio.run(up._resolve_dataset_id())

    assert result == 777
    assert seen["args"][0] == 52                 # current user_id
    assert seen["args"][1] == "glioblastoma"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest test_kappa_uploader_resolve.py -v`
Expected: FAIL — `_resolve_dataset_id` still calls `get_dataset_id(self.lesion_type, self.preprocessing_id)` (2 args), so `fake_get` gets `lesion_type` as its `user_id` and the `seen["args"][0] == 52` assertion fails (or an arg-count error surfaces).

- [ ] **Step 3: Update the two call sites in `backend/kappa_uploader.py`**

Line ~134:
```python
        dataset_id = get_dataset_id(self.user_id, self.lesion_type, self.preprocessing_id)
```
Line ~170:
```python
            set_dataset_id(self.user_id, self.lesion_type, self.preprocessing_id, new_id)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd backend && python -m pytest test_kappa_uploader_resolve.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/kappa_uploader.py backend/test_kappa_uploader_resolve.py
git commit -m "feat(kappa): uploader resolves dataset per user_id"
```

---

### Task 3: Resolve the user in the lesion-types endpoint

**Files:**
- Modify: `backend/app.py` (`get_lesion_types_endpoint`, ~lines 1608-1611)
- Create: `backend/test_lesion_types_endpoint.py`

**Interfaces:**
- Consumes: `get_lesion_types(user_id)` (Task 1); `kappa_auth.get_session(session_id) -> {"user_id", ...} | None`.
- Produces: `GET /api/kappa/lesion-types?kappa_session_id=<id>` returning lesion types with per-user `dataset_id` (or `dataset_id=None` when the session is missing/unknown).

- [ ] **Step 1: Write the failing test** — `backend/test_lesion_types_endpoint.py`

```python
import asyncio

import app as backend_app


def test_endpoint_resolves_user_from_session(monkeypatch):
    calls = {}
    monkeypatch.setattr(backend_app, "get_session",
                        lambda sid: {"user_id": 52, "user_type_id": 4, "kappa_token": "t"}
                        if sid == "sess-52" else None)
    monkeypatch.setattr(backend_app, "get_lesion_types",
                        lambda user_id: calls.setdefault("uid", user_id) or [])

    asyncio.run(backend_app.get_lesion_types_endpoint(kappa_session_id="sess-52"))
    assert calls["uid"] == 52


def test_endpoint_without_session_uses_none(monkeypatch):
    calls = {}
    monkeypatch.setattr(backend_app, "get_session", lambda sid: None)
    monkeypatch.setattr(backend_app, "get_lesion_types",
                        lambda user_id: calls.setdefault("uid", user_id) or [])

    asyncio.run(backend_app.get_lesion_types_endpoint(kappa_session_id=None))
    assert calls["uid"] is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd backend && python -m pytest test_lesion_types_endpoint.py -v`
Expected: FAIL — the endpoint takes no `kappa_session_id` and calls `get_lesion_types()` with no args, and `get_session` is not imported into `app`'s namespace (AttributeError on monkeypatch or TypeError on call).

- [ ] **Step 3: Rewrite the endpoint in `backend/app.py`**

Replace lines 1605-1611 with:

```python
from kappa_dataset_mapping import get_lesion_types
from kappa_auth import get_session


@app.get("/api/kappa/lesion-types")
async def get_lesion_types_endpoint(kappa_session_id: Optional[str] = None):
    """Типы поражений с dataset_id, привязанными к текущему пользователю Каппы."""
    user_id = None
    if kappa_session_id:
        session = get_session(kappa_session_id)
        if session:
            user_id = session["user_id"]
    return get_lesion_types(user_id)
```

(`Optional` is already imported in app.py; if a lint check says otherwise, add `from typing import Optional`.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cd backend && python -m pytest test_lesion_types_endpoint.py -v`
Expected: PASS (both cases).

- [ ] **Step 5: Commit**

```bash
git add backend/app.py backend/test_lesion_types_endpoint.py
git commit -m "feat(kappa): lesion-types endpoint resolves user via kappa_session_id"
```

---

### Task 4: Frontend sends the session id with the lesion-types request

**Files:**
- Modify: `frontend/src/services/api.js` (`getLesionTypes`, ~lines 143-145)

**Interfaces:**
- Consumes: the backend endpoint's `kappa_session_id` query param (Task 3). Session id is stored at `localStorage.getItem('kappa_session_id')` (same as `startPipeline`, line 21).

- [ ] **Step 1: Update `getLesionTypes` in `frontend/src/services/api.js`**

Replace:
```javascript
export const getLesionTypes = async () => {
  const response = await apiClient.get('/kappa/lesion-types');
  return response.data;
};
```
with:
```javascript
export const getLesionTypes = async () => {
  const kappaSessionId = localStorage.getItem('kappa_session_id');
  const response = await apiClient.get('/kappa/lesion-types', {
    params: { kappa_session_id: kappaSessionId },
  });
  return response.data;
};
```

Callers (`ValidationPanel.jsx:130`, `PipelineForm.jsx`) call `getLesionTypes()` with no args — unchanged.

- [ ] **Step 2: Verify the change**

Run: `grep -n "kappa_session_id" frontend/src/services/api.js`
Expected: the new `params: { kappa_session_id: kappaSessionId }` line appears in `getLesionTypes` (in addition to the existing one in `startPipeline`).

Manual (optional, if the frontend toolchain is available): `cd frontend && npm run build` completes without errors.

- [ ] **Step 3: Commit**

```bash
git add frontend/src/services/api.js
git commit -m "feat(kappa): send kappa_session_id with lesion-types request"
```

---

### Task 5: Migrate existing dataset mappings to their owner (user 26)

**Files:**
- Modify: `configs/kappa_datasets.yaml` (the `datasets:` block)

**Interfaces:**
- Consumes: user-scoped `get_dataset_id(user_id, lesion_type, prep)` (Task 1).

- [ ] **Step 1: Rewrite the `datasets:` keys**

Current:
```yaml
datasets:
  glioblastoma:current: 249
  multiple_sclerosis:1e2b93ad: 158
  multiple_sclerosis:current: 158
```
Replace with (owner = user 26; add the exact glioblastoma prep 3a183dc7 seen in the patient_registry):
```yaml
datasets:
  26:glioblastoma:current: 249
  26:glioblastoma:3a183dc7: 249
  26:multiple_sclerosis:current: 158
  26:multiple_sclerosis:1e2b93ad: 158
```
Leave `lesion_types:` unchanged.

- [ ] **Step 2: Verify the migrated file resolves correctly**

Run:
```bash
cd backend && python -c "
from kappa_dataset_mapping import get_dataset_id
assert get_dataset_id(26,'glioblastoma','3a183dc7')==249
assert get_dataset_id(26,'glioblastoma','anything')==249   # :current fallback
assert get_dataset_id(26,'multiple_sclerosis','1099b9cd')==158
assert get_dataset_id(52,'glioblastoma','3a183dc7') is None  # new user isolated
print('migration OK')
"
```
Expected: `migration OK`.

- [ ] **Step 3: Commit**

```bash
git add configs/kappa_datasets.yaml
git commit -m "chore(kappa): migrate existing dataset mappings to owner user 26"
```

---

## Post-implementation verification (manual, on barguzin)

Re-run the failing case as the new user (session for `user_id=52`, `test_med1`):
- The uploader logs `Creating new dataset: lesion=glioblastoma, prep=…` (not "Using existing dataset: id=249"), a new dataset id is stored under `52:glioblastoma:…` in `configs/kappa_datasets.yaml`, and the upload succeeds (no 403).
- A run as user 26 still resolves 249/158 and uploads there.
- The lesion-type dropdown, logged in as user 52, shows `dataset_id: null` until the first upload.
