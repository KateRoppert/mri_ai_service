"""A tuberculosis run must not touch Kappa, even when the operator is logged in.

Kappa refuses an entity with no mask labels, and resolve_or_create would
otherwise create a tuberculosis dataset on start. The run numbers locally
and is born with a terminal upload status so the delivery worker and the
history badge never chase it.
"""
import sys
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

import database as db_mod
import numbering
from app import app
from database import PipelineRun, SessionLocal
from registry_models import KappaSession

client = TestClient(app)


def _start(lesion_type, kappa_session_id, input_path, output_path):
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "use_default_output": False,
        "lesion_type": lesion_type,
        "kappa_session_id": kappa_session_id,
    }


def _dirs(tmp_path, name):
    src = tmp_path / name / "in"
    src.mkdir(parents=True)
    (src / "scan.dcm").write_bytes(b"dicom")
    out = tmp_path / name / "out"
    out.mkdir()
    return src, out


@pytest.fixture
def live_session():
    db = SessionLocal()
    record = KappaSession(
        session_id="live-session",
        kappa_token="token",
        user_id=26,
        user_type_id=1,
        user_name="tester",
        token_expiry=None,
    )
    db.merge(record)
    db.commit()
    try:
        yield "live-session"
    finally:
        row = db.query(KappaSession).filter(
            KappaSession.session_id == "live-session").first()
        if row:
            db.delete(row)
            db.commit()
        db.close()


@pytest.fixture
def quiet_pipeline(monkeypatch):
    """Start must record the run without launching orchestrator or the monitor."""
    async def _noop(*args, **kwargs):
        return None

    monkeypatch.setattr("app.run_pipeline_background", _noop)
    monkeypatch.setattr("app.pipeline_monitor.start_monitoring", _noop)

    async def _no_floor(*args, **kwargs):
        return None

    monkeypatch.setattr(numbering, "dataset_floor", _no_floor)


def _forget(run_id):
    db = SessionLocal()
    try:
        run = db_mod.get_pipeline_run(db, run_id)
        if run:
            db.delete(run)
            db.commit()
    finally:
        db.close()


def test_tuberculosis_never_calls_kappa(monkeypatch, live_session, quiet_pipeline, tmp_path):
    called = []

    async def _resolve(*args, **kwargs):
        called.append(1)
        return 337

    # scope_for_run calls the name imported into numbering, not the resolver
    # module attribute. Patching only the module would stay silent while
    # Kappa was still contacted.
    monkeypatch.setattr(numbering, "resolve_or_create", _resolve)
    src, out = _dirs(tmp_path, "tb")
    body = client.post("/api/pipeline/start", json=_start(
        "tuberculosis", live_session, src, out)).json()
    try:
        assert called == []
        assert body["numbering_scope"] == "local:tuberculosis"
    finally:
        if body.get("run_id"):
            _forget(body["run_id"])


def test_tuberculosis_upload_status_is_terminal(live_session, quiet_pipeline, tmp_path):
    src, out = _dirs(tmp_path, "tb-status")
    body = client.post("/api/pipeline/start", json=_start(
        "tuberculosis", live_session, src, out)).json()
    db = SessionLocal()
    try:
        run = db.get(PipelineRun, body["run_id"])
        assert run.kappa_upload_status == "not_applicable"
        assert run.kappa_dataset_id is None
    finally:
        db.close()
        _forget(body["run_id"])


def test_glioblastoma_still_resolves_its_dataset(
    monkeypatch, live_session, quiet_pipeline, tmp_path,
):
    called = []

    async def _resolve(*args, **kwargs):
        called.append(1)
        return 337

    monkeypatch.setattr(numbering, "resolve_or_create", _resolve)
    src, out = _dirs(tmp_path, "gbm")
    body = client.post("/api/pipeline/start", json=_start(
        "glioblastoma", live_session, src, out)).json()
    try:
        assert called == [1]
    finally:
        if body.get("run_id"):
            _forget(body["run_id"])


def test_delivery_summary_ignores_a_tuberculosis_run(
    live_session, quiet_pipeline, tmp_path,
):
    before = client.get("/api/kappa/delivery/summary").json()
    src, out = _dirs(tmp_path, "tb-summary")
    body = client.post("/api/pipeline/start", json=_start(
        "tuberculosis", live_session, src, out)).json()
    db = SessionLocal()
    try:
        run = db.get(PipelineRun, body["run_id"])
        run.status = "completed"
        db.commit()
        after = client.get("/api/kappa/delivery/summary").json()
        assert after == before
    finally:
        db.close()
        _forget(body["run_id"])


def test_lesion_types_give_tuberculosis_no_dataset(tmp_path, monkeypatch, live_session):
    import kappa_dataset_mapping as mapping

    path = tmp_path / "kappa_datasets.yaml"
    path.write_text(yaml.dump({
        "lesion_types": [
            {"id": "glioblastoma", "name": "Глиобластома"},
            {"id": "tuberculosis", "name": "Туберкулёз"},
        ],
        "datasets": {"26:glioblastoma:current": 337},
    }), encoding="utf-8")
    monkeypatch.setattr(mapping, "MAPPING_FILE", path)

    types = {
        item["id"]: item
        for item in client.get(
            "/api/kappa/lesion-types",
            params={"kappa_session_id": live_session},
        ).json()
    }
    assert types["tuberculosis"]["dataset_id"] is None
    assert types["glioblastoma"]["dataset_id"] is not None
