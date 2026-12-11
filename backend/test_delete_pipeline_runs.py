"""Удаление записей истории: что уходит, что остаётся, что не отдаётся.

Главное здесь — не само удаление, а то, что НЕ удаляется. В схеме нет ни
одной декларации FOREIGN KEY, только индексы, поэтому SQLite не каскадирует
и не запретит: наивный DELETE молча оставит висящие ссылки. Строка
`patient_registry` несёт `kappa_entity_id` — единственное, что не даёт залить
то же исследование в Kappa повторно (KI-084), и её потеря стоила бы дубля
пациента.
"""
import database as db_mod
from database import SessionLocal, create_pipeline_run, delete_pipeline_runs
from registry_models import PatientRegistry
from database import StageExecution

PREFIX = "test_delete_history_"


def _cleanup(*run_ids, registry_ids=()):
    db = SessionLocal()
    try:
        for rid in run_ids:
            run = db_mod.get_pipeline_run(db, rid)
            if run:
                db.delete(run)
            db.query(StageExecution).filter(
                StageExecution.run_id == rid).delete()
        for key in registry_ids:
            db.query(PatientRegistry).filter(
                PatientRegistry.study_hash == key).delete()
        db.commit()
    finally:
        db.close()


def _make(db, suffix, status="completed", **over):
    """Прогон с заданным статусом.

    `create_pipeline_run` статус не принимает и ставит `pending`, а он входит
    в список «идёт прямо сейчас» — поэтому по умолчанию доводим до
    завершённого, иначе каждый тест упирался бы в отказ.
    """
    run = create_pipeline_run(
        db, input_path="/in", output_path="/out",
        run_id=PREFIX + suffix, **over)
    run.status = status
    db.commit()
    return run


def test_deleting_a_run_takes_its_stage_rows_with_it():
    rid = PREFIX + "stages"
    db = SessionLocal()
    try:
        _make(db, "stages")
        assert db.query(StageExecution).filter(
            StageExecution.run_id == rid).count() == 7

        result = delete_pipeline_runs(db, [rid])

        assert result["deleted"] == [rid]
        assert db_mod.get_pipeline_run(db, rid) is None
        assert db.query(StageExecution).filter(
            StageExecution.run_id == rid).count() == 0
    finally:
        db.close()
        _cleanup(rid)


def test_registry_row_survives_with_the_pointer_cleared():
    """Строка реестра остаётся: в ней связь с Kappa и защита от дубля."""
    rid = PREFIX + "registry"
    study = PREFIX + "hash"
    db = SessionLocal()
    try:
        _make(db, "registry")
        db.add(PatientRegistry(
            study_hash=study, original_patient_id="P-1", bids_id="sub-900",
            kappa_entity_id="entity-900", pipeline_run_id=rid))
        db.commit()

        delete_pipeline_runs(db, [rid])

        row = db.query(PatientRegistry).filter(
            PatientRegistry.study_hash == study).one()
        assert row.kappa_entity_id == "entity-900"
        assert row.pipeline_run_id is None
    finally:
        db.close()
        _cleanup(rid, registry_ids=[study])


def test_child_run_stops_pointing_at_a_deleted_parent():
    parent, child = PREFIX + "parent", PREFIX + "child"
    db = SessionLocal()
    try:
        _make(db, "parent")
        _make(db, "child", parent_run_id=parent)

        delete_pipeline_runs(db, [parent])

        assert db_mod.get_pipeline_run(db, parent) is None
        assert db_mod.get_pipeline_run(db, child).parent_run_id is None
    finally:
        db.close()
        _cleanup(parent, child)


def test_a_run_in_flight_is_refused():
    """Процесс ещё пишет в эту строку — это невозможность, не суждение."""
    rid = PREFIX + "running"
    db = SessionLocal()
    try:
        _make(db, "running", status="running")

        result = delete_pipeline_runs(db, [rid])

        assert result["deleted"] == []
        assert result["refused"] == [{"run_id": rid, "reason": "running"}]
        assert db_mod.get_pipeline_run(db, rid) is not None
    finally:
        db.close()
        _cleanup(rid)


def test_an_undelivered_run_is_deleted_anyway():
    """Решение владельца 30.11.2026: статус виден в строке, выбор осознанный."""
    rid = PREFIX + "undelivered"
    db = SessionLocal()
    try:
        _make(db, "undelivered", status="completed",
              kappa_upload_status="needs_attention")

        result = delete_pipeline_runs(db, [rid])

        assert result["deleted"] == [rid]
        assert db_mod.get_pipeline_run(db, rid) is None
    finally:
        db.close()
        _cleanup(rid)


def test_unknown_run_is_reported_not_silently_ignored():
    result = delete_pipeline_runs(SessionLocal(), [PREFIX + "nope"])
    assert result["deleted"] == []
    assert result["refused"] == [{"run_id": PREFIX + "nope",
                                  "reason": "not_found"}]


def test_a_mixed_batch_reports_each_run_separately():
    good, busy = PREFIX + "mixed_ok", PREFIX + "mixed_busy"
    db = SessionLocal()
    try:
        _make(db, "mixed_ok", status="completed")
        _make(db, "mixed_busy", status="pending")

        result = delete_pipeline_runs(db, [good, busy])

        assert result["deleted"] == [good]
        assert result["refused"] == [{"run_id": busy, "reason": "pending"}]
    finally:
        db.close()
        _cleanup(good, busy)
