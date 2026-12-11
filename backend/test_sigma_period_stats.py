"""Period summary for SIGMA: one class per completed BIDS session.

The document shape is the contract in
docs/superpowers/specs/2026-11-16-sigma-period-stats-design.md.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).parent))

from database import PipelineRun


PERIOD_START = datetime(2026, 11, 1, tzinfo=timezone.utc)
PERIOD_END = datetime(2026, 11, 16, tzinfo=timezone.utc)


def _db(tmp_path):
    engine = sqlalchemy.create_engine(f"sqlite:///{tmp_path / 'stats.db'}")
    PipelineRun.__table__.create(engine)
    return sessionmaker(bind=engine)()


def _run(db, run_id, output, lesion_type, completed_at, status="completed",
         dataset_id=None):
    db.add(PipelineRun(
        run_id=run_id,
        input_path="/in",
        output_path=str(output),
        status=status,
        lesion_type=lesion_type,
        completed_at=completed_at,
        kappa_dataset_id=dataset_id,
    ))
    db.commit()


def _gbm(root: Path, sub: str, ses: str, voxels: int, edema: int = 0):
    path = (
        root / "segmentation" / sub / ses / "anat" / "glioblastoma"
        / f"{sub}_{ses}_t1_volume_report.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "total_tumor": {"voxel_count": voxels},
        "classes": {"2": {"name": "ED (edema)", "voxel_count": edema}},
    }), encoding="utf-8")


def _mapping(root: Path, numbers: dict):
    """bids_organized/dataset_mapping.json — откуда берётся больничный номер.

    Значение None означает пациента без original_id: событие ему построить
    не из чего.
    """
    path = root / "bids_organized" / "dataset_mapping.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "patients": {sub: {"original_id": number}
                     for sub, number in numbers.items()}
    }, ensure_ascii=False), encoding="utf-8")


def _ms(root: Path, sub: str, ses: str, lesion_count: int):
    path = (
        root / "segmentation" / sub / ses / "anat" / "multiple_sclerosis"
        / f"{sub}_{ses}_t1_lesion_stats_report.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lesion_count": lesion_count}), encoding="utf-8")


def _naive(moment: datetime) -> datetime:
    """SQLite returns the column the way the pipeline writes it: naive UTC."""
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


# --- Свод за период -------------------------------------------------------
#
# Свод считается по журналу `sigma_events`, а не по отчётам сегментации
# заново: только так сводная панель и документ, уходящий на платформу,
# показывают одни и те же числа. Разбивка по организациям иначе и
# невозможна — отчёты организацию не знают.


def _event(db, run_folder, description, *, occurred, modality="Mri",
           source="Federal Center of Neurosurgery", identifier="hash"):
    """Положить событие в журнал так, как это делает write_run_events."""
    db.execute(sqlalchemy.text(SIGMA_EVENTS_DDL))
    db.execute(
        sqlalchemy.text(
            "INSERT INTO sigma_events (run_id, event_id, modality, occurred_at,"
            " occurred_utc, source, description, recorded_at) VALUES"
            " (:run, :id, :modality, :at, :utc, :source, :description, :rec)"
        ),
        {"run": run_folder, "id": identifier, "modality": modality,
         "at": occurred + "+00:00", "utc": occurred, "source": source,
         "description": description, "rec": "2026-12-08T00:00:00"},
    )
    db.commit()


SIGMA_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS sigma_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL, event_id TEXT NOT NULL, modality TEXT NOT NULL,
    occurred_at TEXT NOT NULL, occurred_utc TEXT NOT NULL, source TEXT,
    description TEXT NOT NULL, recorded_at TEXT NOT NULL)
"""


def test_a_period_mix_matches_the_document(tmp_path):
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-05T10:00:00")
    _event(db, "run-a", "normal", occurred="2026-11-05T10:00:00", identifier="h2")
    _event(db, "run-b", "multiple sclerosis", occurred="2026-11-07T10:00:00")

    documents = build_period_stats(db, PERIOD_START, PERIOD_END)

    assert len(documents) == 1
    doc = documents[0]
    assert doc["modality"] == "Mri"
    assert doc["studies_total"] == 3
    assert doc["detected_total"] == 2
    assert doc["by_class"] == {
        "normal": 1, "glioblastoma": 1, "multiple_sclerosis": 1,
    }
    assert doc["period"] == {
        "start": "2026-11-01T00:00:00Z", "end": "2026-11-16T00:00:00Z",
    }


def test_radiographs_and_scans_become_separate_documents(tmp_path):
    """Один документ не может быть сразу про МРТ и про рентген."""
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-mri", "glioblastoma", occurred="2026-11-05T10:00:00")
    _event(db, "run-cxr", "tuberculosis", occurred="2026-11-06T10:00:00",
           modality="Cr")
    _event(db, "run-cxr", "normal", occurred="2026-11-06T10:00:00",
           modality="Cr", identifier="h2")

    documents = {doc["modality"]: doc
                 for doc in build_period_stats(db, PERIOD_START, PERIOD_END)}

    assert set(documents) == {"Mri", "Cr"}
    assert documents["Cr"]["by_class"] == {"normal": 1, "tuberculosis": 1}
    assert documents["Cr"]["studies_total"] == 2
    # Классы чужой модальности в документ не просачиваются.
    assert "glioblastoma" not in documents["Cr"]["by_class"]
    assert "tuberculosis" not in documents["Mri"]["by_class"]


def test_a_modality_without_studies_gives_no_document(tmp_path):
    """Пустой документ утверждал бы, что рентгенов не было. Мы этого не знаем."""
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-05T10:00:00")

    documents = build_period_stats(db, PERIOD_START, PERIOD_END)

    assert [doc["modality"] for doc in documents] == ["Mri"]


def test_classes_of_the_modality_are_zeroed_not_omitted(tmp_path):
    """Отсутствие ключа читается как «не измеряли», ноль — как «не нашли»."""
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-05T10:00:00")

    doc = build_period_stats(db, PERIOD_START, PERIOD_END)[0]

    assert doc["by_class"] == {
        "normal": 0, "glioblastoma": 1, "multiple_sclerosis": 0,
    }


def test_the_document_splits_by_organization(tmp_path):
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-05T10:00:00",
           source="Federal Center of Neurosurgery")
    _event(db, "run-b", "normal", occurred="2026-11-06T10:00:00",
           source="International Tomography Center", identifier="h2")

    doc = build_period_stats(db, PERIOD_START, PERIOD_END)[0]

    assert doc["by_organization"] == {
        "Federal Center of Neurosurgery": {"glioblastoma": 1},
        "International Tomography Center": {"normal": 1},
    }


def test_processing_time_is_per_study_and_carries_the_limit(tmp_path):
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    # Прогон на 600 с с четырьмя исследованиями — 150 с на исследование.
    _run(db, "r1", tmp_path / "out" / "run-a", "glioblastoma",
         _naive(datetime(2026, 11, 5, 10, 10, tzinfo=timezone.utc)))
    db.query(PipelineRun).filter(PipelineRun.run_id == "r1").update(
        {"started_at": _naive(datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc))})
    db.commit()
    for number in range(4):
        _event(db, "run-a", "normal", occurred="2026-11-05T10:10:00",
               identifier=f"h{number}")

    doc = build_period_stats(db, PERIOD_START, PERIOD_END)[0]

    assert doc["processing"] == {
        "median_seconds": 150, "max_seconds": 150, "limit_seconds": 300,
    }


def test_without_a_matching_run_there_is_no_processing_block(tmp_path):
    """Выдумывать время обработки, которого не измеряли, нельзя."""
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-05T10:00:00")

    assert "processing" not in build_period_stats(db, PERIOD_START, PERIOD_END)[0]


def test_events_outside_the_period_are_absent(tmp_path):
    """Период полуоткрытый: начало входит, конец нет."""
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "normal", occurred="2026-11-01T00:00:00")
    _event(db, "run-b", "glioblastoma", occurred="2026-11-16T00:00:00",
           identifier="h2")
    _event(db, "run-c", "glioblastoma", occurred="2026-10-31T23:59:59",
           identifier="h3")

    doc = build_period_stats(db, PERIOD_START, PERIOD_END)[0]

    assert doc["studies_total"] == 1
    assert doc["by_class"]["normal"] == 1


def test_two_periods_over_a_different_mix_differ(tmp_path):
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-05T10:00:00")
    _event(db, "run-b", "normal", occurred="2026-11-20T10:00:00", identifier="h2")

    first = build_period_stats(db, PERIOD_START, PERIOD_END)[0]
    second = build_period_stats(
        db, datetime(2026, 11, 16, tzinfo=timezone.utc),
        datetime(2026, 12, 1, tzinfo=timezone.utc))[0]

    assert first["by_class"]["glioblastoma"] == 1
    assert second["by_class"]["normal"] == 1
    assert first["period"]["end"] == second["period"]["start"]


def test_an_empty_period_yields_no_documents(tmp_path):
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "normal", occurred="2026-10-01T10:00:00")

    assert build_period_stats(db, PERIOD_START, PERIOD_END) == []


def test_a_database_without_the_journal_is_not_an_error(tmp_path):
    """На машине, где интеграция ещё не разворачивалась, таблицы нет."""
    from sigma_period_stats import build_period_stats

    assert build_period_stats(_db(tmp_path), PERIOD_START, PERIOD_END) == []


def test_an_unknown_description_is_kept_not_dropped(tmp_path):
    """Новый тип поражения появится в данных раньше, чем в словарях."""
    from sigma_period_stats import build_period_stats

    db = _db(tmp_path)
    _event(db, "run-a", "dementia", occurred="2026-11-05T10:00:00")

    doc = build_period_stats(db, PERIOD_START, PERIOD_END)[0]

    assert doc["by_class"]["dementia"] == 1
    assert doc["studies_total"] == 1


def test_a_bound_without_a_zone_is_utc_and_echoed_with_z(tmp_path):
    from sigma_period_stats import build_period_stats, parse_period

    db = _db(tmp_path)
    _event(db, "run-a", "glioblastoma", occurred="2026-11-01T12:00:00")
    start, end = parse_period("2026-11-01T00:00:00", "2026-11-02T00:00:00")

    doc = build_period_stats(db, start, end)[0]

    assert doc["studies_total"] == 1
    assert doc["period"] == {
        "start": "2026-11-01T00:00:00Z",
        "end": "2026-11-02T00:00:00Z",
    }


def test_the_endpoint_returns_the_documents(tmp_path):
    from fastapi.testclient import TestClient

    import app as app_module
    from database import SessionLocal

    db = SessionLocal()
    try:
        _event(db, "sigma-endpoint", "glioblastoma",
               occurred="2026-11-05T10:00:00")
        client = TestClient(app_module.app)
        response = client.get(
            "/api/sigma/period-stats",
            params={"start": "2026-11-01T00:00:00Z", "end": "2026-11-16T00:00:00Z"},
        )
    finally:
        # Тест работает на рабочей базе: свои строки убирает за собой, иначе
        # они попадут в отчётность как настоящие исследования.
        db.execute(sqlalchemy.text(
            "DELETE FROM sigma_events WHERE run_id = 'sigma-endpoint'"))
        db.commit()
        db.close()

    assert response.status_code == 200
    documents = response.json()["documents"]
    assert [doc["modality"] for doc in documents] == ["Mri"]
    assert documents[0]["by_class"]["glioblastoma"] == 1
    assert documents[0]["studies_total"] == 1


@pytest.mark.parametrize(
    "params",
    [
        {"start": "2026-11-01T00:00:00Z", "end": "2026-11-01T00:00:00Z"},
        {"end": "2026-11-16T00:00:00Z"},
        {"start": "not-a-date", "end": "2026-11-16T00:00:00Z"},
    ],
)
def test_a_bad_period_is_400(params):
    from fastapi.testclient import TestClient
    import app as app_module

    response = TestClient(app_module.app).get("/api/sigma/period-stats", params=params)
    assert response.status_code == 400


def test_a_finished_run_writes_one_event_per_study(tmp_path, monkeypatch):
    """Id — солёный хеш больничного номера, а не sub-XXX.

    sub-XXX уникален лишь внутри датасета Kappa, см. sigma_identity.
    """
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    from sigma_identity import event_id
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _gbm(root, "sub-002", "ses-001", voxels=5)
    _gbm(root, "sub-001", "ses-001", voxels=0, edema=10)
    _mapping(root, {"sub-001": "X116441", "sub-002": "P68571"})
    finished = datetime(2026, 11, 16, 9, 40, tzinfo=timezone.utc)

    path, unusable = write_run_events(
        root, "glioblastoma",
        finished_at=finished, kappa_user_name="e.roppert",
    )

    assert path == root / "logs" / "sigma_events.json"
    assert not (root / "logs" / "sigma_period_stats.json").exists()
    assert unusable == []
    events = json.loads(path.read_text(encoding="utf-8"))
    assert events == [
        {
            "Id": event_id("X116441", "test-salt"),
            "modality": "Mri",
            "timestamp": "2026-11-16T16:40:00+07:00",
            "source": "Federal Center of Neurosurgery",
            "description": "normal",
        },
        {
            "Id": event_id("P68571", "test-salt"),
            "modality": "Mri",
            "timestamp": "2026-11-16T16:40:00+07:00",
            "source": "Federal Center of Neurosurgery",
            "description": "glioblastoma",
        },
    ]


def test_the_other_account_is_the_tomography_center(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    from sigma_identity import event_id
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _ms(root, "sub-010", "ses-001", lesion_count=3)
    _mapping(root, {"sub-010": "K7788"})
    finished = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)

    path, _unusable = write_run_events(
        root, "multiple_sclerosis",
        finished_at=finished, kappa_user_name="test_med1",
    )

    events = json.loads(path.read_text(encoding="utf-8"))
    assert events == [{
        "Id": event_id("K7788", "test-salt"),
        "modality": "Mri",
        "timestamp": "2026-11-16T19:00:00+07:00",
        "source": "International Tomography Center",
        "description": "multiple sclerosis",
    }]


def test_session_without_a_hospital_number_is_reported_not_sent(tmp_path, monkeypatch):
    """Без устойчивого идентификатора событие бессмысленно."""
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _gbm(root, "sub-001", "ses-001", voxels=5)
    _mapping(root, {"sub-001": None})

    path, unusable = write_run_events(
        root, "glioblastoma",
        finished_at=datetime(2026, 11, 16, 9, 40, tzinfo=timezone.utc),
        kappa_user_name="e.roppert",
    )

    assert json.loads(path.read_text(encoding="utf-8")) == []
    assert unusable == [{"session": "sub-001_ses-001",
                         "reason": "нет original_id"}]


def test_without_the_salt_nothing_is_written_and_the_reason_says_so(tmp_path,
                                                                    monkeypatch):
    """Хеширование пустой солью дало бы обратимый и молча неверный Id."""
    monkeypatch.delenv("SIGMA_ID_SALT", raising=False)
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _gbm(root, "sub-001", "ses-001", voxels=5)
    _mapping(root, {"sub-001": "X116441"})

    path, unusable = write_run_events(
        root, "glioblastoma",
        finished_at=datetime(2026, 11, 16, 9, 40, tzinfo=timezone.utc),
        kappa_user_name="e.roppert",
    )

    assert json.loads(path.read_text(encoding="utf-8")) == []
    assert len(unusable) == 1
    assert "SIGMA_ID_SALT" in unusable[0]["reason"]


# --- Туберкулёз -----------------------------------------------------------


def _tb(root: Path, sub: str, ses: str, label: str, probability: float = 0.9):
    """Вердикт классификации — там же, где у других типов лежала бы маска."""
    path = (
        root / "segmentation" / sub / ses / "anat" / "tuberculosis"
        / f"{sub}_{ses}_classification.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "label": label, "probability": probability, "threshold": 0.5,
    }), encoding="utf-8")


def test_a_radiograph_event_is_not_labelled_as_an_mri(tmp_path, monkeypatch):
    """Рентген под видом МРТ исказил бы учёт загрузки оборудования."""
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _tb(root, "sub-001", "ses-001", "tuberculosis")
    _mapping(root, {"sub-001": "X116441"})

    path, unusable = write_run_events(
        root, "tuberculosis",
        finished_at=datetime(2026, 11, 16, 9, 40, tzinfo=timezone.utc),
        kappa_user_name="e.roppert",
    )

    assert unusable == []
    events = json.loads(path.read_text(encoding="utf-8"))
    assert [event["modality"] for event in events] == ["Cr"]
    assert [event["description"] for event in events] == ["tuberculosis"]


def test_the_class_comes_from_the_verdict_label(tmp_path, monkeypatch):
    """У рентгенограммы нет маски — выводить класс из объёма не из чего."""
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _tb(root, "sub-001", "ses-001", "normal", probability=0.01)
    _tb(root, "sub-002", "ses-001", "tuberculosis")
    _mapping(root, {"sub-001": "X1", "sub-002": "X2"})

    path, _ = write_run_events(
        root, "tuberculosis",
        finished_at=datetime(2026, 11, 16, 9, 40, tzinfo=timezone.utc),
        kappa_user_name="e.roppert",
    )

    events = json.loads(path.read_text(encoding="utf-8"))
    assert sorted(event["description"] for event in events) == [
        "normal", "tuberculosis",
    ]


def test_an_unknown_verdict_label_omits_the_session(tmp_path, monkeypatch):
    """Записать непонятную метку нормой значило бы занизить выявляемость."""
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    from sigma_period_stats import write_run_events

    root = tmp_path / "out"
    _tb(root, "sub-001", "ses-001", "pneumonia")
    _mapping(root, {"sub-001": "X1"})

    path, _ = write_run_events(
        root, "tuberculosis",
        finished_at=datetime(2026, 11, 16, 9, 40, tzinfo=timezone.utc),
        kappa_user_name="e.roppert",
    )

    assert json.loads(path.read_text(encoding="utf-8")) == []
