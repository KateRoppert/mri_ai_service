"""Эндпоинт сквозных треков очагов РС.

Маски не читаются: `build_tracks` подменяется. Проверяется то, что принадлежит
эндпоинту, — разрешение сессий, защита по со-регистрации, два ключа конфига и
сборка расхождения.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient

from app import app, pipeline_manager

client = TestClient(app)

URL = "/api/longitudinal/sub-001/tracks?lesion_type=multiple_sclerosis"


def _record(bids_id, scan_date, run_id):
    return {"bids_id": bids_id, "scan_date": scan_date,
            "pipeline_run_id": run_id, "lesion_type": "multiple_sclerosis"}


def _run(output_path="/fake/output"):
    return SimpleNamespace(output_path=output_path)


def _two_records():
    return [_record("sub-001_ses-001", "2026-01-10", "run-1"),
            _record("sub-001_ses-002", "2026-06-10", "run-2")]


def _three_records():
    return _two_records() + [_record("sub-001_ses-003", "2026-11-10", "run-3")]


def _tracks(sessions, *events):
    """Подставной ответ build_tracks_over_segments."""
    return {
        "sessions": sessions,
        "tracks": [{
            "track_id": "sub-001_L0001",
            "points": [{"session_id": s, "component_id": 1,
                        "volume_mm3": 100.0, "event": e}
                       for s, e in zip(sessions, events)],
            "needs_visual_check": False,
            "overall_trend": "stable",
        }],
    }


def _config(enabled=True, comparison_mode=True):
    return {"enabled": enabled, "comparison_mode": comparison_mode,
            "min_lesion_volume_mm3": 5.0,
            "match": {"centroid_threshold_mm": 3.0, "surface_threshold_mm": 2.0,
                      "centroid_warning_mm": 5.0, "surface_warning_mm": 3.0,
                      "volume_change_warning_ratio": 3.0,
                      "relative_change_threshold": 0.25,
                      "absolute_change_threshold_mm3": 3.0}}


def _patches(records, *, config=None, coreg=0.95, tracks=None, diff=None):
    """Общая обвязка: реестр, прогоны, пути, со-регистрация, оба метода."""
    diff = diff if diff is not None else {
        "new_count": 0, "growing_count": 0, "stable_count": 1,
        "resolved_count": 0, "lesions": [{"label": 1, "status": "stable"}]}
    return [
        patch("app.find_by_patient_id", return_value=records),
        patch("app.get_pipeline_run", return_value=_run()),
        patch.object(pipeline_manager, "get_segmask_label_path",
                     return_value=Path("/fake/labels.nii.gz")),
        patch.object(pipeline_manager, "get_preprocessed_reference_path",
                     return_value=Path("/fake/t1.nii.gz")),
        patch("app.coregistration_dice", return_value=coreg),
        patch("app.load_tracking_config", return_value=config or _config()),
        patch("app.cached_build_tracks",
              return_value=tracks or _tracks(["ses-001", "ses-002"],
                                             "new", "stable")),
        patch("app.cached_compare_labeled_masks", return_value=diff),
    ]


def _get(records, **kwargs):
    stack = _patches(records, **kwargs)
    for p in stack:
        p.start()
    try:
        return client.get(URL)
    finally:
        for p in stack:
            p.stop()


# -------------------------------------------------------------- отсутствие

def test_a_patient_without_sessions_returns_404():
    with patch("app.find_by_patient_id", return_value=[]), \
         patch("app.find_by_bids_id", return_value=[]), \
         patch("app.find_by_bids_subject", return_value=[]), \
         patch("app.load_tracking_config", return_value=_config()):
        assert client.get(URL).status_code == 404


def test_a_patient_with_one_session_returns_404():
    """Сравнивать не с чем — 404, как и у попарного дифа."""
    records = [_record("sub-001_ses-001", "2026-01-10", "run-1")]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch("app.load_tracking_config", return_value=_config()):
        assert client.get(URL).status_code == 404


def test_a_patient_without_label_masks_returns_404():
    """Этап 08 не отработал — треков нет, и молчать об этом нельзя."""
    with patch("app.find_by_patient_id", return_value=_two_records()), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_segmask_label_path",
                      return_value=None), \
         patch("app.load_tracking_config", return_value=_config()):
        assert client.get(URL).status_code == 404


# ------------------------------------------------------------- два ключа

def test_the_endpoint_is_absent_when_tracking_is_disabled():
    """Откат без правки кода: ключ enabled выключает функциональность целиком."""
    response = _get(_two_records(), config=_config(enabled=False))

    assert response.status_code == 404


def test_divergence_is_absent_when_comparison_mode_is_off():
    """Второй ключ независим: сравнение выключается, вкладка остаётся.

    «Закончить сравнение» и «откатиться к старому методу» — разные события, и
    одно не должно тянуть другое.
    """
    response = _get(_two_records(), config=_config(comparison_mode=False))

    assert response.status_code == 200
    body = response.json()
    assert body["comparison_mode"] is False
    assert body["divergence"] == []
    assert body["tracks"]


def test_divergence_is_computed_when_comparison_mode_is_on():
    response = _get(_two_records())
    body = response.json()

    assert body["comparison_mode"] is True
    assert len(body["divergence"]) == 1
    assert body["divergence"][0]["from_session_id"] == "ses-001"
    assert body["divergence"][0]["to_session_id"] == "ses-002"


# ------------------------------------------------- защита по со-регистрации

def test_a_pair_failing_the_coregistration_guard_is_excluded():
    """Review Focus 1.

    Защита живёт только в старом пути. Не продублировав её, новая вкладка
    показала бы цифры там, где старая показывает предупреждение, — то есть
    выдала бы рассогласование сессий за активность очагов.
    """
    seen = {}

    def _fake_tracks(patient_id, segments, cache_dir, **kwargs):
        seen["segments"] = [[s for s, _ in seg] for seg in segments]
        # Адаптер на отрезках из одной сессии треков не даёт — это его
        # проверенное поведение (test_a_segment_too_short_to_compare...).
        return {"sessions": ["ses-001", "ses-002"], "tracks": []}

    stack = _patches(_two_records(), coreg=0.42)
    stack = [p for p in stack if "cached_build_tracks" not in str(p)]
    stack.append(patch("app.cached_build_tracks", side_effect=_fake_tracks))
    for p in stack:
        p.start()
    try:
        response = client.get(URL)
    finally:
        for p in stack:
            p.stop()

    assert response.status_code == 200
    body = response.json()
    assert body["unreliable_pairs"] == ["ses-001→ses-002"]
    # Единственная пара забракована — обе сессии в своих отрезках, сопоставлять
    # через недоверенную границу нечего.
    assert seen["segments"] == [["ses-001"], ["ses-002"]]
    assert body["tracks"] == []


def test_an_unreliable_pair_cuts_the_history_into_segments():
    """Трек не должен перешагивать границу, которой мы не доверяем.

    Из трёх сессий вторая пара забракована, значит отрезков два, и
    build_tracks вызывается с обоими — а не с одной сплошной историей.
    """
    seen = {}

    def _fake_tracks(patient_id, segments, cache_dir, **kwargs):
        seen["segments"] = [[s for s, _ in seg] for seg in segments]
        return {"sessions": ["ses-001", "ses-002", "ses-003"], "tracks": []}

    with patch("app.find_by_patient_id", return_value=_three_records()), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_segmask_label_path",
                      return_value=Path("/fake/labels.nii.gz")), \
         patch.object(pipeline_manager, "get_preprocessed_reference_path",
                      return_value=Path("/fake/t1.nii.gz")), \
         patch("app.coregistration_dice", side_effect=[0.95, 0.40]), \
         patch("app.load_tracking_config", return_value=_config()), \
         patch("app.cached_build_tracks", side_effect=_fake_tracks), \
         patch("app.cached_compare_labeled_masks",
               return_value={"new_count": 0, "growing_count": 0,
                             "stable_count": 0, "resolved_count": 0,
                             "lesions": []}):
        response = client.get(URL)

    assert response.status_code == 200
    assert seen["segments"] == [["ses-001", "ses-002"], ["ses-003"]]
    assert response.json()["unreliable_pairs"] == ["ses-002→ses-003"]


def test_an_unassessable_pair_is_not_treated_as_unreliable():
    """Dice = None означает «оценить нечем» (нет файла), а не «плохо».

    Приняв это за брак, мы разорвали бы историю у всех, у кого нет
    предобработанной опорной серии, — то есть выключили бы вкладку молча.
    """
    response = _get(_two_records(), coreg=None)

    assert response.json()["unreliable_pairs"] == []
    assert response.json()["tracks"]


# --------------------------------------------------------------- содержимое

def test_the_response_carries_tracks_with_their_events():
    body = _get(_two_records()).json()

    assert body["patient_id"] == "sub-001"
    assert body["sessions"] == ["ses-001", "ses-002"]
    track = body["tracks"][0]
    assert track["track_id"] == "sub-001_L0001"
    assert [p["event"] for p in track["points"]] == ["new", "stable"]
    assert track["overall_trend"] == "stable"


def test_a_shrinking_lesion_shows_up_as_a_new_category_not_a_conflict():
    """Сквозная проверка: регресс доходит до ответа как уточнение.

    Старый метод называет тот же очаг стабильным, потому что категории
    «уменьшается» у него нет.
    """
    body = _get(
        _two_records(),
        tracks=_tracks(["ses-001", "ses-002"], "new", "shrinking"),
        diff={"new_count": 0, "growing_count": 0, "stable_count": 1,
              "resolved_count": 0,
              "lesions": [{"label": 1, "status": "stable"}]},
    ).json()

    divergence = body["divergence"][0]
    assert divergence["new_category_count"] == 1
    assert divergence["conflict_count"] == 0
    assert divergence["new_categories"][0]["new_event"] == "shrinking"
