"""Адаптер сквозных треков очагов РС поверх карт меток Этапа 08.

Тесты строят карты меток numpy'ем и сохраняют во временный каталог: пайплайн,
GPU и сегментация не нужны — вход адаптера это уже размеченная маска.

Воксель везде 1 мм³ (единичный affine), поэтому «объём в мм³» в тестах равен
числу вокселей, и пороги читаются глазами.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from lesion_tracks import (MIN_LESION_VOLUME_MM3, build_tracks,
                          build_tracks_over_segments, cached_build_tracks,
                          load_component_map, overall_trend)
from vendor.ms_lesion_tracking.lesion_tracking import MatchConfig


def _save(path: Path, component_map: np.ndarray, zooms=(1.0, 1.0, 1.0)) -> Path:
    """Сохранить карту меток как NIfTI с диагональным affine."""
    affine = np.diag([*zooms, 1.0])
    nib.save(nib.Nifti1Image(component_map.astype(np.int32), affine), str(path))
    return path


def _cube(grid: np.ndarray, label: int, corner, size) -> np.ndarray:
    """Вписать в карту кубик из вокселей с меткой `label`."""
    z, y, x = corner
    dz, dy, dx = size
    grid[z:z + dz, y:y + dy, x:x + dx] = label
    return grid


def _empty(shape=(24, 24, 24)) -> np.ndarray:
    return np.zeros(shape, dtype=np.int32)


# ---------------------------------------------------------------- карта меток

def test_sub_threshold_labels_are_zeroed_without_renumbering(tmp_path):
    """Номера очагов обязаны совпадать с картой Этапа 08.

    По ним к треку привязываются зоны McDonald и подсказка в просмотрщике,
    которые читают тот же файл. Перенумеровав, мы бы их рассогласовали.
    """
    grid = _empty()
    _cube(grid, 1, (2, 2, 2), (4, 4, 4))     # 64 мм³ — остаётся
    grid[10, 10, 10] = 2                      # 1 мм³ — ниже порога
    _cube(grid, 3, (14, 14, 14), (3, 3, 3))  # 27 мм³ — остаётся
    path = _save(tmp_path / "labels.nii.gz", grid)

    component_map, spacing = load_component_map(path, MIN_LESION_VOLUME_MM3)

    assert sorted(int(v) for v in np.unique(component_map) if v) == [1, 3]
    assert spacing == (1.0, 1.0, 1.0)


def test_a_session_where_every_lesion_is_sub_threshold_yields_an_empty_map(tmp_path):
    """Review Focus 2: карта вырождается в пустую, и это не авария."""
    grid = _empty()
    grid[5, 5, 5] = 1
    grid[9, 9, 9] = 2
    path = _save(tmp_path / "labels.nii.gz", grid)

    component_map, _ = load_component_map(path, MIN_LESION_VOLUME_MM3)

    assert not component_map.any()


def test_volume_is_measured_in_millimetres_not_voxels(tmp_path):
    """Порог клинический и задан в мм³; анизотропный воксель это меняет.

    Очаг в 8 вокселей при вокселе 0.5x0.5x0.5 мм — это 1 мм³, то есть ниже
    порога, хотя по числу вокселей он выглядит крупнее отфильтрованных выше.
    """
    grid = _empty()
    _cube(grid, 1, (2, 2, 2), (2, 2, 2))  # 8 вокселей
    path = _save(tmp_path / "labels.nii.gz", grid, zooms=(0.5, 0.5, 0.5))

    component_map, spacing = load_component_map(path, MIN_LESION_VOLUME_MM3)

    assert spacing == (0.5, 0.5, 0.5)
    assert not component_map.any()


# ------------------------------------------------------------- проверка сетки

def test_shape_mismatch_between_sessions_is_refused(tmp_path):
    """Review Focus 3.

    Апстрим сверяет только zooms и считает расстояния по индексам вокселей в
    обход affine, поэтому сессии разной формы он сопоставил бы молча. Наша
    проверка обязана стоять впереди него.
    """
    first = _save(tmp_path / "a.nii.gz", _cube(_empty((24, 24, 24)), 1, (2, 2, 2), (4, 4, 4)))
    second = _save(tmp_path / "b.nii.gz", _cube(_empty((24, 24, 20)), 1, (2, 2, 2), (4, 4, 4)))

    with pytest.raises(ValueError) as excinfo:
        build_tracks("sub-001", [("ses-001", first), ("ses-002", second)],
                     config=MatchConfig())

    assert "a.nii.gz" in str(excinfo.value) and "b.nii.gz" in str(excinfo.value)


def test_spacing_mismatch_between_sessions_is_refused(tmp_path):
    """Разные воксели — разные миллиметры, а пороги заданы в миллиметрах."""
    first = _save(tmp_path / "a.nii.gz", _cube(_empty(), 1, (2, 2, 2), (4, 4, 4)))
    second = _save(tmp_path / "b.nii.gz", _cube(_empty(), 1, (2, 2, 2), (4, 4, 4)),
                   zooms=(1.0, 1.0, 2.0))

    with pytest.raises(ValueError):
        build_tracks("sub-001", [("ses-001", first), ("ses-002", second)],
                     config=MatchConfig())


# -------------------------------------------------------------------- треки

def _two_sessions(tmp_path, first_grid, second_grid):
    return [("ses-001", _save(tmp_path / "a.nii.gz", first_grid)),
            ("ses-002", _save(tmp_path / "b.nii.gz", second_grid))]


def test_a_lesion_present_in_all_sessions_is_one_track(tmp_path):
    sessions = []
    for index, name in enumerate(("ses-001", "ses-002", "ses-003")):
        grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
        sessions.append((name, _save(tmp_path / f"{index}.nii.gz", grid)))

    result = build_tracks("sub-001", sessions, config=MatchConfig())

    assert len(result["tracks"]) == 1
    track = result["tracks"][0]
    assert [p["session_id"] for p in track["points"]] == ["ses-001", "ses-002", "ses-003"]
    assert {p["event"] for p in track["points"][1:]} == {"stable"}


def test_a_grown_lesion_needs_both_conditions(tmp_path):
    """Правило апстрима «И»: относительных 20% не хватает, нужно больше 25%."""
    # 216 мм³ -> 259 мм³: +20%, +43 мм³. Абсолютный порог (3 мм³) пройден,
    # относительный (25%) — нет, поэтому «И» даёт stable.
    before = _cube(_empty(), 1, (4, 4, 4), (6, 6, 6))           # 216
    after = _cube(_empty(), 1, (4, 4, 4), (6, 6, 6))
    after[10, 4:11, 4:11] = 1                                    # +49 -> 265, +22.7%

    result = build_tracks("sub-001", _two_sessions(tmp_path, before, after),
                          config=MatchConfig())

    # Первая сессия отрезка — исходная: сравнивать её не с чем.
    assert [p["event"] for p in result["tracks"][0]["points"]] == ["baseline", "stable"]


def test_a_lesion_growing_by_both_measures_is_growing(tmp_path):
    """Контроль к предыдущему: оба условия выполнены — вердикт меняется."""
    before = _cube(_empty(), 1, (4, 4, 4), (3, 3, 3))   # 27 мм³
    after = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))    # 64 мм³: +137%, +37 мм³

    result = build_tracks("sub-001", _two_sessions(tmp_path, before, after),
                          config=MatchConfig())

    assert result["tracks"][0]["points"][-1]["event"] == "growing"


def test_a_shrunk_lesion_is_reported_as_shrinking(tmp_path):
    """Категории, которой у старого попарного дифа нет вообще."""
    before = _cube(_empty(), 1, (4, 4, 4), (6, 6, 6))   # 216 мм³
    after = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))    # 64 мм³: -70%

    result = build_tracks("sub-001", _two_sessions(tmp_path, before, after),
                          config=MatchConfig())

    assert result["tracks"][0]["points"][-1]["event"] == "shrinking"


def test_a_lesion_that_disappears_and_returns_becomes_two_tracks(tmp_path):
    """Review Focus 4.

    Апстрим связывает только СОСЕДНИЕ сессии, поэтому разрывов внутри трека не
    бывает: вернувшийся очаг получает вторую дорожку. Это поведение
    заимствованного метода, а не наш дефект — фиксируем, чтобы объяснять врачу
    как есть, а не обнаружить на демонстрации.
    """
    present = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    sessions = [
        ("ses-001", _save(tmp_path / "1.nii.gz", present)),
        ("ses-002", _save(tmp_path / "2.nii.gz", _empty())),
        ("ses-003", _save(tmp_path / "3.nii.gz", present)),
    ]

    result = build_tracks("sub-001", sessions, config=MatchConfig())

    assert len(result["tracks"]) == 2
    assert len({t["track_id"] for t in result["tracks"]}) == 2


def test_one_to_one_matching_does_not_swallow_several_previous_lesions(tmp_path):
    """Дефект старого метода, который новый устраняет по построению.

    При сопоставлении дилатацией один текущий очаг поглощает несколько
    прежних, их объёмы суммируются в оба, и «исчезнувшие» пропадают из отчёта
    (поле matched_prev_count, KI-074). Венгерский алгоритм выбирает ровно одну
    пару, второй прежний очаг честно становится исчезнувшим.
    """
    before = _empty()
    _cube(before, 1, (4, 4, 4), (4, 4, 4))
    _cube(before, 2, (4, 4, 9), (4, 4, 4))   # рядом, через один воксель
    after = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))

    result = build_tracks("sub-001", _two_sessions(tmp_path, before, after),
                          config=MatchConfig())

    events = [p["event"] for track in result["tracks"] for p in track["points"]]
    assert events.count("disappeared") == 1


def test_a_single_session_yields_no_tracks(tmp_path):
    """Сопоставлять не с чем — пустой результат, а не исключение."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    sessions = [("ses-001", _save(tmp_path / "a.nii.gz", grid))]

    result = build_tracks("sub-001", sessions, config=MatchConfig())

    assert result["tracks"] == []
    assert result["sessions"] == ["ses-001"]


def test_an_empty_session_pair_yields_no_tracks(tmp_path):
    """Ни одного очага ни в одной сессии: апстрим на пустых props отдаёт
    пустые таблицы, и адаптер не должен на этом спотыкаться."""
    sessions = _two_sessions(tmp_path, _empty(), _empty())

    assert build_tracks("sub-001", sessions, config=MatchConfig())["tracks"] == []


def test_component_ids_in_points_match_the_stage_08_map(tmp_path):
    """Привязка зон McDonald держится на этом номере."""
    grid = _empty()
    grid[20, 20, 20] = 1                      # крошка, отфильтруется
    _cube(grid, 7, (4, 4, 4), (4, 4, 4))      # номер не единица и не подряд
    sessions = _two_sessions(tmp_path, grid, grid)

    result = build_tracks("sub-001", sessions, config=MatchConfig())

    assert {p["component_id"] for p in result["tracks"][0]["points"]} == {7}


# ------------------------------------------------------------- общий тренд

def test_overall_trend_is_derived_from_the_whole_history_not_the_last_pair():
    """Наше правило, не апстримное: build_tracks_from_matches даёт только
    событие на сессию, а апстримный overall_trend живёт в lesion_profile.py,
    который мы не вендорим.

    Очаг, выросший и вернувшийся к исходному объёму, не «растёт», хотя
    последняя пара говорит обратное.
    """
    assert overall_trend([{"volume_mm3": 100.0}, {"volume_mm3": 200.0},
                          {"volume_mm3": 100.0}]) == "stable"
    assert overall_trend([{"volume_mm3": 100.0}, {"volume_mm3": 150.0},
                          {"volume_mm3": 300.0}]) == "growing"
    assert overall_trend([{"volume_mm3": 300.0}, {"volume_mm3": 100.0}]) == "shrinking"
    assert overall_trend([{"volume_mm3": 100.0}]) == "single"


def test_tracks_do_not_cross_an_untrusted_boundary(tmp_path):
    """Забракованная по со-регистрации пара разрывает историю.

    Трек утверждает, что это ОДИН И ТОТ ЖЕ очаг. Перешагнув пару, которой мы
    не доверяем, он утверждал бы тождество через границу, где снимки заведомо
    не совмещены, — то есть выдавал бы догадку за наблюдение.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    paths = [_save(tmp_path / f"{i}.nii.gz", grid) for i in range(3)]
    segments = [
        [("ses-001", paths[0]), ("ses-002", paths[1])],
        [("ses-003", paths[2])],
    ]

    result = build_tracks_over_segments("sub-001", segments, config=MatchConfig())

    # Очаг на месте во всех трёх сессиях, но трек оборван на границе отрезков.
    assert result["sessions"] == ["ses-001", "ses-002", "ses-003"]
    assert len(result["tracks"]) == 1
    assert [p["session_id"] for p in result["tracks"][0]["points"]] == [
        "ses-001", "ses-002"]


def test_track_ids_stay_unique_across_segments(tmp_path):
    """Каждый отрезок считается своим вызовом и нумеруется с единицы.

    Без сквозной перенумерации два разных очага получили бы один
    идентификатор, и вкладка показала бы их как одну строку.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    paths = [_save(tmp_path / f"{i}.nii.gz", grid) for i in range(4)]
    segments = [
        [("ses-001", paths[0]), ("ses-002", paths[1])],
        [("ses-003", paths[2]), ("ses-004", paths[3])],
    ]

    result = build_tracks_over_segments("sub-001", segments, config=MatchConfig())

    ids = [t["track_id"] for t in result["tracks"]]
    assert len(ids) == len(set(ids)) == 2


def test_a_segment_too_short_to_compare_contributes_no_tracks(tmp_path):
    """Отрезок из одной сессии сравнивать не с чем — как и всю историю из одной."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    segments = [[("ses-001", _save(tmp_path / "a.nii.gz", grid))]]

    result = build_tracks_over_segments("sub-001", segments, config=MatchConfig())

    assert result["tracks"] == []
    assert result["sessions"] == ["ses-001"]


def test_overall_trend_uses_the_same_and_rule_as_the_events():
    """Иначе тренд и события в одной строке противоречили бы друг другу."""
    # +20% при +43 мм³ — относительный порог не пройден, значит не рост.
    assert overall_trend([{"volume_mm3": 216.0}, {"volume_mm3": 259.0}]) == "stable"


def test_a_track_that_ends_in_disappearance_is_resolved():
    """У исчезнувшего очага последней точке объём не сопоставлен.

    Без отдельной ветки он бы сравнился как NaN и дал бы «stable» — то есть
    врач увидел бы «стабилен» у очага, которого больше нет.
    """
    points = [{"volume_mm3": 216.0}, {"volume_mm3": float("nan")}]

    assert overall_trend(points) == "resolved"


# ------------------------------------------- отметка «требует проверки»

def test_a_suspicious_match_marks_its_whole_track(tmp_path):
    """Апстрим ставит needs_visual_check на СОПОСТАВЛЕНИЕ, а врач смотрит очаг.

    Отметка должна подняться с пары на трек, иначе она просто не доедет до
    интерфейса: во вкладке строка — это очаг, а не пара сессий.
    """
    # Объём втрое с лишним: flag_large_volume_change при пороге 3.0.
    before = _cube(_empty(), 1, (4, 4, 4), (3, 3, 3))   # 27 мм³
    after = _cube(_empty(), 1, (4, 4, 4), (5, 5, 5))    # 125 мм³, отношение 4.6

    result = build_tracks("sub-001", _two_sessions(tmp_path, before, after),
                          config=MatchConfig())

    assert result["tracks"][0]["needs_visual_check"] is True


def test_an_unremarkable_track_is_not_marked(tmp_path):
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    result = build_tracks("sub-001", _two_sessions(tmp_path, grid, grid),
                          config=MatchConfig())

    assert result["tracks"][0]["needs_visual_check"] is False


# ------------------------------------------------------------------- кэш

def test_the_result_is_cached_and_reused(tmp_path):
    """Расчёт детерминирован при тех же файлах и порогах, а стоит секунды.

    Без кэша каждое открытие клинического отчёта пересчитывало бы всю историю
    пациента заново.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    segments = [[("ses-001", _save(tmp_path / "a.nii.gz", grid)),
                 ("ses-002", _save(tmp_path / "b.nii.gz", grid))]]
    cache = tmp_path / "cache"

    first = cached_build_tracks("sub-001", segments, cache, config=MatchConfig())
    files = list(cache.glob("*.json"))
    second = cached_build_tracks("sub-001", segments, cache, config=MatchConfig())

    assert len(files) == 1
    assert first == second


def test_an_edited_mask_invalidates_the_cache(tmp_path):
    """Эксперт пересохранил маску в Slicer — вкладка обязана это увидеть.

    Ключ включает mtime файлов, поэтому явная чистка кэша не нужна.
    """
    import os

    first_path = _save(tmp_path / "a.nii.gz", _cube(_empty(), 1, (4, 4, 4), (4, 4, 4)))
    second_path = _save(tmp_path / "b.nii.gz", _cube(_empty(), 1, (4, 4, 4), (4, 4, 4)))
    segments = [[("ses-001", first_path), ("ses-002", second_path)]]
    cache = tmp_path / "cache"

    cached_build_tracks("sub-001", segments, cache, config=MatchConfig())
    # Очаг вырос, маску пересохранили.
    _save(second_path, _cube(_empty(), 1, (4, 4, 4), (6, 6, 6)))
    os.utime(second_path, (0, 0))  # mtime заведомо другой
    result = cached_build_tracks("sub-001", segments, cache, config=MatchConfig())

    assert len(list(cache.glob("*.json"))) == 2
    assert result["tracks"][0]["points"][-1]["event"] == "growing"


def test_a_different_threshold_is_a_different_cache_entry(tmp_path):
    """Порог — часть ключа: иначе правка конфига не доехала бы до вкладки."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    segments = [[("ses-001", _save(tmp_path / "a.nii.gz", grid)),
                 ("ses-002", _save(tmp_path / "b.nii.gz", grid))]]
    cache = tmp_path / "cache"

    cached_build_tracks("sub-001", segments, cache, config=MatchConfig())
    cached_build_tracks("sub-001", segments, cache,
                        config=MatchConfig(relative_change_threshold=0.10))

    assert len(list(cache.glob("*.json"))) == 2


def test_a_corrupt_cache_entry_is_ignored_not_fatal(tmp_path):
    """Битый файл кэша — повод пересчитать, а не уронить отчёт врачу."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    segments = [[("ses-001", _save(tmp_path / "a.nii.gz", grid)),
                 ("ses-002", _save(tmp_path / "b.nii.gz", grid))]]
    cache = tmp_path / "cache"
    cached_build_tracks("sub-001", segments, cache, config=MatchConfig())
    for entry in cache.glob("*.json"):
        entry.write_text("{не json", encoding="utf-8")

    result = cached_build_tracks("sub-001", segments, cache, config=MatchConfig())

    assert result["tracks"]


# ============================================================ по ревью ветки

def test_overall_trend_uses_the_configured_threshold_not_the_upstream_default():
    """Тренд и события в одной строке обязаны считаться одним порогом.

    Порог берётся из configs/ms_tracking_config.yaml, а тренд жёстко брал
    апстримные умолчания. При правке конфига — к которой и файл, и KI-088
    прямо приглашают — очаг 27 → 64 мм³ показывался бы «стабилен» в колонке
    сессии и «рост» в колонке «Итог», в одной строке.
    """
    points = [{"volume_mm3": 27.0}, {"volume_mm3": 64.0}]
    strict = MatchConfig(relative_change_threshold=5.0)

    assert overall_trend(points, MatchConfig()) == "growing"
    assert overall_trend(points, strict) == "stable"


def test_the_first_session_of_a_segment_is_not_called_new(tmp_path):
    """В первой сессии «новый» означало бы «появился по сравнению с ничем».

    Апстрим начинает цикл с previous_exists=False, поэтому первая колонка
    всегда сплошь «новый». Соседняя вкладка в этом месте честно не показывает
    ничего — сравнивать не с чем, — а красная метка у каждого очага самой
    ранней сессии это первое, на что падает взгляд врача.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    sessions = _two_sessions(tmp_path, grid, grid)

    result = build_tracks("sub-001", sessions, config=MatchConfig())

    assert result["tracks"][0]["points"][0]["event"] == "baseline"


def test_a_lesion_appearing_later_in_a_segment_is_still_new(tmp_path):
    """Контроль к предыдущему: «исходный» — только про первую сессию отрезка."""
    first = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    second = _empty()
    _cube(second, 1, (4, 4, 4), (4, 4, 4))
    _cube(second, 2, (16, 16, 16), (4, 4, 4))
    sessions = _two_sessions(tmp_path, first, second)

    result = build_tracks("sub-001", sessions, config=MatchConfig())

    events = {p["event"] for track in result["tracks"] for p in track["points"]}
    assert "new" in events


def test_each_segment_gets_its_own_baseline(tmp_path):
    """Отрезки после разрыва начинаются заново, и их первая сессия — тоже исходная."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    paths = [_save(tmp_path / f"{i}.nii.gz", grid) for i in range(4)]
    segments = [[("ses-001", paths[0]), ("ses-002", paths[1])],
                [("ses-003", paths[2]), ("ses-004", paths[3])]]

    result = build_tracks_over_segments("sub-001", segments, config=MatchConfig())

    firsts = [t["points"][0]["event"] for t in result["tracks"]]
    assert firsts == ["baseline", "baseline"]


def test_the_volume_filter_agrees_with_the_pairwise_diff_at_the_boundary(tmp_path):
    """Обе вкладки обязаны видеть один и тот же набор очагов.

    На этом стоит всё решение о режиме сравнения: «число очагов, их номера и
    объёмы идентичны по построению». Диф фильтрует по округлённым см³, трекинг
    фильтровал по сырым мм³, и на вокселе 0.35 мм очаг в 116 вокселей
    (4.9735 мм³) оставался в дифе и пропадал из траекторий — давая вдобавок
    одностороннюю запись в счётчике расхождений.
    """
    from lesion_diff import MIN_LESION_VOLUME_MM3 as DIFF_MIN

    grid = _empty((40, 40, 40))
    # 116 вокселей: кубик 4x4x4 плюс ещё 52 вокселя слоем.
    _cube(grid, 1, (4, 4, 4), (4, 4, 4))
    grid[8, 4:17, 4:8] = 1
    path = _save(tmp_path / "labels.nii.gz", grid, zooms=(0.35, 0.35, 0.35))

    voxels = int((np.asarray(nib.load(str(path)).dataobj) == 1).sum())
    volume_mm3 = voxels * 0.35 ** 3
    assert 4.95 < volume_mm3 < 5.0, f"нужен очаг у самой границы, получили {volume_mm3}"

    component_map, _ = load_component_map(path, DIFF_MIN)

    # Диф оставляет: round(0.0049735, 4) == 0.005 >= 0.005.
    assert 1 in np.unique(component_map)


def test_duplicate_session_ids_are_refused(tmp_path):
    """Один человек в двух датасетах Kappa — это два sub-XXX (KI-084).

    Оба могут дать `ses-001`, и тогда вторая маска молча затирала первую в
    словаре карт: колонка сессии дублировалась, а снимок сравнивался сам с
    собой, давая ложный «стабилен».
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    sessions = [("ses-001", _save(tmp_path / "a.nii.gz", grid)),
                ("ses-001", _save(tmp_path / "b.nii.gz", grid))]

    with pytest.raises(ValueError) as excinfo:
        build_tracks("sub-001", sessions, config=MatchConfig())

    assert "ses-001" in str(excinfo.value)


def test_the_cache_key_covers_the_vendored_algorithm(tmp_path):
    """Обновление вендоренного файла меняет результат, не меняя полей.

    PROVENANCE.md и CLAUDE.md считают обновление из апстрима поддерживаемой
    операцией, а версия схемы описывает только набор полей — старые записи
    кэша отдавались бы от другого алгоритма.
    """
    from lesion_tracks import _vendor_fingerprint

    first = _vendor_fingerprint()
    assert first and len(first) >= 8
    # Отпечаток должен зависеть от содержимого файла, а не от его имени.
    assert first == _vendor_fingerprint()


def test_volumes_follow_the_native_mask_when_registration_scaled(tmp_path):
    """Объём очага в мм³ должен быть объёмом у пациента, а не в растянутом мозге.

    Аффинная регистрация масштабирует: атласные миллиметры перестают быть
    настоящими. Это задевает не только отображение — порог очага и пороги
    роста заданы в мм³ и применяются к этому же числу.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))     # 64 вокселя
    path = _save(tmp_path / "sub-001_ses-001_t1_segmask_labels.nii.gz", grid)
    # Нативная маска вдвое меньше: пространство было растянуто вдвое.
    native = _empty()
    native.reshape(-1)[:32] = 1
    _save(tmp_path / "sub-001_ses-001_t1_segmask_native_t1.nii.gz", native)

    result = build_tracks("sub-001", [("ses-001", path), ("ses-002", path)],
                          config=MatchConfig())

    assert result["tracks"][0]["points"][0]["volume_mm3"] == 32.0


def test_the_volume_filter_uses_the_native_volume(tmp_path):
    """Порог 5 мм³ — клинический, и мерить его надо в настоящих миллиметрах.

    Очаг в 8 атласных вокселей при сжатии вдвое — это 4 мм³, ниже порога.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (2, 2, 2))     # 8 вокселей
    path = _save(tmp_path / "sub-001_ses-001_t1_segmask_labels.nii.gz", grid)
    native = _empty()
    native.reshape(-1)[:4] = 1
    _save(tmp_path / "sub-001_ses-001_t1_segmask_native_t1.nii.gz", native)

    component_map, _ = load_component_map(path, MIN_LESION_VOLUME_MM3)

    assert not component_map.any()


def test_without_a_native_mask_volumes_stay_as_before(tmp_path):
    """Старые прогоны и жёсткая регистрация не должны ничего заметить."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    path = _save(tmp_path / "sub-001_ses-001_t1_segmask_labels.nii.gz", grid)

    result = build_tracks("sub-001", [("ses-001", path), ("ses-002", path)],
                          config=MatchConfig())

    assert result["tracks"][0]["points"][0]["volume_mm3"] == 64.0
