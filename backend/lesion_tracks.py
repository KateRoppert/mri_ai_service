"""
Сквозные траектории очагов РС по всей истории сессий пациента.

Алгоритм заимствован целиком и не правится:
`vendor/ms_lesion_tracking/lesion_tracking.py` (github.com/luumsk/
longitudinal-lesion-tracking, коммит c67f19c9, MIT, автор Minh Sao Khue Luu,
НГУ). Происхождение и правила обращения — PROVENANCE.md рядом с ним.
Проектное решение — docs/superpowers/specs/2026-12-14-ms-lesion-tracking-design.md.

Этот модуль — адаптер: он достаёт карты меток из выходов Этапа 08, отсеивает
очаги ниже клинического порога, зовёт чужие функции и переводит их таблицы в
JSON для API. Логика сопоставления здесь не дублируется и не подправляется.

Отличие от соседнего `lesion_diff.py`, который НЕ ЗАМЕНЯЕТСЯ этим модулем и
продолжает обслуживать свою вкладку:

    lesion_diff  — попарно, дилатация по Чебышёву, один-ко-многим,
                   статусы new/growing/stable/resolved, порог роста «ИЛИ»
    lesion_tracks — сквозные треки, венгерское сопоставление по расстояниям
                   в миллиметрах, один-к-одному, события
                   new/growing/shrinking/stable/disappeared, порог роста «И»

Два метода ДАЮТ РАЗНЫЕ ВЕРДИКТЫ на одних и тех же снимках — это ожидаемо и
выносится врачу явно (см. `track_divergence.py` и режим `comparison_mode`).

КОМПОНЕНТЫ НЕ ВЫДЕЛЯЮТСЯ ЗАНОВО. Этап 08 уже сохранил авторитетную карту
меток (`*_segmask_labels.nii.gz`, та самая `labeled` из
`scripts/lesion_stats.py`), и она идёт в чужой код напрямую. Апстримный
`extract_connected_components` размечает 26-связностью, а `lesion_stats.py` —
6-связностью (умолчание scipy у вызова без `structure`), и это РАЗНОЕ
РАЗБИЕНИЕ на очаги, а не разная нумерация. Выделив компоненты заново, вкладка
траекторий показывала бы иные очаги, чем зональный отчёт McDonald и подсказка
в просмотрщике, которые читают ту же карту.

MIN_LESION_VOLUME_MM3 намеренно дублирует значение в `scripts/lesion_stats.py`
и `backend/lesion_diff.py`, а не импортирует его: backend/ и scripts/ —
независимо разворачиваемые слои, и перекрёстных импортов между ними в проекте
нет. Это один и тот же клинический шумовой порог; держать три литерала в
согласии — за этим следят тесты.
"""

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np

from native_volume import native_volume_scale
from vendor.ms_lesion_tracking import lesion_tracking as vendor_lesion_tracking
from vendor.ms_lesion_tracking.lesion_tracking import (
    MatchConfig, build_tracks_from_matches, get_component_properties,
    match_consecutive_timepoints)

logger = logging.getLogger(__name__)

MIN_LESION_VOLUME_MM3 = 5.0

# Версия ФОРМЫ вывода build_tracks, часть ключа кэша. Ключ включает параметры и
# mtime масок, но не схему: без этой версии запись, сделанная до появления
# нового поля, воспроизводилась бы без него, и потребитель получил бы ответ без
# части данных — молча. Поднимать при любом изменении набора полей.
# Основание то же, что у DIFF_SCHEMA_VERSION в lesion_diff.py.
TRACKS_SCHEMA_VERSION = "2-baseline"

#: Кэш отпечатка вендоренного файла (см. _vendor_fingerprint).
_VENDOR_FINGERPRINT: Optional[str] = None

#: События апстрима, означающие, что очага в этой сессии нет. `absent` —
#: техническая набивка таблицы до появления очага и после его исчезновения;
#: `disappeared` — содержательное событие и в траектории остаётся.
_PADDING_EVENT = "absent"


def load_component_map(
    path: Path,
    min_lesion_volume_mm3: float = MIN_LESION_VOLUME_MM3,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Карта меток Этапа 08 с отсеянными по объёму очагами.

    Метки ниже порога обнуляются, НОМЕРА ОСТАЛЬНЫХ НЕ МЕНЯЮТСЯ: по ним к треку
    привязываются зоны McDonald и подсказка в просмотрщике, которые читают тот
    же файл. Апстримный `get_component_ids` работает через `np.unique` и к
    непрерывности номеров не привязан, поэтому дырки в нумерации безвредны.

    Порог клинический и задан в мм³, поэтому объём считается через размер
    вокселя, а не числом вокселей: на анизотропной сетке это разные вещи.

    Returns:
        (карта меток int32, размер вокселя в мм по трём осям)
    """
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    zooms = tuple(float(z) for z in np.abs(np.diag(img.affine[:3, :3])))
    # Объём приводится к нативной маске этапа 07: аффинная регистрация
    # масштабирует, и атласные миллиметры перестают быть настоящими. Порог
    # очага клинический и задан в мм³ — мерить его надо в объёме пациента,
    # иначе у человека с крупной головой отфильтруется не то, что у мелкой.
    # Сетка (`zooms`) не трогается: геометрия сопоставления остаётся атласной.
    volume_scale, _space = native_volume_scale(path)
    voxel_volume_mm3 = float(np.prod(zooms)) * volume_scale

    # Сравнение ровно как в `lesion_diff._volume_cm3`: округление до 1e-4 см³,
    # затем сверка с порогом в см³. Обе вкладки обязаны видеть ОДИН И ТОТ ЖЕ
    # набор очагов — на этом стоит всё решение о режиме сравнения. Фильтруя по
    # сырым мм³, мы расходились с дифом в узкой полосе у самой границы: на
    # вокселе 0.35 мм очаг в 116 вокселей (4.9735 мм³) диф оставлял, а трекинг
    # выбрасывал, давая вдобавок одностороннюю запись в счётчике расхождений.
    min_cm3 = min_lesion_volume_mm3 / 1000.0
    voxel_volume_cm3 = voxel_volume_mm3 / 1000.0

    component_map = data.astype(np.int32, copy=True)
    labels = np.unique(component_map)
    for label in labels:
        if label == 0:
            continue
        mask = component_map == label
        if round(int(mask.sum()) * voxel_volume_cm3, 4) < min_cm3:
            component_map[mask] = 0

    return component_map, zooms


def overall_trend(points: Sequence[Dict],
                  config: Optional[MatchConfig] = None) -> str:
    """Тренд очага по всей истории, а не по последней паре.

    НАШЕ правило, не апстримное: `build_tracks_from_matches` выдаёт только
    событие на сессию, а апстримный `overall_trend` живёт в
    `lesion_profile.py`, который мы не вендорим.

    Сравнивается первая точка с последней — иначе очаг, выросший и вернувшийся
    к исходному объёму, числился бы растущим.

    Порог ОБЯЗАН приходить тот же, что считал события: события берут его из
    `configs/ms_tracking_config.yaml`, и жёстко зашитые здесь апстримные
    умолчания расходились бы с ними при любой правке конфига — очаг показывался
    бы «стабилен» в колонке сессии и «рост» в колонке «Итог», в одной строке.
    """
    if len(points) < 2:
        return "single"

    volumes = [p.get("volume_mm3") for p in points]
    first, last = volumes[0], volumes[-1]

    # Очаг исчез: объёма у последней точки нет. Без этой ветки сравнение с NaN
    # дало бы «stable», то есть «стабилен» у очага, которого больше нет.
    if last is None or (isinstance(last, float) and math.isnan(last)):
        return "resolved"
    if first is None or (isinstance(first, float) and math.isnan(first)):
        return "new"

    absolute = last - first
    relative = (absolute / first) if first > 0 else 0.0
    config = config or MatchConfig()

    if (absolute >= config.absolute_change_threshold_mm3
            and relative > config.relative_change_threshold):
        return "growing"
    if (absolute <= -config.absolute_change_threshold_mm3
            and relative < -config.relative_change_threshold):
        return "shrinking"
    return "stable"


def build_tracks(
    patient_id: str,
    sessions: Sequence[Tuple[str, Path]],
    *,
    config: Optional[MatchConfig] = None,
    min_lesion_volume_mm3: float = MIN_LESION_VOLUME_MM3,
) -> Dict:
    """Сквозные траектории очагов пациента.

    Args:
        patient_id: апстрим использует его только как префикс `track_id`.
        sessions: (session_id, путь к `*_segmask_labels.nii.gz`),
            ОТСОРТИРОВАННЫЕ по времени. Порядок определяет, что считается
            предыдущей сессией, и здесь не пересортировывается: источник
            правды о времени — `scan_date` в реестре, а не имя сессии.
        config: пороги; по умолчанию апстримные.
        min_lesion_volume_mm3: клинический шумовой порог.

    Returns:
        {"sessions": [session_id, ...], "tracks": [трек, ...]}, где трек —
        {"track_id", "points": [{"session_id", "component_id", "volume_mm3",
        "event"}], "needs_visual_check", "overall_trend"}.

    Raises:
        ValueError: сессии не на одной сетке. Проверка стоит ВПЕРЕДИ чужого
            кода намеренно: апстрим сверяет только размер вокселя и считает
            расстояния по индексам в обход affine, поэтому сессии разной формы
            он сопоставил бы молча.
    """
    config = config or MatchConfig()
    timepoints = [session_id for session_id, _ in sessions]

    # Один человек в двух датасетах Kappa — это два разных sub-XXX (KI-084), и
    # оба могут дать `ses-001`. Карты меток хранятся по идентификатору сессии,
    # поэтому вторая молча затёрла бы первую: колонка сессии задвоилась бы, а
    # снимок сравнился сам с собой и дал ложный «стабилен». Падаем громко —
    # разрешать такой вход нечем, выбор нужной сессии не наш.
    duplicates = {s for s in timepoints if timepoints.count(s) > 1}
    if duplicates:
        raise ValueError(
            f"Идентификаторы сессий повторяются: {sorted(duplicates)} — "
            f"вероятно, один пациент в нескольких датасетах Kappa (KI-084). "
            f"Траектории по такому входу были бы бессмысленны."
        )

    # Меньше двух сессий — траекторий нет вообще, и это не то же самое, что
    # «очаг увиден однажды». Событие `new` значит «появился по сравнению с
    # предыдущим снимком»; при единственном снимке оно сообщило бы врачу
    # «N новых очагов» там, где верно «сравнивать не с чем».
    if len(sessions) < 2:
        return {"sessions": timepoints, "tracks": []}

    component_maps: Dict[str, np.ndarray] = {}
    props_by_timepoint = {}
    reference: Optional[Tuple[str, Path, tuple, tuple]] = None

    for session_id, path in sessions:
        path = Path(path)
        component_map, zooms = load_component_map(path, min_lesion_volume_mm3)

        if reference is None:
            reference = (session_id, path, component_map.shape, zooms)
        else:
            _, ref_path, ref_shape, ref_zooms = reference
            if component_map.shape != ref_shape:
                raise ValueError(
                    f"Сессии не на одной сетке: {ref_path.name} {ref_shape} "
                    f"против {path.name} {component_map.shape} — сопоставлять "
                    f"очаги без регистрации нельзя."
                )
            if not np.allclose(zooms, ref_zooms):
                raise ValueError(
                    f"Разный размер вокселя: {ref_path.name} {ref_zooms} "
                    f"против {path.name} {zooms} — пороги сопоставления заданы "
                    f"в миллиметрах и стали бы несравнимыми."
                )

        component_maps[session_id] = component_map
        props = get_component_properties(component_map, zooms)
        # Объёмы приводятся к нативной маске ОТДЕЛЬНО ПО КАЖДОЙ СЕССИИ: каждая
        # регистрировалась к шаблону сама, и при аффинной регистрации их
        # множители разные. Делать это надо ДО `build_tracks_from_matches`:
        # апстрим считает по этим объёмам события роста, а его порог задан в
        # мм³ и на атласных миллиметрах означал бы не то.
        #
        # Сетка (`zooms`) не масштабируется намеренно: расстояния между
        # центроидами и поверхностями — геометрия сопоставления, она живёт в
        # атласном пространстве, и пороги кандидата заданы именно там.
        scale, _space = native_volume_scale(path)
        if scale != 1.0 and not props.empty and "volume_mm3" in props:
            props = props.copy()
            props["volume_mm3"] = props["volume_mm3"] * scale
        props_by_timepoint[session_id] = props

    spacing = reference[3] if reference else (1.0, 1.0, 1.0)

    matches_by_pair = {}
    flagged_nodes = set()
    for (prev_id, _), (curr_id, _) in zip(sessions[:-1], sessions[1:]):
        matches, _disappeared, _new = match_consecutive_timepoints(
            patient_id,
            prev_id,
            curr_id,
            component_maps[prev_id],
            component_maps[curr_id],
            spacing,
            config,
        )
        matches_by_pair[(prev_id, curr_id)] = matches
        flagged_nodes |= _flagged_nodes(matches, prev_id, curr_id)

    _wide, long_table = build_tracks_from_matches(
        patient_id, timepoints, component_maps, props_by_timepoint,
        matches_by_pair, config,
    )

    return {
        "sessions": timepoints,
        "tracks": _tracks_from_long_table(
            long_table, flagged_nodes, config, baseline_session=timepoints[0]),
    }


def _flagged_nodes(matches, timepoint_a: str, timepoint_b: str) -> set:
    """Узлы (сессия, очаг), попавшие в помеченное апстримом сопоставление.

    Апстрим ставит `needs_visual_check` на СОПОСТАВЛЕНИЕ, а врач смотрит очаг:
    во вкладке строка — это трек, а не пара сессий. Поэтому отметка
    поднимается с пары на обе её стороны, иначе до интерфейса она не доедет.
    """
    if matches is None or getattr(matches, "empty", True):
        return set()
    if "needs_visual_check" not in matches.columns:
        return set()

    nodes = set()
    for _, row in matches[matches["needs_visual_check"]].iterrows():
        nodes.add((timepoint_a, int(row["component_id_a"])))
        nodes.add((timepoint_b, int(row["component_id_b"])))
    return nodes


def _tracks_from_long_table(long_table, flagged_nodes: set,
                            config: Optional[MatchConfig] = None,
                            baseline_session: Optional[str] = None) -> List[Dict]:
    """Длинная таблица апстрима → список треков для API.

    Строки с событием `absent` отбрасываются: это набивка таблицы до появления
    очага и после его исчезновения, а не часть траектории. `disappeared`
    остаётся — это содержательное событие, и у него объёма нет.

    В ПЕРВОЙ сессии отрезка событие заменяется на `baseline`. Апстрим начинает
    свой цикл с `previous_exists = False`, поэтому первая колонка у него всегда
    сплошь `new` — но «новый» означает «появился по сравнению с предыдущим
    снимком», а предыдущего в отрезке нет. Соседняя вкладка в этом месте честно
    не показывает ничего, и красная метка у каждого очага самой ранней сессии
    вводила бы врача в заблуждение на первом же взгляде.
    """
    if long_table is None or getattr(long_table, "empty", True):
        return []

    tracks: Dict[str, List[Dict]] = {}
    for _, row in long_table.iterrows():
        if row["event"] == _PADDING_EVENT:
            continue
        session_id = str(row["timepoint"])
        event = str(row["event"])
        if session_id == baseline_session and event == "new":
            event = "baseline"
        tracks.setdefault(str(row["global_lesion_id"]), []).append({
            "session_id": session_id,
            "component_id": (None if row["component_id"] is None
                             or (isinstance(row["component_id"], float)
                                 and math.isnan(row["component_id"]))
                             else int(row["component_id"])),
            "volume_mm3": (None if isinstance(row["volume_mm3"], float)
                           and math.isnan(row["volume_mm3"])
                           else round(float(row["volume_mm3"]), 2)),
            "event": event,
        })

    result = []
    for track_id, points in tracks.items():
        needs_check = any(
            (p["session_id"], p["component_id"]) in flagged_nodes
            for p in points if p["component_id"] is not None
        )
        result.append({
            "track_id": track_id,
            "points": points,
            "needs_visual_check": needs_check,
            "overall_trend": overall_trend(
                [{"volume_mm3": float("nan") if p["volume_mm3"] is None
                  else p["volume_mm3"]} for p in points],
                config,
            ),
        })
    return result


def build_tracks_over_segments(
    patient_id: str,
    segments: Sequence[Sequence[Tuple[str, Path]]],
    *,
    config: Optional[MatchConfig] = None,
    min_lesion_volume_mm3: float = MIN_LESION_VOLUME_MM3,
) -> Dict:
    """Треки по истории, разрезанной на доверенные отрезки.

    ЗАЧЕМ РЕЗАТЬ. Защита по со-регистрации бракует ОТДЕЛЬНУЮ ПАРУ сессий, а
    трек тянется через всю историю и утверждает, что это один и тот же очаг.
    Перешагнув забракованную пару, он утверждал бы тождество через границу,
    где снимки заведомо не совмещены, то есть выдавал бы догадку за
    наблюдение. Поэтому история разрезается по недоверенным парам, и треки
    строятся внутри каждого отрезка отдельно.

    Идентификаторы сквозные: каждый отрезок считается своим вызовом и
    нумеруется с единицы, поэтому без перенумерации два разных очага получили
    бы один идентификатор и слились бы во вкладке в одну строку.

    Args:
        segments: отрезки истории, внутри каждого сессии идут по времени.
    """
    tracks: List[Dict] = []
    sessions: List[str] = []

    for segment in segments:
        result = build_tracks(patient_id, segment, config=config,
                              min_lesion_volume_mm3=min_lesion_volume_mm3)
        sessions.extend(result["sessions"])
        tracks.extend(result["tracks"])

    for index, track in enumerate(tracks, start=1):
        track["track_id"] = f"{patient_id}_L{index:04d}"

    return {"sessions": sessions, "tracks": tracks}


def _vendor_fingerprint() -> str:
    """Отпечаток вендоренного алгоритма — часть ключа кэша.

    Версия схемы описывает только НАБОР ПОЛЕЙ, а обновление файла из апстрима
    (PROVENANCE.md и CLAUDE.md считают его поддерживаемой операцией) меняет
    результат, полей не трогая. Без отпечатка старые записи кэша отдавались бы
    от другого алгоритма — молча.

    Считается один раз за процесс: файл вендора в рантайме не меняется, а
    хэшировать 30 КБ на каждый запрос незачем.
    """
    global _VENDOR_FINGERPRINT
    if _VENDOR_FINGERPRINT is None:
        source = Path(vendor_lesion_tracking.__file__)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        _VENDOR_FINGERPRINT = digest[:16]
    return _VENDOR_FINGERPRINT


def _tracks_cache_key(
    patient_id: str,
    segments: Sequence[Sequence[Tuple[str, Path]]],
    config: MatchConfig,
    min_lesion_volume_mm3: float,
) -> str:
    """Ключ кэша по файлам масок, границам отрезков и порогам.

    Включает mtime каждой маски, поэтому пересохранение маски экспертом
    обесценивает запись само, без явной чистки. Границы отрезков тоже в ключе:
    забракованная пара меняет разбиение, а значит и сами треки.
    """
    parts = [f"patient={patient_id}", f"schema={TRACKS_SCHEMA_VERSION}",
             f"vendor={_vendor_fingerprint()}", f"min={min_lesion_volume_mm3}"]
    for field in sorted(MatchConfig.__dataclass_fields__):
        parts.append(f"{field}={getattr(config, field)}")
    for index, segment in enumerate(segments):
        parts.append(f"segment={index}")
        for session_id, path in segment:
            stat = Path(path).stat()
            parts.append(f"{session_id}:{path}:{stat.st_mtime_ns}:{stat.st_size}")

    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def cached_build_tracks(
    patient_id: str,
    segments: Sequence[Sequence[Tuple[str, Path]]],
    cache_dir: Union[str, Path],
    *,
    config: Optional[MatchConfig] = None,
    min_lesion_volume_mm3: float = MIN_LESION_VOLUME_MM3,
) -> Dict:
    """`build_tracks_over_segments` с постоянным JSON-кэшем.

    Результат детерминирован при тех же файлах и порогах, а считается
    секундами: загрузка полноразмерных масок плюс попарные расстояния по
    поверхностям. Без кэша каждое открытие клинического отчёта пересчитывало
    бы всю историю пациента заново.

    Запись атомарна (временный файл плюс `os.replace`), поэтому
    одновременный читатель никогда не видит половину файла. Битая запись
    игнорируется с предупреждением: это повод пересчитать, а не уронить отчёт.
    """
    config = config or MatchConfig()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    key = _tracks_cache_key(patient_id, segments, config, min_lesion_volume_mm3)
    cache_file = cache_dir / f"{key}.json"

    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Битая запись кэша треков %s: %s", cache_file.name, exc)

    result = build_tracks_over_segments(
        patient_id, segments, config=config,
        min_lesion_volume_mm3=min_lesion_volume_mm3)

    tmp_file = cache_file.with_suffix(".json.tmp")
    try:
        tmp_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_file, cache_file)
    except OSError as exc:
        # Сбой записи кэша не должен ломать запрос — только лог.
        logger.warning("Не удалось записать кэш треков %s: %s", cache_file.name, exc)
    return result
