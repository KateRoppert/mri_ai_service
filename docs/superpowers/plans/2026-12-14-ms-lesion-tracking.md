# Мониторинг динамики РС: сквозные траектории очагов — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Добавить врачу вкладку со сквозными траекториями очагов РС, подключив трекинг коллеги (М. Ш. Лыу) как есть, не трогая существующую попарную динамику.

**Architecture:** Код апстрима лежит вендоренным и неизменным; адаптер в `backend/` кормит его картами меток Этапа 08 (компоненты заново не выделяются) и отдаёт JSON; отдельный модуль считает расхождение вердиктов со старым методом; новая вкладка встаёт рядом со старой в секции «Динамика между сессиями».

**Tech Stack:** Python 3.12, FastAPI, numpy/scipy/pandas/nibabel, React 19 + Ant Design, pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-ms-lesion-tracking-design.md`

## Global Constraints

- **Не изменять ни строки** в `backend/lesion_diff.py`, эндпоинте `/api/longitudinal/{patient_id}/diff`, `frontend/src/components/LongitudinalTimeline.jsx`, `configs/ms_longitudinal_config.yaml`.
- **Не изменять ни строки** в вендоренном `lesion_tracking.py`. Вся адаптация — снаружи.
- Апстрим-коммит: `c67f19c926a26cf29fb6e6f2e5925ab9cbe81d00`, лицензия MIT, автор Minh Sao Khue Luu (НГУ).
- Порог роста — апстримное «И»: `relative_change_threshold = 0.25` **и** `absolute_change_threshold_mm3 = 3.0`. Не заменять на «ИЛИ».
- Порог кандидата — апстримный: `centroid_threshold_mm = 3.0`, `surface_threshold_mm = 2.0`.
- Компоненты **не выделять заново**: `extract_connected_components` не вызывается, карта меток берётся из `*_segmask_labels.nii.gz` Этапа 08.
- Минимальный объём очага — `MIN_LESION_VOLUME_MM3 = 5.0` мм³, применяется до передачи карты в апстрим.
- Два **независимых** ключа конфига: включение вкладки и режим сравнения.
- Тесты пишут только в `tmp_path`. Файлы тестов — рядом с кодом (`backend/test_*.py`), **не** в `tests/` (она в `.gitignore`).
- Conventional commits. Ветка `feat/ms-lesion-tracking` от `main`. Merge commit, не squash.
- Точка отката — тег `pre-ms-lesion-tracking` (`7089815`), уже проставлен.

## Review Focus

Входы, которые спека подразумевает, но тесты задач не покрывают — по убыванию вероятности задеть врача:

1. **Пара сессий, забракованная защитой по со-регистрации.** `coregistration_dice` ниже порога существует только в старом пути; новая вкладка обязана исключать ту же пару, иначе покажет мусор там, где старая показывает предупреждение. → тест в Задаче 5.
2. **Сессия, где все очаги ниже минимального объёма.** Карта меток становится пустой; апстрим на пустых `props` возвращает пустые таблицы. → тест в Задаче 2.
3. **Расхождение `shape` между сессиями.** Апстрим проверяет только `zooms` и сопоставит молча. → тест в Задаче 2.
4. **Очаг, исчезнувший и вернувшийся.** Апстрим связывает только соседние сессии, поэтому получится **две** дорожки, а не одна с разрывом. Врач должен видеть это как два очага, а не как ошибку. → тест в Задаче 2.
5. **Пациент с одной сессией или без масок.** → тест в Задаче 5.

---

### Task 1: Вендоринг апстрима и конфиг

**Files:**
- Create: `backend/vendor/__init__.py` (пустой)
- Create: `backend/vendor/ms_lesion_tracking/__init__.py` (пустой)
- Create: `backend/vendor/ms_lesion_tracking/lesion_tracking.py` (дословно из апстрима)
- Create: `backend/vendor/ms_lesion_tracking/LICENSE` (дословно из апстрима)
- Create: `backend/vendor/ms_lesion_tracking/PROVENANCE.md`
- Create: `configs/ms_tracking_config.yaml`
- Test: `backend/test_vendor_ms_lesion_tracking.py`

**Interfaces:**
- Consumes: ничего.
- Produces: импортируемый `vendor.ms_lesion_tracking.lesion_tracking` с `MatchConfig`, `get_component_properties`, `match_consecutive_timepoints`, `build_tracks_from_matches`, `get_component_ids`; конфиг `configs/ms_tracking_config.yaml` с ключами `enabled`, `comparison_mode`, `min_lesion_volume_mm3`, `match` (подключи `centroid_threshold_mm`, `surface_threshold_mm`, `centroid_warning_mm`, `surface_warning_mm`, `volume_change_warning_ratio`, `relative_change_threshold`, `absolute_change_threshold_mm3`).

- [ ] **Step 1: Скачать апстрим и положить дословно**

```bash
mkdir -p backend/vendor/ms_lesion_tracking
curl -sS -o backend/vendor/ms_lesion_tracking/lesion_tracking.py \
  https://raw.githubusercontent.com/luumsk/longitudinal-lesion-tracking/c67f19c926a26cf29fb6e6f2e5925ab9cbe81d00/ms_lesion/lesion_tracking.py
curl -sS -o backend/vendor/ms_lesion_tracking/LICENSE \
  https://raw.githubusercontent.com/luumsk/longitudinal-lesion-tracking/c67f19c926a26cf29fb6e6f2e5925ab9cbe81d00/LICENSE
touch backend/vendor/__init__.py backend/vendor/ms_lesion_tracking/__init__.py
```

Expected: `lesion_tracking.py` 879 строк, `LICENSE` содержит `Copyright (c) 2026 luumsk`.

- [ ] **Step 2: Написать `PROVENANCE.md`**

Содержит: URL репозитория, коммит `c67f19c9`, дату снятия, лицензию MIT, Zenodo DOI `10.5281/zenodo.25095312`, **что взято** (только `ms_lesion/lesion_tracking.py`), **что не взято** (`lesion_profile.py`, графики, `visualize.py`, `find_to_check.py`, `brain_tumor/`, ноутбуки), **правило**: файл не правится, вся адаптация в `backend/lesion_tracks.py`, и то, что `extract_connected_components` сознательно не используется (причина — в спеке, раздел «Связность и идентичность очага»).

- [ ] **Step 3: Написать failing-тест на контракт апстрима**

```python
def test_upstream_defaults_are_the_and_rule():
    from vendor.ms_lesion_tracking.lesion_tracking import MatchConfig
    c = MatchConfig()
    assert (c.relative_change_threshold, c.absolute_change_threshold_mm3) == (0.25, 3.0)
    assert (c.centroid_threshold_mm, c.surface_threshold_mm) == (3.0, 2.0)

def test_component_ids_tolerate_gaps():
    """Фильтр по объёму обнуляет метки — номера остальных не должны сдвигаться."""
    from vendor.ms_lesion_tracking.lesion_tracking import get_component_ids
    import numpy as np
    assert get_component_ids(np.array([[0, 1, 0, 3]])) == [1, 3]
```

- [ ] **Step 4: Прогнать, убедиться что падает**

Run: `source venv/bin/activate && python -m pytest backend/test_vendor_ms_lesion_tracking.py -q`
Expected: FAIL — `ModuleNotFoundError` до шага 1, либо PASS сразу после него (тест фиксирует чужой контракт, а не наш код; если он зелёный с первого прогона — это и есть его работа, зафиксировать и идти дальше).

- [ ] **Step 5: Создать `configs/ms_tracking_config.yaml`**

Ключи и умолчания: `enabled: true`, `comparison_mode: true`, `min_lesion_volume_mm3: 5.0`, секция `match` с апстримными значениями. В комментариях: почему «И», почему два ключа раздельные, что `comparison_mode` временный и закрывается решением врача, почему `min_lesion_volume_mm3` дублирует `lesion_stats.py`.

- [ ] **Step 6: Тест на конфиг**

```python
def test_tracking_config_pins_the_upstream_and_rule():
    """Конфиг не должен молча разойтись с апстримом: пороги берутся оттуда."""
    # грузит configs/ms_tracking_config.yaml, сверяет секцию match с MatchConfig()

def test_enable_and_comparison_are_separate_keys():
    # оба ключа присутствуют и независимы
```

- [ ] **Step 7: Прогнать тесты**

Run: `python -m pytest backend/test_vendor_ms_lesion_tracking.py -q`
Expected: PASS

- [ ] **Step 8: Коммит**

```bash
git add backend/vendor configs/ms_tracking_config.yaml backend/test_vendor_ms_lesion_tracking.py
git commit -m "feat(ms): вендоринг трекинга очагов (luumsk, MIT, c67f19c9)"
```

---

### Task 2: Адаптер — треки из масок сессий

**Files:**
- Create: `backend/lesion_tracks.py`
- Test: `backend/test_lesion_tracks.py`

**Interfaces:**
- Consumes: из Задачи 1 — `vendor.ms_lesion_tracking.lesion_tracking.{MatchConfig, get_component_properties, match_consecutive_timepoints, build_tracks_from_matches}`.
- Produces:
  - `MIN_LESION_VOLUME_MM3: float = 5.0`
  - `TRACKS_SCHEMA_VERSION: str` — версия формы вывода, часть ключа кэша (основание — как у `DIFF_SCHEMA_VERSION` в `lesion_diff.py`)
  - `load_component_map(path: Path, min_lesion_volume_mm3: float) -> tuple[np.ndarray, tuple[float, float, float]]` — читает карту меток Этапа 08, обнуляет метки ниже порога, **не перенумеровывает**; возвращает карту и spacing из affine
  - `build_tracks(patient_id: str, sessions: list[tuple[str, Path]], *, config: MatchConfig, min_lesion_volume_mm3: float = MIN_LESION_VOLUME_MM3) -> dict` — `sessions` отсортированы по времени, элемент = (`session_id`, путь к `*_segmask_labels.nii.gz`); `patient_id` апстрим использует только как префикс `track_id`. Возвращает `{"tracks": [...], "sessions": [...]}`, где трек = `{"track_id": str, "points": [{"session_id", "component_id", "volume_mm3", "event"}], "needs_visual_check": bool, "overall_trend": str}`
  - `overall_trend(points: list[dict]) -> str` ∈ `{"growing", "shrinking", "stable", "resolved", "single"}` — **наш** вывод, не апстримный: `build_tracks_from_matches` даёт только событие на сессию. Апстримный `overall_trend` живёт в `lesion_profile.py`, который мы не вендорим, поэтому правило задаём своё и покрываем тестом.

- [ ] **Step 1: Написать падающие тесты фильтра и сетки**

```python
def test_sub_threshold_labels_are_zeroed_without_renumbering(tmp_path):
    """Номера очагов обязаны совпадать с Этапом 08: по ним к треку привязываются зоны."""
    # карта с метками 1 (крупная), 2 (1 воксель), 3 (крупная)
    # после load_component_map остаются ровно {1, 3}

def test_a_session_where_every_lesion_is_sub_threshold_yields_an_empty_map(tmp_path):
    # Review Focus 2: карта пустая, функция не падает

def test_shape_mismatch_between_sessions_is_refused(tmp_path):
    """Апстрим сверяет только zooms и сопоставил бы молча."""
    # build_tracks на двух сессиях разной формы -> ValueError с обоими путями в тексте
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest backend/test_lesion_tracks.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'lesion_tracks'`

- [ ] **Step 3: Реализовать `load_component_map` и проверку сетки в `backend/lesion_tracks.py`**

Объём метки = `count * prod(abs(diag(affine[:3,:3])))`. Фильтр — присваиванием `0` по маске меток ниже порога. Проверка сетки сравнивает `shape` **и** `zooms` каждой сессии с первой; сообщение называет оба пути, как в `compare_labeled_masks`.

- [ ] **Step 4: Прогнать**

Run: `python -m pytest backend/test_lesion_tracks.py -q`
Expected: PASS

- [ ] **Step 5: Написать падающие тесты треков**

```python
def test_a_lesion_present_in_all_sessions_is_one_track(tmp_path):
    # три сессии, очаг на месте -> один трек, три точки, события stable

def test_a_grown_lesion_needs_both_conditions(tmp_path):
    """Правило апстрима «И»: 200 -> 240 мм³ (+20%) остаётся stable."""
    # и контрольный случай: 20 -> 27 мм³ (+35%, +7 мм³) -> growing

def test_a_shrunk_lesion_is_reported_as_shrinking(tmp_path):
    """Категории, которой у старого метода нет вообще."""

def test_a_lesion_that_disappears_and_returns_becomes_two_tracks(tmp_path):
    """Review Focus 4. Апстрим связывает только соседние сессии — разрывов в треке нет.
    Это поведение заимствованного метода, а не дефект: фиксируем, чтобы врачу
    объяснять как есть."""
    # очаг в ses-001 и ses-003, нет в ses-002 -> два трека с разными track_id

def test_one_to_one_matching_does_not_swallow_several_previous_lesions(tmp_path):
    """Дефект старого метода (matched_prev_count, KI-074), который новый устраняет."""
    # два прежних очага рядом с одним текущим -> один сопоставлен, второй disappeared

def test_a_single_session_yields_no_tracks(tmp_path):
    # пар нет -> пустой список треков, не исключение

def test_overall_trend_is_derived_from_the_whole_history_not_the_last_pair():
    """Наше правило, не апстримное: apstream даёт только событие на сессию.
    Очаг, выросший и затем вернувшийся к исходному объёму, не «растёт»."""
    # points: 100 -> 200 -> 100 мм³ -> overall_trend == "stable"
    # points: 100 -> 150 -> 300 мм³ -> "growing"
    # трек из одной точки -> "single"
```

- [ ] **Step 6: Прогнать, убедиться что падают**

Run: `python -m pytest backend/test_lesion_tracks.py -q`
Expected: FAIL — `build_tracks` не определена

- [ ] **Step 7: Реализовать `build_tracks`**

Шаги: по каждой сессии `load_component_map` → `get_component_properties`; по каждой соседней паре `match_consecutive_timepoints(patient_id, tp_a, tp_b, cc_a, cc_b, spacing, config)`; затем `build_tracks_from_matches(patient_id, timepoints, component_maps, props_by_timepoint, matches_by_pair, config)`; длинная таблица переводится в список треков, к каждому добавляется `overall_trend(points)`.

`extract_connected_components` **не вызывается** — карта меток уже авторитетна (спека, «Связность и идентичность очага»).

- [ ] **Step 8: Прогнать**

Run: `python -m pytest backend/test_lesion_tracks.py -q`
Expected: PASS

- [ ] **Step 9: Коммит**

```bash
git add backend/lesion_tracks.py backend/test_lesion_tracks.py
git commit -m "feat(ms): адаптер сквозных треков очагов поверх карт меток Этапа 08"
```

---

### Task 3: Сравнение вердиктов двух методов

**Files:**
- Create: `backend/track_divergence.py`
- Test: `backend/test_track_divergence.py`

**Interfaces:**
- Consumes: формы вывода `lesion_diff.compare_labeled_masks` (ключ `lesions`, поля `label`, `status` ∈ `new/growing/stable/resolved`) и `lesion_tracks.build_tracks`.
- Produces: `compare_verdicts(diff_pair: dict, tracks: dict, from_session_id: str, to_session_id: str) -> dict` → `{"conflicts": [...], "new_categories": [...], "conflict_count": int, "new_category_count": int}`, где элемент = `{"component_id": int, "old_status": str, "new_event": str}`.

- [ ] **Step 1: Написать падающие тесты**

```python
def test_present_lesions_are_keyed_by_the_current_session_label():
    """Общий ключ — метка Этапа 08: оба метода читают одну карту."""

def test_absent_lesions_are_keyed_by_the_previous_session_label():
    """resolved у старого и disappeared у нового живут в предыдущей сессии."""

def test_shrinking_against_stable_is_a_new_category_not_a_conflict():
    """У старого метода категории «уменьшается» нет вовсе. Если смешать её с
    противоречиями, счётчик будет состоять в основном из неё и перестанет
    что-либо значить."""
    # old=stable, new=shrinking -> в new_categories, НЕ в conflicts

def test_growing_against_stable_is_a_conflict():
    # old=growing, new=stable -> в conflicts

def test_identical_verdicts_produce_no_entries():
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest backend/test_track_divergence.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'track_divergence'`

- [ ] **Step 3: Реализовать `compare_verdicts`**

Разбиение на `conflicts` / `new_categories` задаётся явной таблицей соответствия статусов, а не вычислением: пара (`stable`, `shrinking`) — новая категория, (`stable`, `disappeared`) и (`resolved`, что угодно кроме `disappeared`) — противоречие. Таблица в модуле с комментарием, почему каждая пара отнесена именно туда.

- [ ] **Step 4: Прогнать**

Run: `python -m pytest backend/test_track_divergence.py -q`
Expected: PASS

- [ ] **Step 5: Коммит**

```bash
git add backend/track_divergence.py backend/test_track_divergence.py
git commit -m "feat(ms): подсчёт расхождений между попарным дифом и треками"
```

---

### Task 4: Шаг A — замер расхождения на наших данных

**Files:**
- Create: `research/ms_lesion_tracking/compare_methods.py`
- Create: `research/ms_lesion_tracking/README.md`
- Test: `research/ms_lesion_tracking/test_compare_methods.py`

**Interfaces:**
- Consumes: `lesion_diff.compare_labeled_masks`, `lesion_tracks.build_tracks`, `track_divergence.compare_verdicts`.
- Produces: таблицу расхождений в `README.md` и скрипт, воспроизводящий её.

- [ ] **Step 1: Написать падающий тест на сборку входа**

```python
def test_sessions_are_discovered_in_time_order(tmp_path):
    """Порядок сессий решает, что считается «предыдущим»: ses-010 после ses-002."""
```

- [ ] **Step 2: Прогнать**

Run: `python -m pytest research/ms_lesion_tracking/ -q`
Expected: FAIL

- [ ] **Step 3: Реализовать скрипт**

Читает готовые выходы в `demo_workspace/input/*/segmentation/`, как `research/ms_diff_tolerance/sweep_tolerance.py`. Ни GPU, ни предобработки. По каждой паре соседних сессий считает оба метода и `compare_verdicts`.

- [ ] **Step 4: Прогнать тест, затем сам замер**

Run: `python -m pytest research/ms_lesion_tracking/ -q` → PASS
Run: `python research/ms_lesion_tracking/compare_methods.py`
Expected: таблица по 11 парам сессий (4 пациента РС), в клетках — противоречия / новые категории.

- [ ] **Step 5: Замерить 6 / 18 / 26-связность на тех же данных**

Почему здесь: маски уже загружены этим же скриптом, замер почти бесплатен, а
вопрос «не перейти ли всему сервису на 26, как в апстриме» стоит и требует
чисел, а не рассуждений.

По каждой сессии: число компонент до фильтра, число очагов после фильтра
`MIN_LESION_VOLUME_MM3`, суммарный объём зачтённых, крупнейший очаг — для
трёх связностей. Отдельной строкой: сколько очагов **меняют зону McDonald**
при переходе на 26, потому что именно это задевает клинический отчёт.

Предварительный замер на одной сессии (`sub-001_ses-001`, 2026-12-14):
компонент 16 / 14 / 13 для 6 / 18 / 26, но **после фильтра 5 мм³ — 5 очагов
во всех трёх случаях**; суммарный объём 1854 против 1858 мм³. Различие
целиком легло ниже шумового порога, который мы и так срезаем. Одна сессия
обобщению не подлежит: у пациента со сливными перивентрикулярными очагами
картина может быть другой — это и надо проверить.

- [ ] **Step 6: Записать результат в `README.md`**

Как в `research/ms_diff_tolerance/README.md`: зачем, как запустить, что получилось, **что замер не говорит**. Последний раздел обязателен: правильного ответа у нас нет, есть размер расхождения.

- [ ] **Step 7: Коммит**

```bash
git add research/ms_lesion_tracking/
git commit -m "research(ms): замер расхождения попарного дифа и треков на 11 парах"
```

---

### Task 5: API — кэш, модели, эндпоинт

**Files:**
- Modify: `backend/models.py` (добавить модели в конец)
- Modify: `backend/app.py` (новый эндпоинт рядом с `/diff`, строка ~2173; `lesion_diff.py` не трогать)
- Test: `backend/test_app_longitudinal_tracks_endpoint.py`

**Interfaces:**
- Consumes: `lesion_tracks.build_tracks`, `track_divergence.compare_verdicts`, `pipeline_manager.get_segmask_label_path`, `pipeline_manager.get_preprocessed_reference_path`, `lesion_diff.coregistration_dice`, `_resolve_longitudinal_records`, `_split_bids_id`, `COREGISTRATION_DICE_MIN`.
- Produces: `GET /api/longitudinal/{patient_id}/tracks` → `LongitudinalTracksResponse`; модели `LesionTrackPoint`, `LesionTrack`, `MethodDivergence`, `LongitudinalTracksResponse`.

- [ ] **Step 1: Написать падающие тесты эндпоинта**

```python
def test_a_pair_failing_the_coregistration_guard_is_excluded(tmp_path):
    """Review Focus 1. Защита живёт только в старом пути; новая вкладка обязана
    исключать ту же пару, иначе покажет мусор там, где старая показывает
    предупреждение."""
    # пара с Dice ниже COREGISTRATION_DICE_MIN -> reliable=False, треков по ней нет

def test_a_patient_with_one_session_returns_404(tmp_path):
    # Review Focus 5

def test_a_patient_without_label_masks_returns_404(tmp_path):
    # Review Focus 5

def test_the_endpoint_is_absent_when_tracking_is_disabled(tmp_path):
    """Откат без правки кода: ключ enabled выключает функциональность целиком."""

def test_divergence_is_absent_when_comparison_mode_is_off(tmp_path):
    """Второй ключ независим: сравнение выключается, вкладка остаётся."""

def test_the_result_is_cached_and_reused(tmp_path):
    # второй вызов не пересчитывает (как cached_compare_labeled_masks)

def test_an_edited_mask_invalidates_the_cache(tmp_path):
    # mtime в ключе: эксперт пересохранил маску -> пересчёт
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest backend/test_app_longitudinal_tracks_endpoint.py -q`
Expected: FAIL — эндпоинта нет (404 на самом маршруте)

- [ ] **Step 3: Добавить модели в `backend/models.py`**

По образцу `LongitudinalDiffPair` / `LongitudinalDiffResponse` (строки 747–769), с `Field(description=...)` на каждом неочевидном поле. `MethodDivergence` несёт `conflict_count`, `new_category_count` и списки — раздельно, не одним числом.

- [ ] **Step 4: Добавить эндпоинт в `backend/app.py`**

Рядом с `get_longitudinal_diff`. Переиспользует `_resolve_longitudinal_records` и ту же сортировку по `scan_date` с дедупликацией по `bids_id`. Кэш — отдельный каталог `TRACKS_CACHE_DIR` под `backend/data/`, ключ включает mtime всех масок, параметры и `TRACKS_SCHEMA_VERSION`.

- [ ] **Step 5: Прогнать**

Run: `python -m pytest backend/test_app_longitudinal_tracks_endpoint.py -q`
Expected: PASS

- [ ] **Step 6: Прогнать весь бэкенд — старый путь не должен сдвинуться**

Run: `python -m pytest backend/ -q`
Expected: PASS, включая `test_lesion_diff.py` и `test_app_longitudinal_diff_endpoint.py` без изменений

- [ ] **Step 7: Коммит**

```bash
git add backend/models.py backend/app.py backend/test_app_longitudinal_tracks_endpoint.py
git commit -m "feat(api): эндпоинт сквозных треков очагов РС с расхождением методов"
```

---

### Task 6: Фронтенд — вкладки и траектории

**Files:**
- Create: `frontend/src/components/LesionTrajectories.jsx`
- Modify: `frontend/src/services/api.js` (добавить `getLesionTracks`)
- Modify: `frontend/src/components/ClinicalReportContent.jsx` (строки ~689 и ~908: обернуть в `Tabs`; `LongitudinalTimeline` внутрь первой вкладки **без изменений**)
- Modify: `KNOWN_ISSUES.md`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: `GET /api/longitudinal/{patient_id}/tracks` из Задачи 5.
- Produces: вкладку «Траектории очагов».

- [ ] **Step 1: Добавить `getLesionTracks(patientId, lesionType, runId)` в `api.js`**

По образцу соседнего `getLongitudinalDiff`.

- [ ] **Step 2: Написать `LesionTrajectories.jsx`**

Таблица: строка на трек, колонка на сессию (объём + событие), плюс колонки `track_id`, тренд, отметка «требует проверки». Подписи событий по-русски, словарём, как `STATUS_LABEL` в `LongitudinalTimeline.jsx`. Зоны McDonald подтягиваются к очагу по `component_id` из существующего зонального отчёта.

Подпись метода под таблицей — короткая, без внутренней механики (вокселей, допусков, номеров KI), по образцу подсказки `borderline`. При `reliable: false` — предупреждение вместо цифр, как в старой вкладке.

- [ ] **Step 3: Обернуть секцию динамики в `Tabs`**

В обоих местах (`~689` — ветка РС, `~908` — общая): `Tabs` с `items` из двух вкладок — «Между сессиями» (существующий `LongitudinalTimeline`, проп в проп) и «Траектории очагов» (новый компонент). Вторая вкладка не рендерится, если `enabled: false`. При `comparison_mode: false` остаётся одна вкладка — и `Tabs` вырождается, поэтому при одной вкладке показывать содержимое без обёртки.

- [ ] **Step 4: Линтер**

Run: `cd frontend && npm run lint`
Expected: без ошибок

- [ ] **Step 5: Записать в `KNOWN_ISSUES.md`**

Новый пункт: режим сравнения двух методов включён, расхождение ожидается практически у каждого пациента (три причины — правило роста, один-к-одному, допуск), **закрывается решением врача**, выключается ключом `comparison_mode`. Плюс порядок отката: `comparison_mode` → `enabled` → `git revert` мерж-коммита → тег `pre-ms-lesion-tracking`.

- [ ] **Step 6: Записать в `CLAUDE.md`**

В «Key files» — `configs/ms_tracking_config.yaml`. В «Gotchas» — два пункта: компоненты для треков берутся из Этапа 08 и заново не выделяются (иначе 26-связность апстрима разойдётся с нашей 6-связностью и очаги перестанут совпадать с зональным отчётом); вендоренный `lesion_tracking.py` не правится.

- [ ] **Step 7: Прогнать всё**

Run: `python -m pytest backend/ -q && python -m pytest research/ms_lesion_tracking/ -q && cd frontend && npm run lint`
Expected: всё зелёное

- [ ] **Step 8: Коммит**

```bash
git add frontend/src/components/LesionTrajectories.jsx frontend/src/services/api.js \
        frontend/src/components/ClinicalReportContent.jsx KNOWN_ISSUES.md CLAUDE.md
git commit -m "feat(ui): вкладка траекторий очагов рядом с попарной динамикой"
```
