# Читаемое наложение лобарного атласа — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Врач видит в просмотрщике те же доли и теми же цветами, что в таблице отчёта, поражение не закрыто, а при наведении видно, сколько поражения лежит в доле.

**Architecture:** Атлас схлопывается до шести долей и превращается в контур на сервере — NiiVue рисует объёмы и режима «только контур» не имеет. Легенда (номер → название → цвет) тоже приезжает с сервера из того же `lobar_mapping.json`, по которому считается отчёт, поэтому разойтись картинке и таблице нечем.

**Tech Stack:** Python 3.12, FastAPI, numpy/scipy/nibabel, React 19 + Ant Design + NiiVue, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-lobar-overlay-readability-design.md`

## Global Constraints

- Источник правды о долях — **только** `data/templates/lobar_atlas/lobar_mapping.json`. Ни названия, ни цвета, ни номера долей не дублируются во фронтенде: иначе легенда разойдётся с таблицей, а это анти-цель спецификации.
- Номер доли = позиция в ключе `lobes` файла, с единицы: `1 frontal, 2 temporal, 3 parietal, 4 occipital, 5 cingulate, 6 insula`. Порядок задаёт файл, а не код.
- `7` зарезервирован под «вне зон атласа» во втором режиме и не является долей.
- Маску поражения, её палитру `seg_custom` и ползунок её прозрачности **не трогать**.
- Лобарный атлас существует только в атласном пространстве: в режиме «Нативное» его не показывать, как и сейчас.
- Тесты пишут только в `tmp_path`, файлы тестов — рядом с кодом (`backend/test_*.py`), **не** в `tests/`.
- **Фронтовых тестов в проекте нет** (`npm test` не настроен). Фронтенд проверяется `npm run lint` и глазами. Линтер сейчас даёт 17 унаследованных замечаний (10 ошибок) — сверять надо «не стало больше», а не «ноль».
- Conventional commits, ветка `feat/lobar-overlay-readability` от `main`, merge commit.

## Review Focus

Входы, которые спека подразумевает, но тесты задач не покрывают:

1. **Поражение целиком вне зон атласа.** У ГБМ это обычное дело (атлас коры размечает 58% мозга). Второй режим обязан показать его серым и назвать, а не отдать пустой объём. → тест в Задаче 2.
2. **Метка региона, которой нет в `regions`.** Атлас и файл соответствия могут разойтись при обновлении. → тест в Задаче 1.
3. **Сетка прогона не совпадает с сеткой атласа.** Путь с ресэмплингом существует и сейчас; схлопывание и контур обязаны считаться ПОСЛЕ него, иначе контур размоется интерполяцией. → тест в Задаче 1.
4. **Прогон без preprocessed или без маски.** Должен быть 404 с понятным текстом, а не 500. → тест в Задаче 2.
5. **Доля, целиком выпавшая при ресэмплинге** (мелкая область на грубой сетке). Легенда не должна показывать цвет, которого на картинке нет. → **тестом не покрыто**: фильтрация легенды живёт во фронтенде, а тестового окружения для него в проекте нет. Проверяется глазами в Задаче 3, шаг 5. Это слабое место набора, и его стоит назвать вслух, а не спрятать.

---

### Task 1: Схлопывание до долей и контур

**Files:**
- Create: `backend/lobar_overlay.py`
- Test: `backend/test_lobar_overlay.py`

**Interfaces:**
- Consumes: `data/templates/lobar_atlas/lobar_mapping.json`.
- Produces:
  - `load_lobe_mapping(path: Path) -> dict` — `{"order": [ключи долей], "region_to_lobe": {int: int}, "palette": [{"index","key","name_ru","color"}]}`
  - `collapse_to_lobes(atlas: np.ndarray, region_to_lobe: dict) -> np.ndarray` — 48 меток → 1..6, неизвестная метка → 0
  - `outline(labels: np.ndarray) -> np.ndarray` — остаются воксели, у которых хотя бы один сосед по 6-связности имеет другое значение; внутренность обнуляется
  - `OUTSIDE_ATLAS_INDEX: int = 7`

- [ ] **Step 1: Написать падающие тесты соответствия и палитры**

```python
def test_lobe_numbers_follow_the_mapping_file_order():
    """Порядок задаёт файл: добавление доли не должно переставить существующие."""
    mapping = load_lobe_mapping(REAL_MAPPING)
    assert mapping["order"][:3] == ["frontal", "temporal", "parietal"]
    assert mapping["palette"][0]["index"] == 1

def test_every_region_of_the_atlas_maps_to_a_lobe():
    """48 регионов Harvard-Oxford обязаны быть разобраны все."""

def test_the_palette_carries_the_same_colours_as_the_report():
    """Цвет берётся из того же файла, что и таблица отчёта."""
    # palette[i]["color"] == mapping["lobes"][key]["color"]
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `source venv/bin/activate && python -m pytest backend/test_lobar_overlay.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'lobar_overlay'`

- [ ] **Step 3: Реализовать `load_lobe_mapping`**

- [ ] **Step 4: Написать падающие тесты схлопывания и контура**

```python
def test_regions_of_one_lobe_become_one_label():
    # два разных региона лобной доли -> обе метки стали 1

def test_an_unknown_region_label_becomes_background():
    """Review Focus 2: атлас и файл соответствия могут разойтись."""
    # метка 99, которой нет в regions -> 0, без исключения

def test_the_outline_keeps_only_boundary_voxels():
    # сплошной куб 5x5x5 -> внутренний воксель обнулён, оболочка цела

def test_the_outline_separates_adjacent_lobes():
    """Граница между двумя долями обязана остаться видимой."""
    # два соприкасающихся блока 1 и 2 -> на стыке воксели обеих долей живы

def test_a_single_voxel_lobe_survives_the_outline():
    """Мелкая область не должна исчезнуть целиком: она вся — граница."""
```

- [ ] **Step 5: Прогнать, убедиться что падают**

Run: `python -m pytest backend/test_lobar_overlay.py -q`
Expected: FAIL — функции не определены

- [ ] **Step 6: Реализовать `collapse_to_lobes` и `outline`**

Контур — через сравнение массива со сдвигами по шести направлениям; без циклов по вокселям.

- [ ] **Step 7: Прогнать**

Run: `python -m pytest backend/test_lobar_overlay.py -q`
Expected: PASS

- [ ] **Step 8: Коммит**

```bash
git add backend/lobar_overlay.py backend/test_lobar_overlay.py
git commit -m "feat(ui): схлопывание лобарного атласа до долей и контур"
```

---

### Task 2: Эндпоинты — атлас долей, палитра, поражение по долям

**Files:**
- Modify: `backend/app.py` (`get_lobar_atlas` + два новых эндпоинта)
- Test: `backend/test_app_lobar_overlay_endpoints.py`

**Interfaces:**
- Consumes: Задача 1; `get_pipeline_run`, `settings.pipeline_root`, `pipeline_manager`.
- Produces:
  - `GET /api/lobar-atlas/{run_id}?style=outline|fill` — NIfTI с метками 1..6; `style` по умолчанию `outline`
  - `GET /api/lobar-atlas/palette` — `[{"index","key","name_ru","color"}]`
  - `GET /api/lesion-by-lobe/{run_id}?subject_id=&session_id=` — NIfTI, где воксель поражения несёт номер доли, а вне зон атласа — `OUTSIDE_ATLAS_INDEX`

- [ ] **Step 1: Написать падающие тесты**

```python
def test_the_atlas_endpoint_returns_six_labels_not_forty_eight():
    """Главное изменение: просмотрщик и таблица получают одну легенду."""

def test_the_outline_is_the_default_style():

def test_style_fill_returns_the_solid_volume():

def test_collapsing_happens_after_resampling(tmp_path):
    """Review Focus 3: контур, посчитанный до ресэмплинга, размоется."""
    # прогон с сеткой, отличной от атласной -> контур остаётся толщиной в воксель

def test_the_palette_matches_the_lobe_labels():
    # индексы палитры == множеству меток объёма (кроме фона)

def test_a_lesion_entirely_outside_the_atlas_is_marked_not_dropped():
    """Review Focus 1: у ГБМ это обычное дело."""
    # все воксели поражения -> OUTSIDE_ATLAS_INDEX, объём не пустой

def test_a_run_without_preprocessed_files_returns_404():
    """Review Focus 4."""

def test_a_session_without_a_mask_returns_404():
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest backend/test_app_lobar_overlay_endpoints.py -q`
Expected: FAIL — маршрутов нет (404 на самих маршрутах)

- [ ] **Step 3: Перевести `get_lobar_atlas` на доли и контур**

Схлопывание и контур применяются **после** ресэмплинга, в обеих ветках (точное совпадение сетки и ресэмплинг). Ветка «отдать файл как есть» исчезает: отдавать сырые 48 меток больше нельзя.

- [ ] **Step 4: Добавить `/api/lobar-atlas/palette` и `/api/lesion-by-lobe/{run_id}`**

Маршрут палитры объявить **до** `/api/lobar-atlas/{run_id}`, иначе `palette` подставится как `run_id`.

- [ ] **Step 5: Прогнать**

Run: `python -m pytest backend/test_app_lobar_overlay_endpoints.py -q`
Expected: PASS

- [ ] **Step 6: Прогнать весь бэкенд**

Run: `python -m pytest backend/ -q`
Expected: PASS

- [ ] **Step 7: Коммит**

```bash
git add backend/app.py backend/test_app_lobar_overlay_endpoints.py
git commit -m "feat(api): атлас долей контуром, палитра и поражение по долям"
```

---

### Task 3: Просмотрщик — доли своими цветами, контур, прозрачность

**Files:**
- Modify: `frontend/src/services/api.js`
- Modify: `frontend/src/components/NIfTIViewer.jsx`

**Interfaces:**
- Consumes: эндпоинты Задачи 2.
- Produces: `getLobarAtlasUrl(runId, style)`, `getLobarPalette()`, `getLesionByLobeUrl(runId, subjectId, sessionId)`.

- [ ] **Step 1: Добавить функции в `api.js`**

По образцу соседних. `getLobarAtlasUrl` сейчас зашивает `http://localhost:8000` — оставить как есть, это отдельная проблема, не этой задачи.

- [ ] **Step 2: Заменить палитру атласа на долевую**

Вместо `colormap: 'freesurfer'`, `cal_max: 48` — своя палитра из `/api/lobar-atlas/palette`, заводится через `nv.addColormap('lobes_custom', …)`, как уже заводится `seg_custom`. `cal_min: 0.5`, `cal_max: 6`.

Легенда строится из той же палитры и показывает **только доли, присутствующие на снимке** (Review Focus 5): цвет, которого нет на картинке, в легенде не нужен.

- [ ] **Step 3: Добавить ползунок прозрачности долей**

Рядом с существующим ползунком маски, та же шкала 0–1 шагом 0.1, активен только когда доли показаны. Значение по умолчанию подобрать так, чтобы контур читался без настройки: нынешние `0.3` выбраны под заливку.

- [ ] **Step 4: Линтер**

Run: `cd frontend && npm run lint`
Expected: 17 замечаний, как на `main` — не больше

- [ ] **Step 5: Посмотреть глазами**

Открыть просмотрщик на пациенте с ГБМ, включить доли. Убедиться: цвета совпадают с таблицей отчёта, поражение читается, контур виден при умолчательной прозрачности.

- [ ] **Step 6: Коммит**

```bash
git add frontend/src/services/api.js frontend/src/components/NIfTIViewer.jsx
git commit -m "feat(ui): доли контуром, цветами отчёта и с регулируемой прозрачностью"
```

---

### Task 4: Подсказка при наведении на долю

**Files:**
- Modify: `frontend/src/components/NIfTIViewer.jsx`
- Modify: `backend/app.py` или `backend/pipeline_manager.py` — если лобарного отчёта сессии во фронте ещё нет

**Interfaces:**
- Consumes: лобарный отчёт сессии (`*_lobar_report.json`), палитра Задачи 2.
- Produces: подсказка с названием доли, объёмом поражения в ней и долей от общего.

- [ ] **Step 1: Доставить лобарный отчёт в просмотрщик**

Сначала проверить, не приходит ли он уже в `selectedFile` (как `lesion_volumes_by_label` для очагов РС). Если нет — добавить поле тем же способом.

Числа берутся из отчёта, **не** пересчитываются на клиенте: расходиться им нельзя.

- [ ] **Step 2: Читать метку доли под курсором**

Расширить существующий `nv.onLocationChange`: он уже ищет том по имени и читает значение (так сделана подсказка по очагу). Добавить чтение тома атласа.

Если `onLocationChange` не срабатывает на чистое наведение (он завязан на перекрестье), повесить свой слушатель `mousemove` на канвас.

- [ ] **Step 3: Показать подсказку**

Название доли по-русски, объём в см³ и процент — те же числа, что в строке таблицы. Нет поражения в доле — только название. Курсор вне долей — подсказки нет.

- [ ] **Step 4: Линтер и глаза**

Run: `cd frontend && npm run lint`
Expected: не больше, чем на `main`

Проверить на пациенте: числа в подсказке совпадают со строкой таблицы отчёта.

- [ ] **Step 5: Коммит**

```bash
git commit -m "feat(ui): объём поражения в доле при наведении"
```

---

### Task 5: Второй режим — поражение, раскрашенное по долям

**Files:**
- Modify: `frontend/src/components/NIfTIViewer.jsx`
- Modify: `KNOWN_ISSUES.md`
- Modify: `CLAUDE.md`

**Interfaces:**
- Consumes: `/api/lesion-by-lobe/{run_id}` из Задачи 2, палитра.

- [ ] **Step 1: Добавить переключатель режима**

Рядом с «Атлас / Нативное». В этом режиме мозг серый, атлас не рисуется, маска заменяется объёмом «поражение по долям».

- [ ] **Step 2: Показать «вне зон атласа» честно**

Индекс 7 рисуется нейтральным серым и называется в легенде отдельной строкой. У ГБМ это бывает большая часть поражения — прятать её нельзя.

- [ ] **Step 3: Линтер и глаза**

Run: `cd frontend && npm run lint`

Проверить на ГБМ-пациенте, где «вне зон атласа» велико: доля серого на картинке должна соответствовать проценту в таблице.

- [ ] **Step 4: Записать в `KNOWN_ISSUES.md` и `CLAUDE.md`**

`KNOWN_ISSUES.md`: лобарный атлас размечает 58% мозга, поэтому «вне зон атласа» у ГБМ велико по природе — это не дефект наложения; отложенные идеи из спецификации.

`CLAUDE.md`: в «Key files» — что легенда долей приходит с сервера из `lobar_mapping.json` и во фронте не дублируется.

- [ ] **Step 5: Прогнать всё**

Run: `python -m pytest backend/ -q && cd frontend && npm run lint`
Expected: бэкенд зелёный, линтер не хуже `main`

- [ ] **Step 6: Коммит**

```bash
git add frontend/src/components/NIfTIViewer.jsx KNOWN_ISSUES.md CLAUDE.md
git commit -m "feat(ui): режим «поражение по долям»"
```
