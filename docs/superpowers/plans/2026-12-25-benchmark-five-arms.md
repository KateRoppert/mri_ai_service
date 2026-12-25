# Руки бенчмарка skull stripping — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Открыть открытую руку РС §3.1, которая сегодня даёт ноль субъектов, и переписать §3.1 под то, что в итоге вошло.

**Статус 25.12.2026:** Task 1 сделана и в `main`. Task 2 сделана, затем **откачена** вместе с пятой рукой. Task 3 **отменена**. Остаются Task 4 и Task 5.

**Architecture:** MosMed закрывается снятием преждевременного возврата в `ModalityDetector.detect_modality`: запасной путь по TR/TE там уже есть, но до него не доходит выполнение. MS60 — это NIfTI без DICOM, поэтому он входит двумя отдельными кусками: стратум берётся из таблицы параметров авторов (заголовки врут), а данные — конвертером в BIDS, после которого работает обычный `prepare_data.py`.

**Tech Stack:** Python 3.12, pydicom, nibabel, pytest. Прогон на баргузине, данные на `/mnt/datastorage/datasets`.

**Spec:** `docs/superpowers/specs/2026-06-15-skull-stripping-research-design.md` и §3.1–3.5 `docs/papers/skull_stripping_comparison/paper_skeleton_ru.md`.

## Контекст: что уже сделано вне этого плана

Карта наборов в `select_sample.py` разведена на две раскладки (`dry-run` — частичные копии ноутбука, `full` — когорты баргузина), добавлены `--layout` и `--only`, а клиническая рука получила `exclude={"UPENN"}`: публичная когорта лежит вторым экземпляром внутри `from_dropbox/dicom`, и обход на глубину 2 втягивал её 207 субъектов в клиническую руку (24 выбирались из 549 вместо 342). 54 теста зелёные.

## Global Constraints

- `services/mgmt-clf/vendor/` и `backend/vendor/` не трогать. К этому плану не относится, но правило общее.
- Тесты пишут только в `tmp_path`. Новые тесты не класть в `tests/`.
- Клинические данные и пути к ним не выносить за пределы баргузина; MS60 и MosMed — опубликованные наборы, их параметры коммитить можно.
- Опорная модальность задаётся `configs/lesion_types.yaml`, хардкодить набор модальностей нельзя.
- Выборка рисуется одним прогоном с одним seed: манифест, склеенный из двух запусков, не воспроизводим.

## Review Focus

- Серия MosMed с пустым описанием **и** пустым `BodyPartExamined`, снятая с шейного отдела: защита по тегу её не поймает, а TR/TE у спинального T1 те же, что у мозгового. Такой субъект отравит руку незаметно.
- Серия с непустым описанием, у которой `BodyPartExamined` противоречит тексту: новая защита не должна перебивать существующий текстовый путь.
- Пациент MS60, которого нет в таблице толщин: должен стать «не определён», а не получить умолчание.
- Серия MosMed с контрастом, но без TR или TE: `_detect_by_technical_params` вернёт `None`, и субъект обязан остаться неклассифицированным, а не уйти в t1.
- Исследование **без контраста**, где T1 переснят из-за движения пациента: две серии одной геометрии, разнесённые во времени, то есть неотличимые от пары «до/после» по признакам Task 5. Ложное продвижение пометит неконтрастный T1 опорной модальностью ГБМ, и сегментация отработает молча.
- Том MS60 с четырьмя измерениями или нештатной ориентацией: конвертер не должен молча произвести битый BIDS.

---

### Task 1: MosMed — дойти до запасного пути по TR/TE

**Files:**
- Modify: `scripts/01_reorganize_folders.py` (ранний возврат в `detect_modality` при пустом `combined_text`; рядом — новая защита по анатомии)
- Test: `test_stage01_no_description_fallback.py` (корень, рядом с `test_stage01_sequence_exclude.py`)

**Interfaces:**
- Consumes: `_detect_by_technical_params(dcm, has_contrast)` и `_detect_contrast(dcm, combined_text)` — существуют, не меняются.
- Produces: `detect_modality` при пустых `ProtocolName` и `SeriesDescription` возвращает модальность из TR/TE вместо `None`; `tech_meta` заполняется как на обычном пути.

Измерено 2026-12-25 на 400 сериях MosMed: `BodyPartExamined` = `HEAD` у 269, пусто у 127, `CSPINE` у 4. То есть защита по тегу ловит опознанный не-мозг, но пустое значение отвергать нельзя — это треть серий.

- [ ] **Step 1: Написать падающий тест на запасной путь**

```python
def test_a_series_without_any_description_still_gets_a_modality(tmp_path):
    """MosMed не заполняет ни ProtocolName, ни SeriesDescription.

    Уровень 3 каскада написан ровно для этого случая, но ранний возврат
    выше по функции до него не доводит — 43 субъекта открытой руки РС
    классифицировались как «не определён».
    """
    series = _write_series(tmp_path, protocol="", description="",
                           tr=500.0, te=12.0, body_part="HEAD")

    modality, _desc, tech = ModalityDetector(logging.getLogger()).detect_modality(series)

    assert modality == "t1"
    assert tech["slice_thickness_mm"] is not None
```

- [ ] **Step 2: Прогнать тест и убедиться, что он падает**

Run: `python -m pytest test_stage01_no_description_fallback.py -v`
Expected: FAIL — `modality` равен `None`

- [ ] **Step 3: Написать падающий тест на защиту по анатомии**

```python
def test_a_spine_series_without_a_description_is_not_taken_for_a_brain(tmp_path):
    """У пациентов с РС шейный отдел снимают в том же исследовании.

    Текстовая защита `_is_excluded_anatomy` на пустом описании бессильна,
    поэтому анатомию приходится брать из тега.
    """
    series = _write_series(tmp_path, protocol="", description="",
                           tr=500.0, te=12.0, body_part="CSPINE")

    modality, _desc, _tech = ModalityDetector(logging.getLogger()).detect_modality(series)

    assert modality is None
```

- [ ] **Step 4: Прогнать и убедиться, что падает**

Run: `python -m pytest test_stage01_no_description_fallback.py -v`
Expected: FAIL — обе проверки красные

- [ ] **Step 5: Заменить ранний возврат на переход к уровню 3**

В `detect_modality`: блок `if not combined_text: return None, "", {}` снять. Вместо него — проверка `BodyPartExamined` против набора заведомо не-мозговых значений (`CSPINE`, `LSPINE`, `TSPINE`, `SPINE`, `NECK`, `ABDOMEN`, `CHEST`), которая срабатывает **только при пустом `combined_text`**: описанные серии продолжает обслуживать `_is_excluded_anatomy`, и менять их поведение этот план не вправе. Пустой `BodyPartExamined` — не причина отказа. В журнал писать `detection_method = "technical_params_no_description"`, чтобы такие серии были видны.

- [ ] **Step 6: Прогнать тесты**

Run: `python -m pytest test_stage01_no_description_fallback.py test_stage01_sequence_exclude.py test_stage01_derived_penalty.py scripts/test_reorganize_cxr_modality.py -v`
Expected: PASS, все четыре файла

- [ ] **Step 7: Замерить на реальном MosMed**

Прогнать `select_sample.py --layout full --only MosMed-MS` на баргузине. Записать в DEVLOG: сколько субъектов из 43 получили опорную t1, каково распределение 2D/3D, и сколько серий `CSPINE` было отвергнуто.
Expected: заметно больше нуля классифицированных; ни одной серии `CSPINE` среди выбранных опорных.

- [ ] **Step 8: Коммит**

```bash
git add scripts/01_reorganize_folders.py test_stage01_no_description_fallback.py
git commit -m "fix(stage01): дойти до запасного пути TR/TE, когда описаний серии нет"
```

---

### Task 2: MS60 — стратум из таблицы авторов ❌ СДЕЛАНА И ОТКАЧЕНА

> Реализована и проверена на когорте (24 из 60, все 2D), затем откачена вместе с рукой MS60 — см. Task 3. Код есть в истории (`f41ca930` и его revert), если набор когда-нибудь станет пригоден.

**Files:**
- Create: `research/skull_stripping_benchmark/ms60_slice_thickness.csv`
- Modify: `research/skull_stripping_benchmark/select_sample.py`
- Test: `research/skull_stripping_benchmark/tests/test_select_sample.py`

**Interfaces:**
- Consumes: `classify_acquisition(acquisition_type, slice_thickness_mm)` — не меняется.
- Produces: `subject_acquisition_nifti(subject_dir, thickness_by_subject) -> (kind, source)`; `Arm` получает поле `thickness_table: Optional[str] = None`.

Заголовки NIfTI у всех 60 томов объявляют z-шаг 1.0 мм при 18–32 срезах, то есть потеряли настоящее значение; `MRAcquisitionType` в NIfTI не существует вовсе. Настоящая толщина T1 лежит в `Supplementary Table 2 for  sequence parameters .xlsx` рядом с набором: 3 мм у одного пациента, 3.5 у одного, 4 у одного, 4.5 у одного, 5 у 55, 6 у одного. Все ≥ 3.0, то есть набор целиком 2D — и это надо получить из таблицы, а не из заголовка, иначе правило запишет его в 3D.

- [ ] **Step 1: Выгрузить таблицу в CSV**

Два столбца, `subject,t1_slice_thickness_mm`, 60 строк, `Patient-N` в первом. В шапке файла — комментарий о происхождении: Supplementary Table 2 набора MS60, столбец «Slice Thickness» блока T1-w.

- [ ] **Step 2: Написать падающий тест**

```python
class TestNiftiAcquisition:
    def test_the_authors_table_decides_the_stratum_not_the_header(self, tmp_path):
        """Все 60 томов объявляют 1.0 мм при двух десятках срезов.

        Поверив заголовку, запасное правило по толщине записало бы весь
        набор в 3D — ровно наоборот.
        """
        (tmp_path / "Patient-1").mkdir()
        (tmp_path / "Patient-1" / "1-T1.nii").write_bytes(b"")

        kind, source = select_sample.subject_acquisition_nifti(
            tmp_path / "Patient-1", {"Patient-1": 5.0})

        assert kind == "2D"
        assert "1-T1.nii" in source

    def test_a_subject_missing_from_the_table_is_not_guessed(self, tmp_path):
        (tmp_path / "Patient-61").mkdir()
        (tmp_path / "Patient-61" / "1-T1.nii").write_bytes(b"")

        kind, _source = select_sample.subject_acquisition_nifti(
            tmp_path / "Patient-61", {})

        assert kind is None
```

- [ ] **Step 3: Прогнать и убедиться, что падает**

Run: `python -m pytest research/skull_stripping_benchmark/tests/test_select_sample.py -k NiftiAcquisition -v`
Expected: FAIL — `subject_acquisition_nifti` не существует

- [ ] **Step 4: Реализовать**

`subject_acquisition_nifti(subject_dir, thickness_by_subject)` ищет файл опорной модальности по маске `*-T1.nii`, берёт толщину по имени каталога субъекта и отдаёт `classify_acquisition(None, thickness)`. Отсутствие субъекта в таблице и отсутствие файла дают `(None, None)`. В `survey()` выбор между DICOM- и NIfTI-путём делается по наличию `arm.thickness_table`.

- [ ] **Step 5: Прогнать весь набор тестов бенчмарка**

Run: `python -m pytest research/skull_stripping_benchmark/tests/ -q`
Expected: PASS

- [ ] **Step 6: Коммит**

```bash
git add research/skull_stripping_benchmark/select_sample.py \
        research/skull_stripping_benchmark/ms60_slice_thickness.csv \
        research/skull_stripping_benchmark/tests/test_select_sample.py
git commit -m "feat(ss): брать стратум MS60 из таблицы параметров, а не из заголовка"
```

---

### Task 3: MS60 — конвертер в BIDS ❌ ОТМЕНЕНА

Отменена 25.12.2026 (Kate): MS60 исключён из §3.1. Причина выяснилась при
подготовке конвертера и конвертером не лечится.

**У всех 60 томов `qform_code = 0` и `sform_code = 0`.** По стандарту NIfTI
это означает, что пространственная информация отсутствует; матрица, которую
отдаёт nibabel, — её собственная подстановка из `pixdim`, то есть 1 мм
изотропно. Настоящая геометрия другая: срез 3–6 мм по таблице авторов, а в
плоскости при 512 отсчётах — доли миллиметра. Том «как записан» имеет размеры
512 × 512 × 19 мм, то есть полметра в ширину и два сантиметра в высоту.

Восстановить разрешение в плоскости не из чего: ни статья набора, ни оба
приложения его не приводят, а снимки собраны в **двадцати разных центрах**,
так что одного значения для всех не существует. Этап 05 регистрирует на
MNI152 по аффинной матрице, а §3.3 среди метрик требует объём мозга в
миллилитрах — величину, которая при выдуманном поле обзора была бы артефактом
допущения, а не измерением.

MosMed после Task 1 закрывает открытую руку РС сам: 38 субъектов из 43,
выборка 24 (2D 15 / 3D 9).

**Что стоит сохранить, если руку когда-нибудь вернут:** раскладка, которую
ждёт этап 05, — это `sub-<ID>/ses-<N>/anat/sub-<ID>_ses-<N>_<модальность>.nii.gz`,
где модальность берётся из канона пайплайна (`t1`, `t1c`, `t2`, `t2fl` в
`configs/lesion_types.yaml`), а **не** суффиксы стандарта BIDS (`T1w`, `T2w`,
`FLAIR`), как было ошибочно записано в первой редакции этого плана. Для РС
требуются `[t1, t2, t2fl]`, опорная — `t1`.

---

### Task 4: §3.1 статьи и DEVLOG

**Files:**
- Modify: `docs/papers/skull_stripping_comparison/paper_skeleton.md`
- Modify: `docs/papers/skull_stripping_comparison/paper_skeleton_ru.md`
- Modify: `research/skull_stripping_benchmark/DEVLOG.md`

- [ ] **Step 1: Заполнить таблицу §3.1 по четырём рукам**

UPENN-GBM (открытый, глиобластома, пул 207), проприетарный клинический ГБМ (342 субъекта одной поставки, пул 320 после распознавания), MosMed Sclerosis (открытый, РС, пул 38 из 43), проприетарный клинический РС — SibBMS (пул 81 из 82). Числа `<<n>>` заменить фактическими размерами выборки из манифеста: по 24 на руку, валидация 4–5 / тест 19–20.

- [ ] **Step 2: Дописать абзац о трёх рассмотренных и отклонённых публичных наборах РС**

MSLesSeg и Shifts раздаются уже без черепа — снимать в них нечего; у Shifts это сказано в README прямым текстом, MSLesSeg к тому же лежит на сетке MNI152 1 мм. MS60 несёт полную голову, но не несёт геометрии: `qform_code` и `sform_code` равны нулю у всех 60 томов, а разрешение в плоскости не документировано ни в статье, ни в приложениях при 20 центрах-источниках. Три набора, три разные причины — это наблюдение о пригодности публичных данных, и в статье оно уместно ровно как таковое, так же как уже записанное исключение BrainMaGe.

Отдельно отметить, что открытая рука РС держится на MosMed только благодаря правке распознавания модальности (Task 1): до неё набор давал ноль классифицированных субъектов при полностью исправных данных.

- [ ] **Step 3: Внести то же в английскую версию**

- [ ] **Step 4: Запись в DEVLOG**

Новая запись сверху: четыре руки, числа выборки, правка распознавания и её замер (0 → 38 из 43; защита отвергла 32 CSPINE и 28 VERTEBRALCRANIUM), и три ловушки — двойной экземпляр UPENN внутри клинической поставки, отсутствие геометрии у MS60 и маска `*-T1.nii`, которой отвечает сегментация очагов.

- [ ] **Step 5: Коммит**

```bash
git add docs/papers/skull_stripping_comparison/ research/skull_stripping_benchmark/DEVLOG.md
git commit -m "docs(ss): пять рук в §3.1, причины исключения MSLesSeg и Shifts"
```

---

### Task 5: Постконтрастный T1 без маркера (KI-101)

**Files:**
- Modify: `scripts/01_reorganize_folders.py` (`SeriesInfo` получает `series_time`; новый проход по сессии до того, как `group_by_date` сведёт серии к одной на модальность)
- Test: `test_stage01_unmarked_postcontrast.py` (корень)

**Interfaces:**
- Consumes: `SeriesInfo` (`modality`, `slice_thickness_mm`, `has_contrast`), `tech_meta` из `detect_modality`.
- Produces: `promote_unmarked_postcontrast(series: List[SeriesInfo]) -> List[SeriesInfo]` — возвращает список, в котором **не более одной** серии могла сменить `modality` с `t1` на `t1c`.

Измерено (KI-101): `FO01` несёт две серии `sT1W_3D_TFE` с одинаковым описанием и одинаковыми TR 7.58 / TE 3.48 в 09:31:10 и 09:48:04; `ME1` — `T1W_SE` в 15:40:48 и `sT1W_3D_ISO` в 15:51:35. `ContrastBolusAgent` пуст у всех, маркеров в тексте нет. 22 субъекта из 342 остались без t1c.

Эта задача **не зависит** от Task 1–4 и может делаться отдельной веткой от `main`: она про клинический путь, а не про бенчмарк.

- [ ] **Step 1: Написать падающий тест на продвижение**

```python
def test_the_later_of_two_matched_t1_series_becomes_t1c():
    """FO01: два `sT1W_3D_TFE`, одинаковые TR/TE, 09:31 и 09:48, без маркеров."""
    early = _series(modality="t1", series_time="093110", thickness=1.0)
    late = _series(modality="t1", series_time="094804", thickness=1.0)

    result = promote_unmarked_postcontrast([early, _series(modality="t2"), late])

    assert [s.modality for s in result if s.series_time == "094804"] == ["t1c"]
    assert [s.modality for s in result if s.series_time == "093110"] == ["t1"]
```

- [ ] **Step 2: Прогнать и убедиться, что падает**

Run: `python -m pytest test_stage01_unmarked_postcontrast.py -v`
Expected: FAIL — функции нет

- [ ] **Step 3: Написать падающие тесты на три случая, когда продвигать нельзя**

```python
def test_a_single_t1_series_is_never_promoted():
    """В исследовании без контраста последний T1 — просто T1."""
    result = promote_unmarked_postcontrast([_series(modality="t1", series_time="093110")])

    assert [s.modality for s in result] == ["t1"]


def test_an_existing_t1c_leaves_the_t1_series_alone():
    """Контраст уже распознан — догадка не нужна и только навредит."""
    series = [_series(modality="t1", series_time="0931"), _series(modality="t1", series_time="0948"),
              _series(modality="t1c", series_time="0955")]

    result = promote_unmarked_postcontrast(series)

    assert sorted(s.modality for s in result) == ["t1", "t1", "t1c"]


def test_two_t1_series_of_different_geometry_are_not_a_pair():
    """Разная толщина среза — это два разных протокола, а не до/после."""
    series = [_series(modality="t1", series_time="0931", thickness=1.0),
              _series(modality="t1", series_time="0948", thickness=5.0)]

    result = promote_unmarked_postcontrast(series)

    assert sorted(s.modality for s in result) == ["t1", "t1"]
```

- [ ] **Step 4: Прогнать и убедиться, что падают**

Run: `python -m pytest test_stage01_unmarked_postcontrast.py -v`
Expected: FAIL, все четыре

- [ ] **Step 5: Добавить `series_time` в `SeriesInfo` и в `tech_meta`**

`detect_modality` уже читает DICOM один раз и складывает `tech_meta`; взять оттуда `SeriesTime` (0008,0031). Поле по умолчанию `None`: набор без этого тега не должен ломать разбор.

- [ ] **Step 6: Реализовать `promote_unmarked_postcontrast`**

Продвигать ровно тогда, когда выполнено всё сразу: в сессии нет ни одной серии `t1c`; серий `t1` две или больше; у них совпадает толщина среза; у всех известно `series_time`. Повышается последняя по времени. Решение писать в журнал на уровне INFO с обоими временами и описаниями — догадка обязана быть видна, иначе её нельзя будет оспорить при разборе случая.

- [ ] **Step 7: Прогнать тесты этапа 01**

Run: `python -m pytest test_stage01_unmarked_postcontrast.py test_stage01_sequence_exclude.py test_stage01_derived_penalty.py scripts/test_reorganize_cxr_modality.py -v`
Expected: PASS

- [ ] **Step 8: Замерить на поставке**

Прогнать обход клинической руки заново. Записать, сколько из 22 субъектов получили t1c, и вручную проверить три продвинутые серии по контактному листу — контраст виден глазом.
Expected: FO и ME перестают быть почти полностью неопознанными; ни одного продвижения в исследовании, где t1c и так был

- [ ] **Step 9: Коммит**

```bash
git add scripts/01_reorganize_folders.py test_stage01_unmarked_postcontrast.py KNOWN_ISSUES.md
git commit -m "fix(stage01): распознавать постконтрастный T1 без маркера по порядку съёмки (KI-101)"
```
