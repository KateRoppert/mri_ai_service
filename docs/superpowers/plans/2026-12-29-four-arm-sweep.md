# Обход четырёх рук — план реализации

> **Для агентных исполнителей:** ОБЯЗАТЕЛЬНЫЙ ПОД-НАВЫК: вести реализацию
> по этому плану задача за задачей через superpowers:subagent-driven-development
> (рекомендуется) или superpowers:executing-plans. Шаги размечены чекбоксами.

**Цель:** матрица «пять скалстрипперов × 96 субъектов выборки §3.1» на том
входе, который инструмент получает в проде, плюс вторая конфигурация HD-BET без
TTA, и консенсусный эталон по ней.

**Архитектура:** отбор субъектов — фермы символьных ссылок, по одной на руку;
вход обхода строит новый `native_space.py`, воспроизводящий продакшн-шаги
этапа 05 до стриппинга (reorient → N4 на копии ≤1 мм), потому что сам этап 05
их удаляет; `run_tool_matrix.py` получает выбор пространства и конфигурации
HD-BET.

**Технологии:** Python 3.12, nibabel, ANTsPy, SimpleITK, pytest. Прогон внутри
`brain-lesion-web:ss-research` на баргузине.

**Spec:** `docs/superpowers/specs/2026-12-29-four-arm-sweep-design.md`

## Global Constraints

- Клинические идентификаторы не попадают в репозиторий: манифесты, фермы,
  матрицы и логи живут в `/home/e.roppert/ss_experiment/`.
- Тесты пишут только в `tmp_path`. Новые тесты — в
  `research/skull_stripping_benchmark/tests/`, не в корневую `tests/`.
- Прод не трогаем. `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1` передаётся
  переменной окружения конкретному прогону, в конфиги не прописывается.
- Контейнер запускать с `--entrypoint`: у образа ENTRYPOINT
  `python3 backend/app.py`, иначе команда уходит ему аргументом.
- Веса HD-BET смонтированы в `/root/hd-bet_params`, `/root` — режим 700:
  контейнер идёт от root, результаты после прогона `chown -R 1000:1000`.
- На баргузине стек поднимать только с `docker-compose.barguzin.yml`.
- Коммит и push — только по явной просьбе Kate.

## Review Focus

Входные классы, которые spec подразумевает, но тесты задач не покрывают —
по убыванию вероятности укусить:

1. **Битая символьная ссылка в ферме** (цель переехала или удалена): этап 01
   обязан сказать об этом, а не пропустить субъекта молча — ферма короче
   ожидаемой читается как успех. Тест — в задаче 1.
2. **Идентификатор манифеста не совпадает с именем каталога** в когорте
   (MosMed выдаёт `EXCELMR1_GB1_anon`, клиника — `BO-106`): сборщик ферм
   обязан отказаться с именем субъекта, а не создать ферму из 23 ссылок.
   Тест — в задаче 1.
3. **У субъекта больше одной сессии.** Манифест — на субъекта, не на сессию.
   Правило: берём **первую сессию по сортировке** и записываем её в CSV;
   молчаливый выбор «какой-нибудь» сделал бы §4 невоспроизводимым. Тест — в
   задаче 2.
4. **Том, у которого все оси уже грубее 1 мм**: `max_spacing_mm` не должен
   ничего уточнять, иначе маска поедет относительно прода. Тест — в задаче 2.
5. **Строка `hdbet_notta` против уже лежащей `hdbet`** в той же матрице: ключ
   слияния `(subject, session, tool)`, и перепутанные имена инструментов
   перетирают чужие результаты — так однажды уже пропал весь набор при
   добавлении deepbet. Тест — в задаче 3.

---

### Task 1: Сборщик ферм символьных ссылок

**Файлы:**
- Создать: `research/skull_stripping_benchmark/build_farms.py`
- Тест: `research/skull_stripping_benchmark/tests/test_build_farms.py`

**Интерфейсы:**
- Потребляет: `select_sample.DATASETS_FULL`, `select_sample.Arm` (путь руки
  относительно `--datasets-root`, глубина, исключения).
- Отдаёт: `build_farm(rows, arm, datasets_root, farm_dir) -> List[Path]` —
  список созданных ссылок; задача 4 запускает этап 01 по `farm_dir`.

- [ ] **Шаг 1: Падающий тест — отказ при ненайденном субъекте**

```python
def test_a_subject_the_cohort_does_not_hold_is_refused_by_name(tmp_path):
    """Ферма короче ожидаемой читается как успех: 23 ссылки вместо 24 нигде
    не всплывут до самого §4."""
    cohort = tmp_path / "cohort"; (cohort / "BO-106").mkdir(parents=True)
    with pytest.raises(ValueError, match="BO-999"):
        build_farms.build_farm([{"subject_id": "BO-106"}, {"subject_id": "BO-999"}],
                               ARM, tmp_path, tmp_path / "farm")
```

- [ ] **Шаг 2: Прогнать, убедиться что падает**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/test_build_farms.py -q`
Ожидается: FAIL, `ModuleNotFoundError: build_farms`

- [ ] **Шаг 3: Реализовать `build_farm(rows, arm, datasets_root, farm_dir) -> List[Path]`**

Ищет каталог субъекта на глубине `arm.depth` под `datasets_root / arm.relative`,
создаёт в `farm_dir` символьную ссылку с именем субъекта. Отсутствие —
`ValueError` с именем. Существующую корректную ссылку переиспользует.

- [ ] **Шаг 4: Тесты остальных случаев Review Focus 1–2**

```python
def test_a_broken_link_in_the_farm_is_reported_not_skipped(tmp_path)
def test_an_existing_correct_link_is_reused(tmp_path)
def test_the_farm_holds_exactly_the_manifest_subjects(tmp_path)
```

- [ ] **Шаг 5: CLI `main()` — `--manifest --datasets-root --out --layout`**

Одна ферма на руку: `<out>/<dataset>/`. Печатает число ссылок по руке.

- [ ] **Шаг 6: Прогнать весь набор бенчмарка**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/ -q`
Ожидается: PASS, прежние 60 тестов плюс новые.

- [ ] **Шаг 7: Коммит**

```bash
git add research/skull_stripping_benchmark/build_farms.py \
        research/skull_stripping_benchmark/tests/test_build_farms.py
git commit -m "feat(ss): фермы символьных ссылок на 96 субъектов выборки"
```

---

### Task 2: `native_space.py` — вход обхода

**Файлы:**
- Создать: `research/skull_stripping_benchmark/native_space.py`
- Тест: `research/skull_stripping_benchmark/tests/test_native_space.py`

**Интерфейсы:**
- Потребляет: `preprocessing_steps.reorient.process_subject_reorient(subject_dir, output_dir, modalities, target_orientation="LPS")`
  и `preprocessing_steps.bias_correction.process_subject_bias_correction(subject_dir, output_dir, modalities, params, temp_dir=None, max_spacing_mm=None)`.
  Оба принимают **каталог `anat`** и выводят в BIDS-зеркало.
- Отдаёт: `native_head(run_dir, subject, session, out_dir, config_path, modality="t1") -> Path`
  — задача 5 передаёт результат в `run_tool_matrix.py`.

- [ ] **Шаг 1: Падающий тест — грубый том не уточняется**

```python
def test_a_volume_already_coarser_than_the_limit_keeps_its_grid(tmp_path):
    """Прод зовёт N4 с max_spacing_mm = max_registration_spacing_mm (1.0):
    тонкие оси огрубляются до 1 мм, грубые остаются. Уточнение сдвинуло бы
    маску относительно прода."""
    head = native_space.native_head(..., )
    assert nib.load(head).header.get_zooms()[:3] == pytest.approx((1.0, 1.0, 5.0))
```

- [ ] **Шаг 2: Прогнать, убедиться что падает**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/test_native_space.py -q`
Ожидается: FAIL, `ModuleNotFoundError: native_space`

- [ ] **Шаг 3: Реализовать `native_head(...) -> Path`**

Порядок строго продакшн-овый: `process_subject_reorient` в LPS, затем
`process_subject_bias_correction` с `max_spacing_mm` из
`steps.registration.params.max_registration_spacing_mm` живого конфига
(умолчание 1.0). Параметры N4 — из `steps.bias_correction.params` того же
конфига, не из копии. Результат — `<out_dir>/<subject>_<session>_<modality>.nii.gz`,
существующий файл переиспользуется (как `prepare_head` сейчас).

- [ ] **Шаг 4: Тест выбора сессии (Review Focus 3)**

```python
def test_the_first_session_in_sort_order_is_the_one_measured(tmp_path)
def test_the_chosen_session_is_returned_so_the_csv_can_record_it(tmp_path)
```

- [ ] **Шаг 5: Тест переиспользования и отсутствия входа**

```python
def test_an_existing_head_is_not_rebuilt(tmp_path)
def test_a_missing_reference_modality_raises_with_the_path(tmp_path)
```

- [ ] **Шаг 6: Прогнать набор**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/ -q`
Ожидается: PASS

- [ ] **Шаг 7: Коммит**

```bash
git commit -m "feat(ss): native_space.py воспроизводит вход стриппера этапа 05"
```

---

### Task 3: `run_tool_matrix.py` — пространство и конфигурации HD-BET

**Файлы:**
- Изменить: `research/skull_stripping_benchmark/run_tool_matrix.py`
- Тест: `research/skull_stripping_benchmark/tests/test_run_tool_matrix.py`

**Интерфейсы:**
- Потребляет: `native_space.native_head` (задача 2).
- Отдаёт: CSV с новым столбцом `space` и значениями `tool` из
  `{bet, deepbet, hdbet, hdbet_notta, mni_mask, synthstrip}`.

- [ ] **Шаг 1: Падающий тест — имена инструментов не сталкиваются**

```python
def test_the_no_tta_run_is_a_row_of_its_own_not_an_overwrite(tmp_path):
    """Ключ слияния — (subject, session, tool). При добавлении deepbet
    перепутанный ключ однажды стёр всю матрицу; спасли только маски на диске."""
    write_csv(csv, [row("sub-001", "hdbet"), row("sub-001", "hdbet_notta")])
    assert len(list(csv.DictReader(csv.open()))) == 2
```

- [ ] **Шаг 2: Прогнать, убедиться что падает**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/test_run_tool_matrix.py -q`
Ожидается: FAIL — столбца `space` нет, `hdbet_notta` не порождается.

- [ ] **Шаг 3: Добавить `--space {atlas,native}` (умолчание `native`) и `--hdbet-tta {on,off,both}` (умолчание `both`)**

`native` зовёт `native_space.native_head`, `atlas` — прежний `prepare_head`.
При `both` HD-BET прогоняется дважды: `disable_tta` False и True, вторая строка
под именем `hdbet_notta`. `space` пишется в каждую строку.

- [ ] **Шаг 4: Список субъектов без каскадных трасс**

`subjects_from_traces` читает `*.json` каскадного прогона, которых у обхода
нет: траса появляется только после стриппинга в проде, а обход как раз его и
измеряет. Добавить `subjects_from_run(run_dir, modality="t1")`, перечисляющий
`run_dir/nifti/sub-*/ses-*/anat/*_<modality>.nii.gz`, и выбирать источник по
`--space`: `native` — из прогона, `atlas` — из трасс, как прежде.

```python
def test_subjects_come_from_the_run_when_there_are_no_traces(tmp_path)
def test_a_subject_without_the_reference_modality_is_skipped_with_a_line(tmp_path)
```

- [ ] **Шаг 5: Тесты CLI и столбцов**

```python
def test_the_column_order_is_fixed_so_the_csv_stays_diffable()
def test_an_unknown_space_is_refused_rather_than_defaulted()
def test_hdbet_tta_off_alone_produces_only_the_notta_row()
```

- [ ] **Шаг 6: Прогнать набор**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/ -q`
Ожидается: PASS

- [ ] **Шаг 7: Коммит**

```bash
git commit -m "feat(ss): выбор пространства и обе конфигурации HD-BET в матрице"
```

---

### Task 4: Этапы 01→05 по четырём фермам (операция, баргузин)

**Файлы:** ничего в репозитории; выход в `/home/e.roppert/ss_experiment/sweep/`.

**Интерфейсы:** потребляет фермы задачи 1; отдаёт `run_dir` на руку с
`nifti/`, `transformations/` и `bids_organized/dataset_mapping.json`.

- [ ] **Шаг 1: Проверить, что этап 01 идёт по символьным ссылкам**

Выполнить на одной ферме из трёх ссылок, до большого прогона.
Ожидается: в `bids_organized` три субъекта, не ноль.

- [ ] **Шаг 2: Рантайм-конфиг на руку**

Копия `pipeline_config.yaml` в `sweep/configs/<dataset>.yaml`, в ней меняются
только:

- `general.input_dir` — ферма руки,
- `general.root_output_dir` — `sweep/<dataset>/`,
- `general.lesion_type` — `glioblastoma` для двух ГБМ-рук,
  `multiple_sclerosis` для двух РС-рук (от него зависят обязательные
  модальности и completeness),
- `general.max_subjects: null`,
- этапы: `01`, `03`, `05` включены; `02` (метаданные) выключен, как в проде;
  `04` (оценка качества) выключен — обходу он не нужен, а по RAM он самый
  тяжёлый; `06`, `07`, `08` выключены.

Ожидается: `python -c "import yaml; yaml.safe_load(...)"` читает каждый из
четырёх без ошибок, и `utils.config_loader` их принимает.

- [ ] **Шаг 3: Прогон по рукам, однопоточный ITK**

```bash
docker run --rm --gpus all --entrypoint python \
  -e ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 \
  -v /home:/home -v /mnt/datastorage:/mnt/datastorage \
  brain-lesion-web:ss-research orchestrator.py \
    --config /home/e.roppert/ss_experiment/sweep/configs/<dataset>.yaml
```

По одной руке за раз: при падении видно, какая когорта его вызвала, и не
теряется работа по остальным. РС-руки идут последними — среди SibBMS есть
сессии 3D 0.35 мм, на которых этап 05 уже падал по памяти (KI-042, `e8ceffc1`).

Ожидается: 24 субъекта на руку доходят до `transformations/*_to_atlas.mat`.

- [ ] **Шаг 4: Сверить число субъектов с манифестом**

Сверять надо не только счёт, но и **соответствие имён**: этап 01 выдаёт
`sub-XXX`, манифест хранит исходные имена, связь — в
`bids_organized/dataset_mapping.json`. Без этой сверки §4 говорил бы о
субъектах, которых в выборке нет.

Ожидается: 96 из 96, каждое исходное имя манифеста находится в отображении;
каждый не дошедший субъект — с причиной в логе, а не молча.

- [ ] **Шаг 5: Вернуть владельца**

```bash
docker run --rm -v /home:/home --entrypoint chown brain-lesion-web:ss-research \
  -R 1000:1000 /home/e.roppert/ss_experiment/sweep
```

---

### Task 5: Нативные объёмы, матрица, консенсус (операция, баргузин)

- [ ] **Шаг 1: Построить 96 нативных объёмов**

Ожидается: 96 файлов в `sweep/heads_native/`, по одному на субъекта.

- [ ] **Шаг 2: Прогнать матрицу**

Пять инструментов плюс `hdbet_notta`, `--space native`. Оценка времени: около
25 с на субъекта, то есть порядка 40 минут.
Ожидается: 576 строк (96 × 6), пустых `seconds` ноль.

- [ ] **Шаг 3: `analyze_matrix.py`**

Ожидается: `consensus_dsc.csv` на 576 строк.

- [ ] **Шаг 4: Сводка по рукам и инструментам**

Ожидается: медиана и худший случай DSC по каждой паре «рука × инструмент»;
отдельно сравнение `hdbet` против `hdbet_notta` по обеим нозологиям — это
закрывает вопрос, оставленный открытым в KI-102.

---

### Task 6: Статья и записи

**Файлы:**
- Изменить: `docs/papers/skull_stripping_comparison/paper_skeleton_ru.md`,
  `paper_skeleton.md`, `research/skull_stripping_benchmark/DEVLOG.md`,
  `KNOWN_ISSUES.md`

- [ ] **Шаг 1: §3.5 — вход обхода**

Переписать: нативный объём после reorient в LPS и N4 на копии ≤1 мм, то есть
то, что этап 05 передаёт стрипперу с 14.10.2026. Сказать, что прежняя матрица
на двенадцати субъектах относится к атласному пространству и потому с новой не
сопоставима.

- [ ] **Шаг 2: §4.1–4.4 из данных**

- [ ] **Шаг 3: §3.1 — оговорка о воспроизводимости входа**

Входные объёмы обхода построены с однопоточным ITK и повторимы; прод работает
многопоточно и повторимости не даёт.

- [ ] **Шаг 4: KNOWN_ISSUES — дефект seed (отдельная запись)**

`random_seed` передаётся этапом 05 с умолчанием 42 и при многопоточном ITK не
фиксирует ничего: два прогона на `sub-038` разошлись на 9.13 мм по сдвигу.
`ANTS_RANDOM_SEED=42` сам по себе тоже не помогает (7.75 мм). Фиксирует только
`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`, ценой 4.8 с → 48 с. Это дефект прода,
а не исследования: клинические прогоны сейчас невоспроизводимы.

- [ ] **Шаг 5: DEVLOG — запись о прогоне**

- [ ] **Шаг 6: Коммит**
