# Обход четырёх рук — план реализации

> **Для агентных исполнителей:** ОБЯЗАТЕЛЬНЫЙ ПОД-НАВЫК: вести реализацию
> по этому плану задача за задачей через superpowers:subagent-driven-development
> (рекомендуется) или superpowers:executing-plans. Шаги размечены чекбоксами.

**Цель:** матрица «пять скалстрипперов × весь классифицируемый пул (~1119
субъектов)» на том входе, который инструмент получает в проде, плюс вторая
конфигурация HD-BET без TTA, консенсусный эталон по ней, таблица признаков для
ADD-5 и сверка с авторскими метриками по 527 общим субъектам.

**Архитектура:** субъекты подаются пайплайну фермами символьных ссылок, по одной
на руку, каждая собирается из одного или нескольких корней (клиническая рука
лежит в двух местах, полный UPENN — в каталоге загрузки TCIA); вход обхода
строит новый `native_space.py`, воспроизводящий продакшн-шаги этапа 05 до
стриппинга (reorient → N4 на копии ≤1 мм), потому что сам этап 05 их удаляет;
`run_tool_matrix.py` получает выбор пространства и конфигурации HD-BET.

**Технологии:** Python 3.12, nibabel, ANTsPy, SimpleITK, pytest. Прогон внутри
`brain-lesion-web:ss-research` на баргузине.

**Spec:** `docs/superpowers/specs/2026-12-29-four-arm-sweep-design.md`

## Global Constraints

- Клинические идентификаторы не попадают в репозиторий: манифесты, фермы,
  матрицы и логи живут в `/home/e.roppert/ss_experiment/`.
- **`from_dropbox` только для чтения** (`root:storage`, у группы нет записи).
  Ничего внутрь поставки не писать; KA117–KA152 лежат отдельно в
  `Med_test/KA_117_152`, ферма сводит оба корня.
- Полный UPENN — `nbia/nbia/manifest-1669766397961/UPENN-GBM` (630 субъектов).
  Рабочая копия из 207 в `from_dropbox/UPENN` больше не используется.
- **`docker exec -u uid:gid` не переносит дополнительные группы.** Каталог
  TCIA-загрузки имеет режим `drwxrwx--- root storage`; `e.roppert` состоит в
  `storage`, поэтому с хоста он читается, а изнутри контейнера с
  `-u 10012:10008` — нет, туда уехала только основная группа `users`. Для
  этапов 01→05 передавать `-u 10012:10010` либо монтировать каталог явно.
  Проверено 29.12 на сборщике ферм.
- Сборщику ферм контейнер не нужен: ему хватает stdlib, он работает на хосте.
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
2. **Одно имя субъекта в двух корнях клинической руки.** Поставка и
   `KA_117_152` сведены в одну ферму; совпадение имён нельзя разрешать молча,
   иначе один субъект тихо заслонит другого. Тест — в задаче 1.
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
- Потребляет: `select_sample.Arm` (путь руки относительно `--datasets-root`,
  глубина, исключения), расширенный полем `extra_roots: Tuple[str, ...]` для
  рук, лежащих в нескольких местах.
- Отдаёт: `build_farm(arm, datasets_root, farm_dir) -> List[Path]` — список
  созданных ссылок на **весь** классифицируемый пул руки; задача 4 запускает
  этап 01 по `farm_dir`.

- [ ] **Шаг 1: Падающий тест — рука из двух корней**

```python
def test_a_farm_gathers_an_arm_that_lives_in_two_places(tmp_path):
    """Клиническая рука: 85 субъектов KA в поставке плюс 33 рядом с ней,
    потому что `from_dropbox` принадлежит root и на запись закрыта."""
    (tmp_path / "dicom/KA/KA01").mkdir(parents=True)
    (tmp_path / "KA_117_152/KA117").mkdir(parents=True)
    arm = select_sample.Arm("dicom", "glioblastoma", 2,
                            extra_roots=("KA_117_152",))
    links = build_farms.build_farm(arm, tmp_path, tmp_path / "farm")
    assert sorted(p.name for p in links) == ["KA01", "KA117"]
```

- [ ] **Шаг 2: Прогнать, убедиться что падает**

Выполнить: `python -m pytest research/skull_stripping_benchmark/tests/test_build_farms.py -q`
Ожидается: FAIL, `ModuleNotFoundError: build_farms`

- [ ] **Шаг 3: Реализовать `build_farm(arm, datasets_root, farm_dir) -> List[Path]`**

Перечисляет каталоги субъектов на глубине `arm.depth` под
`datasets_root / arm.relative` и под каждым из `arm.extra_roots`, создаёт в
`farm_dir` символьную ссылку с именем субъекта. Столкновение имён между корнями —
`ValueError` с именем: молча взять один из двух значит потерять субъекта.
Существующую корректную ссылку переиспользует.

- [ ] **Шаг 4: Тесты остальных случаев Review Focus**

```python
def test_a_broken_link_in_the_farm_is_reported_not_skipped(tmp_path)
def test_an_existing_correct_link_is_reused(tmp_path)
def test_a_name_in_two_roots_is_refused_rather_than_silently_shadowed(tmp_path)
def test_loose_files_beside_the_subjects_are_not_linked(tmp_path)
```

- [ ] **Шаг 5: CLI `main()` — `--datasets-root --out --layout [--only]`**

Одна ферма на руку: `<out>/<dataset>/`. Печатает число ссылок по руке и
сверяет его с ожидаемым размером пула, чтобы недобор был виден сразу:
UPENN-GBM 630, clinical-GBM ~370, MosMed-MS 43, clinical-MS 82.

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
  — умолчание функции `LPS`, но обе рабочие машины настроены на **`LAS`**,
  поэтому ориентация берётся из живого конфига, а не из умолчания;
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

Порядок строго продакшн-овый: `process_subject_reorient` в ориентацию из конфига, затем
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

- [ ] **Шаг 1: Проверить доступ и проход по ссылкам**

Две проверки на ферме из трёх ссылок, до большого прогона:

1. контейнер **читает** цель ссылки (группа `storage`, см. Global Constraints) —
   иначе весь UPENN отвалится по `PermissionError`;
2. этап 01 **идёт по ссылкам**, а не видит пустоту.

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
- этапы: `01`, `03`, `04`, `05` включены; `02` (метаданные) выключен, как в
  проде; `06`, `07`, `08` выключены.

Этап 04 включён намеренно, хотя обходу сам по себе не нужен. Его восемь метрик
(SNR, CNR, EFC, FBER, резкость градиента, дисперсия интенсивности, коэффициент
вариации, анизотропия вокселя) — единственный источник признаков входного
снимка для ADD-5 («какие характеристики предсказывают победителя») и для
рантайм-роутера Этапа 7. Цена измерена на сентябрьском прогоне UPENN: **3 мин
47 с на 207 субъектов**, то есть около двух минут на наши 96. Тяжёл он по
пиковой RAM, а не по времени; `workers: 6` под контейнер уже подобраны, менять
их нельзя (KI-042).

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

Ожидается: субъекты руки доходят до `transformations/*_to_atlas.mat`; недобор
против ожидаемого размера пула (630 / ~370 / 43 / 82) виден в сводке, а не
только в логе.

- [ ] **Шаг 4: Сверить число субъектов с манифестом**

Сверять надо не только счёт, но и **соответствие имён**: этап 01 выдаёт
`sub-XXX`, манифест хранит исходные имена, связь — в
`bids_organized/dataset_mapping.json`. Без этой сверки §4 говорил бы о
субъектах, которых в выборке нет.

Ожидается: число субъектов в прогоне совпадает с числом ссылок в ферме;
каждое исходное имя находится в `dataset_mapping.json`; каждый не дошедший
субъект — с причиной в логе, а не молча. Ожидаемые потери известны заранее и
не должны удивлять: 3 из 342 клинических без опорной модальности и 5 из 43
MosMed (опрос 28.12), по UPENN на полном наборе потери неизвестны — копия
богаче рабочей, и это первый прогон по ней.

- [ ] **Шаг 5: Вернуть владельца**

```bash
docker run --rm -v /home:/home --entrypoint chown brain-lesion-web:ss-research \
  -R 1000:1000 /home/e.roppert/ss_experiment/sweep
```

---

### Task 5: Нативные объёмы, матрица, консенсус (операция, баргузин)

- [ ] **Шаг 1: Построить нативные объёмы**

Ожидается: по одному файлу на субъекта в `sweep/heads_native/`, число совпадает
с числом субъектов, дошедших до этапа 05.

- [ ] **Шаг 2: Прогнать матрицу**

Пять инструментов плюс `hdbet_notta`, `--space native`. Измеренная стоимость:
0.5 + 2.9 + 4.2 + 4.6 + 41.4 + 7.0 ≈ **60 с на субъекта**, то есть около
**19 часов** на весь пул. По одной руке за раз.
Ожидается: шесть строк на субъекта, пустых `seconds` ноль.

- [ ] **Шаг 3: `analyze_matrix.py`**

Ожидается: `consensus_dsc.csv` по тем же парам «субъект × инструмент».

- [ ] **Шаг 4: Сводка по рукам и инструментам**

Ожидается: медиана и худший случай DSC по каждой паре «рука × инструмент»;
отдельно сравнение `hdbet` против `hdbet_notta` по обеим нозологиям — это
закрывает вопрос, оставленный открытым в KI-102.

- [ ] **Шаг 5: Таблица «признаки → победитель» для ADD-5**

Склейка на субъекта: восемь метрик этапа 04 плюс вид сбора и тип поражения из
манифеста выборки, и метка — какой инструмент выиграл по консенсусному DSC.
Это **вход** анализа характеристик, не сам анализ: обход отвечает за сбор, а
ADD-5 — за вопрос, есть ли в этих признаках сигнал.

Ожидается: по строке на субъекта, ни одного пропуска в признаках.

На полном пуле (~1119) предиктор уже осмысленно обучать, и это главная причина,
по которой выборку расширили: 96 наблюдений против десяти признаков
переобучились бы. Но **обучение — не часть обхода**: обход собирает, ADD-5
отвечает, есть ли сигнал, роутер строится Этапом 7 на этих же данных.

- [ ] **Шаг 6: Сверка с авторской таблицей**

527 субъектов пересекаются (200 UPENN из 207 прежней копии — на полном наборе
все 247 авторских внутри; 327 клинических, плюс KA117–KA152 после переноса).
Сопоставить объём маски по парам «субъект × инструмент» для четырёх общих
инструментов (BET, DeepBET, HD-BET, SynthStrip; `mni_mask` у автора нет).

Ожидается: распределение расхождений объёма. **Оговорка в отчёте обязательна:**
авторские маски в MNI152 1 мм, наши в нативном пространстве, поэтому идеального
совпадения не ждём — ищем грубые расхождения, означающие, что один из двух
пайплайнов на этом субъекте сломан, а не разницу от ресемплинга.

---

### Task 6: Статья и записи

**Файлы:**
- Изменить: `docs/papers/skull_stripping_comparison/paper_skeleton_ru.md`,
  `paper_skeleton.md`, `research/skull_stripping_benchmark/DEVLOG.md`,
  `KNOWN_ISSUES.md`

- [ ] **Шаг 1: §3.5 — вход обхода**

Переписать: нативный объём после reorient в ориентацию из конфига (на обеих машинах `LAS`) и N4 на копии ≤1 мм, то есть
то, что этап 05 передаёт стрипперу с 14.10.2026. Сказать, что прежняя матрица
на двенадцати субъектах относится к атласному пространству и потому с новой не
сопоставима.

- [ ] **Шаг 2: §4.1–4.4 из данных**

- [ ] **Шаг 3: §3.1 — когорта вместо выборки**

Переписать: §3.1 больше не выборка по 24 на руку, а весь классифицируемый пул
(~1119). Сказать прямым текстом про **перекос** — ГБМ 1000 против РС 119, то
есть 10.6 % — и про то, на каком знаменателе считается ADD-3. Плюс оговорка:
входные объёмы обхода построены с однопоточным ITK и повторимы, прод работает
многопоточно и повторимости не даёт.

- [ ] **Шаг 4: §3.1 — внешняя сверка**

Абзац про сопоставление с метриками по 610 субъектам, полученными извне: что
сошлось, что нет, и оговорка про разные пространства.

- [ ] **Шаг 5: KNOWN_ISSUES — дефект seed (отдельная запись)**

`random_seed` передаётся этапом 05 с умолчанием 42 и при многопоточном ITK не
фиксирует ничего: два прогона на `sub-038` разошлись на 9.13 мм по сдвигу.
`ANTS_RANDOM_SEED=42` сам по себе тоже не помогает (7.75 мм). Фиксирует только
`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`, ценой 4.8 с → 48 с. Это дефект прода,
а не исследования: клинические прогоны сейчас невоспроизводимы.

- [ ] **Шаг 6: DEVLOG — запись о прогоне**

- [ ] **Шаг 7: Коммит**
