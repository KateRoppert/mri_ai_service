# Туберкулёз: классификация рентгенограмм — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Туберкулёз становится третьим типом поражения: прогон DICOM → вердикт с вероятностью, видимый в интерфейсе.

**Architecture:** Выполняются этапы 01 → 03 → 06, остальные выключены типом поражения. Классификация живёт в отдельном сервисе `service-tb-clf` на `ServiceBase`; `/predict` возвращает блок `classification` вместо `mask_path`, и этап 06 ветвится по наличию ключа. Каппа не затрагивается: нумерация локальная, выгрузки нет.

**Tech Stack:** Python 3.12, Quart (`ServiceBase`), PyTorch CPU, `transformers` (`microsoft/rad-dino`), scikit-learn (логистическая голова), FastAPI, React 19 + Ant Design, pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-tuberculosis-classification-design.md`

## Global Constraints

- Порог классификации берётся из манифеста сервиса, значение по умолчанию `0.5`. В коде не зашивать.
- `stage_number` сохраняет глобальный смысл: 01 → 1, 03 → 2, 06 → 5. Валидацию `ge=1, le=7` в `backend/models.py:374` и создание семи строк `StageExecution` в `backend/database.py:194` не менять.
- Ни один шаг не меняет поведение для `glioblastoma` и `multiple_sclerosis`.
- Заглушек нет: неприменимые этапы и панели отсутствуют, а не изображаются.
- Веса монтируются только для чтения; скачивание при сборке образа запрещено.
- Тесты пишут только в `tmp_path`, никогда в рабочие конфиги и не в корень репозитория.
- Клинические данные (`data/`, `services/tb-clf/{weights,data,venv}`) в гит не идут.
- Демонстрация идёт на рабочем ноутбуке: `docker-compose.barguzin.yml` не правится.
- Коммит и push — только по явной просьбе владельца.

## Review Focus

1. **Прогон ТБ без сессии Каппы** (Каппа недоступна или вход пропущен): нумерация обязана остаться локальной и не обращаться к сети — покрыто тестом в задаче 5.
2. **DICOM с `Modality`, которой нет в `dicom_modality_map`** (например `CT` под типом `tuberculosis`): серия не должна молча получить `cxr`; ожидается отсутствие модальности и неполная сессия — тест в задаче 2.
3. **Две серии CR в одной сессии**: вторая уходит в `excluded_series` (тест в задаче 2), а вердикт обязан называть файл, по которому получен (`source_file`, тесты в задачах 6 и 7).
4. **Сервис не поднят**: этап 06 обязан завершиться ошибкой и не создавать файл вердикта — тест в задаче 7.
5. **Прогон глиобластомы после всех правок**: набор этапов, входные каталоги и ответ `/predict` неизменны — тест в задачах 3 и 4.

---

## Структура файлов

| Файл | Ответственность |
|---|---|
| `configs/lesion_types.yaml` | реестр типов: `pipeline_stages`, `dicom_modality_map`, `kappa_labels` |
| `utils/lesion_type_registry.py` *(создать)* | чтение новых полей; единственное место, знающее их имена |
| `scripts/01_reorganize_folders.py` | модальность из тега `Modality`, когда задана карта |
| `utils/config_loader.py` | входной каталог этапа 06 для типов без этапа 05 |
| `backend/pipeline_manager.py` | принудительный набор этапов в runtime-конфиге |
| `backend/app.py` | `intends_upload=False`, терминальный статус выгрузки, вердикт в ответе |
| `scripts/06_segmentation.py` | ветвление `mask_path` / `classification`, запись JSON |
| `services/tb-clf/manifest.yaml` *(создать)* | возможности, классы, порог |
| `services/tb-clf/src/service_server.py` *(создать)* | `TbClfService(ServiceBase)` |
| `services/tb-clf/Dockerfile` *(создать)* | CPU-торч + transformers |
| `configs/services.yaml`, `docker-compose.yml` | регистрация сервиса, порт 5002, профиль `full` |
| `frontend/src/components/StageProgress.jsx` | подпись номера по позиции |
| `frontend/src/components/TbVerdict.jsx` *(создать)* | плашка вердикта |
| `frontend/src/components/NIfTIViewer.jsx` | плашка вместо панелей маски для ТБ |

---

## Задача 1: Реестр типа поражения

**Files:**
- Modify: `configs/lesion_types.yaml`
- Create: `utils/lesion_type_registry.py`
- Test: `utils/test_lesion_type_registry.py`

**Interfaces:**
- Produces: `pipeline_stages(lesion_type: str) -> list[int]` (номера скриптов, по умолчанию `[1, 3, 4, 5, 6, 7, 8]`); `dicom_modality_map(lesion_type: str) -> dict[str, str]` (пусто, если не задана); `uploads_to_kappa(lesion_type: str) -> bool` (ложь при пустом `kappa_labels`).

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_tuberculosis_runs_three_stages():
    assert pipeline_stages("tuberculosis") == [1, 3, 6]

def test_mri_types_keep_the_full_pipeline():
    assert pipeline_stages("glioblastoma") == [1, 3, 4, 5, 6, 7, 8]

def test_modality_map_only_for_tuberculosis():
    assert dicom_modality_map("tuberculosis") == {"CR": "cxr", "DX": "cxr"}
    assert dicom_modality_map("glioblastoma") == {}

def test_tuberculosis_does_not_upload():
    assert uploads_to_kappa("tuberculosis") is False
    assert uploads_to_kappa("glioblastoma") is True
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `source venv/bin/activate && python -m pytest utils/test_lesion_type_registry.py -q`
Expected: FAIL, `ModuleNotFoundError: utils.lesion_type_registry`

- [ ] **Шаг 3: Добавить тип в `configs/lesion_types.yaml`**

Блок `tuberculosis` с `required_modalities: [cxr]`, `reference_modality: cxr`, `dicom_modality_map: {CR: cxr, DX: cxr}`, `pipeline_stages: [1, 3, 6]`, `reports: [classification]`, `kappa_labels: []`. МРТ-типам добавить `pipeline_stages: [1, 3, 4, 5, 6, 7, 8]` явно, чтобы значение по умолчанию не было единственным источником правды.

- [ ] **Шаг 4: Реализовать три функции в `utils/lesion_type_registry.py`**

Читают `configs/lesion_types.yaml` через существующий загрузчик. Незнакомый тип поражения — `KeyError` с перечислением известных: молча вернуть значение по умолчанию значит дать прогон не по тому конвейеру.

- [ ] **Шаг 5: Убедиться, что тест проходит**

Run: `python -m pytest utils/test_lesion_type_registry.py -q`
Expected: PASS

- [ ] **Шаг 6: Проверить, что существующий тест меток не сломан**

Run: `python -m pytest utils/ scripts/test_lesion_types_labels.py -q` (путь уточнить `git ls-files | grep lesion_types_labels`)
Expected: PASS — пустой `kappa_labels` у ТБ не должен ломать сверку с манифестами сегментации.

---

## Задача 2: Модальность из тега DICOM

**Files:**
- Modify: `scripts/01_reorganize_folders.py` (метод `detect_modality`, строка 233)
- Test: `scripts/test_reorganize_cxr_modality.py`

**Interfaces:**
- Consumes: `dicom_modality_map` из задачи 1.
- Produces: `detect_modality` при заданной карте возвращает `("cxr", <описание>, <подробности>)`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_cr_series_without_description_becomes_cxr(tmp_path):
    series = _write_dicom(tmp_path, modality="CR", series_description="")
    modality, _desc, _info = _checker("tuberculosis").detect_modality(series)
    assert modality == "cxr"

def test_unmapped_modality_is_not_guessed(tmp_path):
    series = _write_dicom(tmp_path, modality="CT", series_description="")
    modality, _desc, _info = _checker("tuberculosis").detect_modality(series)
    assert modality is None

def test_mri_detection_is_untouched(tmp_path):
    series = _write_dicom(tmp_path, modality="MR", series_description="ax t1 mprage")
    modality, _desc, _info = _checker("glioblastoma").detect_modality(series)
    assert modality == "t1"

def test_second_cr_series_is_excluded_not_lost_silently(tmp_path):
    """Две серии CR в одной сессии: в слот идёт одна, вторая — в отчёт."""
    _write_dicom(tmp_path / "s1", modality="CR", series_description="")
    _write_dicom(tmp_path / "s2", modality="CR", series_description="")
    report = _organize(tmp_path, lesion_type="tuberculosis")
    assert len(report["excluded_series"]) == 1
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest scripts/test_reorganize_cxr_modality.py -q`
Expected: FAIL — `cxr` не определяется, у CT возвращается не `None`

- [ ] **Шаг 3: Добавить ветку в `detect_modality`**

Если `dicom_modality_map(lesion_type)` не пуста, модальность берётся **только** из тега `Modality` через эту карту, и при отсутствии значения в карте возвращается `None`. Сопоставление по `ProtocolName`/`SeriesDescription` и `_detect_by_technical_params` для таких типов не выполняются: описания у рентгенограмм пусты, а МРТ-эвристики на них дают ложные срабатывания.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `python -m pytest scripts/test_reorganize_cxr_modality.py -q`
Expected: PASS

- [ ] **Шаг 5: Прогнать весь набор этапа 01**

Run: `python -m pytest scripts/ -q`
Expected: PASS

---

## Задача 3: Набор этапов задаётся типом поражения

**Files:**
- Modify: `backend/pipeline_manager.py` (`create_runtime_config`, строка 213; `create_runtime_config_from_snapshot`, строка 296)
- Test: `backend/test_pipeline_manager_stage_set.py`

**Interfaces:**
- Consumes: `pipeline_stages` из задачи 1.
- Produces: runtime-конфиг, где `stages.*.enabled` соответствует списку типа.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_tuberculosis_enables_only_three_stages(tmp_path):
    cfg = _runtime_config(tmp_path, lesion_type="tuberculosis")
    enabled = [n for n, s in cfg["stages"].items() if s["enabled"]]
    assert enabled == ["stage_01_reorganize", "stage_03_convert",
                       "stage_06_segmentation"]

def test_glioblastoma_stage_set_is_unchanged(tmp_path):
    cfg = _runtime_config(tmp_path, lesion_type="glioblastoma")
    assert cfg["stages"]["stage_05_preprocessing"]["enabled"] is True
    assert cfg["stages"]["stage_08_anatomical_analysis"]["enabled"] is True

def test_snapshot_path_applies_the_same_set(tmp_path):
    cfg = _runtime_config_from_snapshot(tmp_path, lesion_type="tuberculosis")
    assert cfg["stages"]["stage_05_preprocessing"]["enabled"] is False
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest backend/test_pipeline_manager_stage_set.py -q`
Expected: FAIL — включены все этапы из `pipeline_config.yaml`

- [ ] **Шаг 3: Выставлять `enabled` по типу поражения в обоих методах**

Набор берётся из реестра, а не из `pipeline_config.yaml`: последний сознательно расходится по машинам и не коммитится, поэтому ручная правка перед прогоном недопустима как механизм. Применить и в пути возобновления, где конфиг строится из снимка остановленного прогона.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `python -m pytest backend/test_pipeline_manager_stage_set.py -q`
Expected: PASS

- [ ] **Шаг 5: Прогнать набор бэкенда**

Run: `python -m pytest backend/ -q`
Expected: PASS

---

## Задача 4: Вход этапа 06 для типов без этапа 05

**Files:**
- Modify: `utils/config_loader.py` (`get_stage_input_dir`, строка 202)
- Modify: `scripts/06_segmentation.py` (зашитые `modality_files["t1"]` и требование ключей `{t1,t1c,t2,t2fl}`)
- Test: `utils/test_config_loader_stage_input.py`

**Interfaces:**
- Consumes: `pipeline_stages` из задачи 1.
- Produces: `get_stage_input_dir("stage_06_segmentation", config)` возвращает каталог `nifti`, если этапа 5 нет в наборе типа, иначе `preprocessed`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_segmentation_reads_nifti_when_there_is_no_preprocessing(tmp_path):
    cfg = _config(tmp_path, lesion_type="tuberculosis")
    assert get_stage_input_dir("stage_06_segmentation", cfg).name == "nifti"

def test_segmentation_reads_preprocessed_for_mri(tmp_path):
    cfg = _config(tmp_path, lesion_type="glioblastoma")
    assert get_stage_input_dir("stage_06_segmentation", cfg).name == "preprocessed"
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest utils/test_config_loader_stage_input.py -q`
Expected: FAIL — для ТБ возвращается `preprocessed`

- [ ] **Шаг 3: Выбирать каталог по набору этапов типа**

`input_mapping` остаётся для МРТ; для типа без этапа 5 вход этапа 06 — `output_structure['stage_03']`.

- [ ] **Шаг 4: Снять зависимость этапа 06 от четырёх МРТ-модальностей**

Собирать `modality_files` из `required_modalities` типа поражения вместо зашитого набора; опорный файл — `reference_modality`. Для ТБ это один ключ `cxr`.

- [ ] **Шаг 5: Убедиться, что тесты проходят и МРТ-путь цел**

Run: `python -m pytest utils/ scripts/ -q`
Expected: PASS

---

## Задача 5: Каппа на старте не затрагивается

**Files:**
- Modify: `backend/app.py` (`POST /api/pipeline/start`, строки 545–600)
- Test: `backend/test_app_start_tuberculosis.py`

**Interfaces:**
- Consumes: `uploads_to_kappa` из задачи 1.
- Produces: прогон ТБ с `numbering_scope == "local:tuberculosis"`, `kappa_dataset_id is None`, терминальным `kappa_upload_status`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_tuberculosis_never_calls_kappa(monkeypatch, client):
    called = []
    monkeypatch.setattr(kappa_dataset_resolver, "resolve_or_create",
                        lambda *a, **k: called.append(1))
    body = client.post("/api/pipeline/start", json=_start(
        lesion_type="tuberculosis", kappa_session_id="live-session")).json()
    assert called == []
    assert body["numbering_scope"] == "local:tuberculosis"

def test_tuberculosis_upload_status_is_terminal(db, client):
    run = _start_run(client, lesion_type="tuberculosis")
    assert db.get(PipelineRun, run).kappa_upload_status == "not_applicable"
    assert db.get(PipelineRun, run).kappa_dataset_id is None

def test_glioblastoma_still_resolves_its_dataset(monkeypatch, client):
    called = []
    monkeypatch.setattr(kappa_dataset_resolver, "resolve_or_create",
                        lambda *a, **k: called.append(1) or 337)
    _start_run(client, lesion_type="glioblastoma", kappa_session_id="live-session")
    assert called == [1]
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest backend/test_app_start_tuberculosis.py -q`
Expected: FAIL — `resolve_or_create` вызывается, статус `pending`

- [ ] **Шаг 3: Передавать `intends_upload=False` и терминальный статус для типов без выгрузки**

`numbering.scope_for_run(..., intends_upload=uploads_to_kappa(lesion_type))`. Статус выгрузки при создании прогона — `"not_applicable"`.

- [ ] **Шаг 4: Исключить такие прогоны из воркера доставки и из сводки**

`backend/kappa_delivery_worker.py` и `GET /api/kappa/delivery/summary` фильтруют по `kappa_upload_status.in_(["pending", "needs_attention"])` — убедиться, что `not_applicable` под них не попадает, и добавить тест, что сводка не растёт после прогона ТБ.

- [ ] **Шаг 5: Тип без датасета не ломает вкладку валидации**

```python
def test_lesion_types_give_tuberculosis_no_dataset(client):
    types = {t["id"]: t for t in client.get("/api/kappa/lesion-types").json()}
    assert types["tuberculosis"]["dataset_id"] is None
    assert types["glioblastoma"]["dataset_id"] is not None
```

`get_lesion_types` обогащает каждый тип `dataset_id`; у туберкулёза его нет и
не будет. `ValidationPanel` должен пропускать типы без датасета, а не
запрашивать сущности по `null` — иначе вкладка валидации падает у эксперта
из-за типа, который к валидации отношения не имеет.

- [ ] **Шаг 6: Убедиться, что тесты проходят**

Run: `python -m pytest backend/ -q`
Expected: PASS

---

## Задача 6: Сервис `service-tb-clf`

**Files:**
- Create: `services/tb-clf/manifest.yaml`, `services/tb-clf/src/service_server.py`, `services/tb-clf/Dockerfile`
- Modify: `configs/services.yaml`, `docker-compose.yml`
- Test: `services/tb-clf/src/test_service_server.py`

**Interfaces:**
- Produces: `POST /predict` (асинхронный контракт `ServiceBase`: `job_id` → `/predict/{job_id}/status` → `/result`), результат содержит `classification: {label, probability, threshold, encoder, head}` и **не содержит** `mask_path`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_manifest_declares_classification_output():
    m = yaml.safe_load(open("services/tb-clf/manifest.yaml"))
    assert m["capabilities"]["lesion_types"] == ["tuberculosis"]
    assert m["capabilities"]["output"]["kind"] == "binary_classification"
    assert m["capabilities"]["output"]["threshold"] == 0.5
    assert m["resources"]["needs_gpu"] is False

async def test_inference_returns_a_verdict_without_a_mask(tmp_path, fake_encoder):
    result = await TbClfService().run_inference(
        {"case_id": "sub-001_ses-001", "input_dir": str(tmp_path),
         "output_dir": str(tmp_path), "lesion_type": "tuberculosis"}, gpu_id=0)
    assert "mask_path" not in result
    assert result["classification"]["label"] in ("tuberculosis", "normal")
    assert 0.0 <= result["classification"]["probability"] <= 1.0
    assert result["classification"]["threshold"] == 0.5
    assert result["classification"]["source_file"].endswith(".nii.gz")

async def test_threshold_comes_from_the_manifest(fake_encoder, manifest_threshold_07):
    result = await TbClfService().run_inference(_payload(probability=0.6), gpu_id=0)
    assert result["classification"]["label"] == "normal"
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest services/tb-clf/src/test_service_server.py -q`
Expected: FAIL — ни манифеста, ни класса нет

- [ ] **Шаг 3: Написать манифест**

По образцу `services/gbm-seg/manifest.yaml`: `service.id: tb-clf`, `capabilities.lesion_types: [tuberculosis]`, `modalities_required: [CXR]`, `output.kind: binary_classification`, `output.classes: {0: normal, 1: tuberculosis}`, `output.threshold: 0.5`, `resources.needs_gpu: false`.

- [ ] **Шаг 4: Реализовать `TbClfService(ServiceBase)`**

`load_model` поднимает `AutoImageProcessor`/`AutoModel` для `microsoft/rad-dino` и распаковывает `weights/head_shenzhen_montgomery.pkl`; запуск под `HF_HUB_OFFLINE=1`, `HF_HOME` указывает в смонтированные веса. `run_inference` читает NIfTI из `input_dir` по `case_id`, приводит к изображению (переиспользовать `services/tb-clf/src/dicom_image.py` для DICOM-пути, для NIfTI — отдельная ветка), считает эмбеддинг и вероятность, возвращает блок `classification` с `source_file`.

- [ ] **Шаг 5: Убедиться, что тесты проходят**

Run: `python -m pytest services/tb-clf/src/test_service_server.py -q`
Expected: PASS

- [ ] **Шаг 6: Зарегистрировать сервис**

`configs/services.yaml`: `tuberculosis` → `service_id: tb-clf`, `url: http://service-tb-clf:5002`, `enabled: true`. `docker-compose.yml`: сервис `service-tb-clf`, порт 5002, профиль `full`, монтирование `./services/tb-clf/weights:/app/weights:ro`, без запроса GPU.

- [ ] **Шаг 7: Исключить классификацию из сверки меток с манифестами**

`backend/test_kappa_labeled_status.py:177` перебирает все
`services/*/manifest.yaml` и требует `kappa_labels == classes` для каждого
объявленного там типа. У классификатора классы есть (`normal`,
`tuberculosis`), но это **не классы маски**, а `kappa_labels` у туберкулёза
пуст по смыслу. Тест должен учитывать только манифесты с
`output.kind: multi_class_mask` или `binary_mask`. Цель теста — «копия классов
маски в `lesion_types.yaml` не разъехалась с сервисом» — при этом сохраняется.

```python
def test_classification_services_are_not_checked_for_mask_labels():
    """У классификатора нет классов маски, сверять нечего."""
    manifest = yaml.safe_load(
        (REPO / "services" / "tb-clf" / "manifest.yaml").read_text())
    assert _find(manifest, "kind") == "binary_classification"
    lesion_types = yaml.safe_load(
        (REPO / "configs" / "lesion_types.yaml").read_text())
    assert lesion_types["tuberculosis"]["kappa_labels"] == []
```

- [ ] **Шаг 8: Собрать образ и проверить живость**

Run: `docker compose --profile full build service-tb-clf && docker compose --profile full up -d service-tb-clf && curl -s localhost:5002/health && curl -s localhost:5002/manifest`
Expected: `/health` отдаёт готовность, `/manifest` — объявленные классы

---

## Задача 7: Этап 06 ветвится по виду результата

**Files:**
- Modify: `scripts/06_segmentation.py` (разбор результата, строки 784–825)
- Test: `scripts/test_segmentation_classification_branch.py`

**Interfaces:**
- Consumes: результат задачи 6.
- Produces: `{segmentation}/sub-X/ses-Y/anat/tuberculosis/sub-X_ses-Y_classification.json` с ключами `label`, `probability`, `threshold`, `encoder`, `head`, `source_file`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_classification_result_is_written_as_json(tmp_path):
    _run_stage_06(tmp_path, response={"classification": {
        "label": "tuberculosis", "probability": 0.935, "threshold": 0.5,
        "encoder": "microsoft/rad-dino", "head": "head_shenzhen_montgomery.pkl",
        "source_file": "sub-001_ses-001_cxr.nii.gz"}})
    written = json.loads((tmp_path / "segmentation" / "sub-001" / "ses-001" /
                          "anat" / "tuberculosis" /
                          "sub-001_ses-001_classification.json").read_text())
    assert written["probability"] == 0.935
    assert written["source_file"] == "sub-001_ses-001_cxr.nii.gz"

def test_mask_result_path_is_untouched(tmp_path):
    ok = _run_stage_06(tmp_path, response={"mask_path": str(tmp_path / "m.nii.gz"),
                                           "output_classes": {1: "ed"}})
    assert ok and not list(tmp_path.rglob("*_classification.json"))

def test_unreachable_service_writes_nothing(tmp_path):
    ok = _run_stage_06(tmp_path, response=ConnectionError())
    assert ok is False
    assert not list(tmp_path.rglob("*_classification.json"))
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest scripts/test_segmentation_classification_branch.py -q`
Expected: FAIL — ответ без `mask_path` считается ошибкой

- [ ] **Шаг 3: Добавить ветку по наличию ключа**

`mask_path` — нынешнее поведение; `classification` — запись JSON. Ответ без обоих ключей остаётся ошибкой этапа. `skip-existing` проверяет наличие файла вердикта так же, как сейчас проверяет маску.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `python -m pytest scripts/ -q`
Expected: PASS

---

## Задача 8: Вердикт и набор этапов в API

**Files:**
- Modify: `backend/config.py` (список этапов по типу), `backend/app.py` (`GET /api/pipeline/status/{run_id}`, `GET /api/pipeline/history`)
- Test: `backend/test_app_tuberculosis_status.py`

**Interfaces:**
- Produces: в ответе статуса `stages` содержит только применимые этапы с их глобальными `stage_number`; поле `classification` с вердиктом, если файл есть, иначе `null`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_status_lists_only_the_applicable_stages(client, tb_run):
    numbers = [s["stage_number"] for s in client.get(
        f"/api/pipeline/status/{tb_run}").json()["stages"]]
    assert numbers == [1, 2, 5]

def test_status_carries_the_verdict(client, tb_run_with_verdict):
    body = client.get(f"/api/pipeline/status/{tb_run_with_verdict}").json()
    assert body["classification"]["label"] == "tuberculosis"
    assert body["classification"]["probability"] == 0.935

def test_verdict_is_null_before_the_run_finishes(client, tb_run):
    assert client.get(f"/api/pipeline/status/{tb_run}").json()["classification"] is None

def test_mri_status_shape_is_unchanged(client, gbm_run):
    numbers = [s["stage_number"] for s in client.get(
        f"/api/pipeline/status/{gbm_run}").json()["stages"]]
    assert numbers == [1, 2, 3, 4, 5, 6, 7]
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `python -m pytest backend/test_app_tuberculosis_status.py -q`
Expected: FAIL — отдаются все семь этапов, поля `classification` нет

- [ ] **Шаг 3: Фильтровать этапы и читать вердикт из файла**

Семь строк `StageExecution` в БД остаются; в ответе отдаются только относящиеся к типу. Вердикт читается из `output_path` на каждый запрос — столбца и миграции нет.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `python -m pytest backend/ -q`
Expected: PASS

---

## Задача 9: Интерфейс

**Files:**
- Create: `frontend/src/components/TbVerdict.jsx`
- Modify: `frontend/src/components/StageProgress.jsx` (подпись, строка 103), `frontend/src/components/NIfTIViewer.jsx`, `frontend/src/components/PipelineHistory.jsx`
- Modify: `configs/kappa_datasets.yaml` (добавить тип в `lesion_types`)

**Interfaces:**
- Consumes: `classification` и отфильтрованный `stages` из задачи 8.

- [ ] **Шаг 1: Добавить тип в выпадающий список**

В `configs/kappa_datasets.yaml` в `lesion_types` добавить `{id: tuberculosis, name: Туберкулёз, name_en: Tuberculosis}`. Файл не коммитится — зафиксировать это в `docs/pmi_test_data.md` как шаг развёртывания.

- [ ] **Шаг 2: Подпись этапа — по позиции, а не по номеру**

`StageProgress` принимает `displayNumber` и печатает его; `ProgressMonitor` передаёт позицию в массиве. `stage_number` остаётся для обработчиков кнопок (`=== 3` для отчёта качества и прочие).

- [ ] **Шаг 3: Плашка вердикта**

`TbVerdict.jsx`: метка, вероятность, порог и явная подпись, что это вероятность классификации, **а не локализация поражения**. Цвет по вердикту, без слова «диагноз».

- [ ] **Шаг 4: Для туберкулёза убрать панели маски**

В `NIfTIViewer` при `lesionType === 'tuberculosis'` не монтировать `ValidationActions`, историю версий маски, объёмы, долевой и клинический отчёты; вместо них — `TbVerdict`. В `PipelineHistory` в строке прогона вместо объёмов показать вердикт. Ветвление по `lesionType` уже есть в этих файлах — следовать ему.

- [ ] **Шаг 5: Проверить сборку и линтер**

Run: `cd frontend && npm run lint && npm run build`
Expected: без ошибок

---

## Задача 10: Сквозная проверка на демонстрационных данных

**Files:**
- Modify: `docs/pmi_test_data.md` (шаги развёртывания)

- [ ] **Шаг 1: Поднять стек и прогнать демонстрационный набор**

Run: `docker compose --profile full up -d && python orchestrator.py --config <runtime из UI>` на `data/pmi_checks/tuberculosis_demo/`
Expected: этапы 01, 03, 06 — SUCCESS; этапы 02, 04, 05, 07, 08 не запускались

- [ ] **Шаг 2: Проверить вердикты**

Ожидается `tb_patient_08` → `label: tuberculosis`, вероятность около 0,935; `norm_04UwSyxL6K` → `label: normal`, около 0,008. Отклонение больше 0,05 означает расхождение предобработки изображения между сервисом и `src/apply_to_impz.py` — искать там, а не в голове.

- [ ] **Шаг 3: Проверить деперсонализацию**

`PatientID` `П68571` у `tb_patient_08` заменён на `sub-XXX` в BIDS; ключ соответствия сохранён в `metadata/`.

- [ ] **Шаг 4: Проверить интерфейс**

Три полосы с подписями «Этап 1…3», плашка вердикта в просмотрщике, отсутствие вкладки валидации и панелей маски, вердикт в строке истории, сводка доставки в Каппу не выросла.

- [ ] **Шаг 5: Прогнать все наборы тестов**

Run: `python -m pytest backend/ -q && python -m pytest test_*.py -q && python -m pytest scripts/ -q && python -m pytest utils/ -q && cd frontend && npm run lint`
Expected: PASS везде

- [ ] **Шаг 6: Записать шаги развёртывания**

В `docs/pmi_test_data.md`: тип в `configs/kappa_datasets.yaml` (не коммитится), веса в `services/tb-clf/weights/`, профиль `full` поднимает сервис на 5002.
