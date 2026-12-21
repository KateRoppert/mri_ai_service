# Сервис определения MGMT-статуса — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Для прогонов глиобластомы автоматически считается вероятность метилирования промотора MGMT, и врач видит её неотделимо от того, чего она стоит.

**Architecture:** Отдельный микросервис по образцу `tb-clf`: наследник `ServiceBase`, контракт «JSON с путями». Авторский препроцессинг вендорится дословно — ошибка в нём не падает, а тихо портит результат. Новый этап 09 вызывает сервис после сегментации.

**Tech Stack:** Python 3.11, torch 2.5.1, MONAI 1.5.0, SimpleITK, Quart (`ServiceBase`), Docker Compose, pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-mgmt-status-service-design.md`

## Global Constraints

- **Вендоренный код автора не правится ни на строку.** `preprocessing.py`, `model.py` и численная часть `inference.py` переносятся дословно. Вся адаптация — снаружи.
- Порядок каналов `("T1", "T1CE", "T2", "FLAIR")`, тензор `4 × 96 × 96 × 96`, порог `0.5` — берутся из вендоренного кода, **не дублируются** в обёртке.
- Проверка SHA-256 чекпойнта (`1e282a23bcc3575120a00974ac23fa0b1daef1b459e14e34ae0ba613bbe3ff71`) сохраняется: она отличает нужный фолд от любого другого файла.
- Вес `best_auc.ckpt` (45 МБ) **не коммитится** — в `.gitignore` рядом с прочими весами.
- Только `glioblastoma`. Новый `lesion_type` не заводится.
- Существующая секция `services:` в `configs/services.yaml` не трогается.
- Исследовательский статус и уровень качества доходят до отчёта и интерфейса **вместе с вероятностью**, а не отдельно от неё.
- Тесты пишут только в `tmp_path`, файлы тестов рядом с кодом, **не** в `tests/`.
- Conventional commits, ветка `feat/mgmt-status-service` от `main`, merge commit.

## Review Focus

Входы, которые спека подразумевает, но тесты задач не покрывают:

1. **Сессия без одной из четырёх модальностей.** У глио все четыре обязательны, но прогон мог быть частичным. Сервис обязан отказать понятно, а не упасть на `KeyError`. → тест в Задаче 2.
2. **Пустая маска опухоли.** Авторский код бросает `Empty tumor segmentation`; этап 09 не должен ронять весь прогон из-за одной сессии. → тест в Задаче 4.
3. **Снимки не на замороженной сетке MNI.** Прогон со старым шаблоном (SRI24) или другой сеткой: авторская проверка даст `ValueError`, и это должно превратиться в понятный отказ, а не в 500. → тест в Задаче 2.
4. **Чекпойнта нет или он другой.** Сервис не должен стартовать молча и отвечать `/health: ok`. → тест в Задаче 2.
5. **CPU вместо GPU.** Автор не гарантирует согласия с замороженными CUDA-результатами; результат обязан это помечать. → тест в Задаче 2.

---

### Task 1: Вендоринг авторского кода и манифест

**Files:**
- Create: `services/mgmt-clf/vendor/{__init__.py,preprocessing.py,model.py}` (дословно)
- Create: `services/mgmt-clf/vendor/PROVENANCE.md`
- Create: `services/mgmt-clf/manifest.yaml`
- Create: `services/mgmt-clf/requirements.txt`
- Modify: `.gitignore`
- Test: `services/mgmt-clf/src/test_vendor_mgmt.py`

**Interfaces:**
- Produces: `vendor.preprocessing.{MODALITIES, TARGET, MNI_SHAPE, MNI_AFFINE, prepare_roi, roi_bbox, wi_percentile, n4_masked, check_mni_grid}`, `vendor.model.build_model`.

- [ ] **Step 1: Перенести файлы дословно**

Источник: `/home/ubuntu/Загрузки/Telegram Desktop/MGMT-Preprocessing-Sensitivity-paper3-hdbet-roi-inference/`. Копировать `preprocessing.py` и `model.py` без единой правки; сверить `sha256sum` до и после.

- [ ] **Step 2: Написать `PROVENANCE.md`**

Пакет и его имя, коммит обучения `4d5ea346cd437a172fae032890613535d60c821e`, SHA-256 чекпойнта, что взято (`preprocessing.py`, `model.py`) и что нет (`prepare_mri.py` — регистрация и HD-BET, у нас свои; `inference.py` — CLI, заменён сервисом). Правило: файлы не правятся. **Лицензия не указана автором** — записать как открытый вопрос, а не домыслить.

- [ ] **Step 3: Написать падающие тесты контракта**

```python
def test_channel_order_is_t1_t1ce_t2_flair():
    """Порядок каналов из весов не восстановить, а ошибка не падает."""
    assert MODALITIES == ("T1", "T1CE", "T2", "FLAIR")

def test_target_shape_and_mni_grid_are_the_frozen_ones():
    assert TARGET == (96, 96, 96)
    assert MNI_SHAPE == (182, 218, 182)

def test_the_model_matches_the_checkpoint_architecture():
    """4 входных канала, один логит, обёртка с полем `m`."""
    # build_model(); проверить in_channels по conv0 и наличие атрибута m

def test_roi_dilation_is_ten_millimetres():
    # roi_bbox на кубике 1 мм: бокс расширен на 10 вокселей в каждую сторону
```

- [ ] **Step 4: Прогнать, убедиться что падают**

Run: `source venv/bin/activate && python -m pytest services/mgmt-clf/src/test_vendor_mgmt.py -q`
Expected: FAIL — модуля нет (до шага 1) либо PASS сразу после него: эти тесты сторожат ЧУЖОЙ контракт, и зелёные с первого прогона — их работа.

- [ ] **Step 5: Манифест и зависимости**

`manifest.yaml` по образцу `services/tb-clf/manifest.yaml`: `type: classification`, `lesion_types: [glioblastoma]`, `modalities_required: [t1, t1c, t2, t2fl]`, `output.kind: binary_classification`, `threshold: 0.5`, `needs_gpu: true`.

В `provenance` — честный уровень: AUC ансамбля 0.5384, использован фолд 2, отобранный задним числом, и дословная строка автора «Research use only. This model is not clinically validated and cannot replace molecular testing.»

`requirements.txt` — версии автора: `torch==2.5.1`, `monai==1.5.0`, `SimpleITK==2.5.2`, `nibabel==5.3.2`, `numpy==2.2.6`, `scipy==1.15.3`.

- [ ] **Step 6: Закрыть вес от гита**

`.gitignore`: `services/mgmt-clf/weights/`.

- [ ] **Step 7: Прогнать тесты**

Run: `python -m pytest services/mgmt-clf/src/test_vendor_mgmt.py -q`
Expected: PASS

- [ ] **Step 8: Коммит**

```bash
git add services/mgmt-clf .gitignore
git commit -m "feat(mgmt): вендоринг препроцессинга и модели MGMT"
```

---

### Task 2: Сервис

**Files:**
- Create: `services/mgmt-clf/src/service_server.py`
- Create: `services/mgmt-clf/Dockerfile`
- Test: `services/mgmt-clf/src/test_service_server.py`

**Interfaces:**
- Consumes: Задача 1; `common.service_base.ServiceBase`.
- Produces: `MgmtClfService` (`service_id = "mgmt-clf"`, `service_type = "classification"`), порт **5003**.
  - `/predict` принимает `{case_id, input_dir, output_dir, lesion_type, options}`; `input_dir` — каталог `preprocessed/<sub>/<ses>/anat`, в `options` — `segmentation_path`, `brain_mask_path`.
  - Возвращает `{probability_methylated, predicted_label, threshold, device, provenance: {...}, deviations: [...]}`.

- [ ] **Step 1: Написать падающие тесты**

```python
def test_a_missing_checkpoint_keeps_health_loading(tmp_path):
    """Review Focus 4: сервис без весов не должен отвечать «ок»."""

def test_a_checkpoint_with_a_different_hash_is_refused(tmp_path):
    """Иначе подменённый фолд пройдёт незамеченным."""

def test_a_session_without_all_four_modalities_is_refused(tmp_path):
    """Review Focus 1: понятный отказ вместо KeyError."""

def test_a_volume_off_the_frozen_grid_is_refused(tmp_path):
    """Review Focus 3: прогон на SRI24 или другой сетке."""
    # авторский ValueError -> осмысленное сообщение, не 500

def test_the_same_brain_mask_feeds_all_four_modalities(tmp_path):
    """У нас одна маска, у автора четыре: подаём её четырежды."""

def test_a_cpu_result_is_marked_as_unverified(tmp_path):
    """Review Focus 5: автор не гарантирует согласия с CUDA."""

def test_the_result_carries_the_research_only_notice(tmp_path):
    """Вероятность не должна уезжать в отчёт без контекста."""

def test_the_result_lists_the_deviations_from_the_authors_pipeline(tmp_path):
    """Регистрация, маска мозга, сегментация — три пункта."""
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest services/mgmt-clf/src/test_service_server.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'service_server'`

- [ ] **Step 3: Реализовать `MgmtClfService`**

`load_model`: сверить SHA-256, собрать `build_model()`, загрузить `state_dict` строго, перевести в `eval`.

`run_inference`: собрать каталог вида, которого ждёт `prepare_roi` (симлинки или временные копии `{MOD}_brain.nii.gz` и `{MOD}_mask.nii.gz` из наших имён `t1/t1c/t2/t2fl` и общей маски мозга), вызвать `prepare_roi`, прогнать через модель с `autocast(bfloat16)` на CUDA, вернуть сигмоиду.

Отображение имён наших модальностей на авторские делается **в обёртке**: `t1→T1, t1c→T1CE, t2→T2, t2fl→FLAIR`.

- [ ] **Step 4: Dockerfile**

По образцу `services/tb-clf/Dockerfile`, но с CUDA-колёсами torch. Веса приезжают томом, сборка ничего не скачивает.

- [ ] **Step 5: Прогнать**

Run: `python -m pytest services/mgmt-clf/src/ -q`
Expected: PASS

- [ ] **Step 6: Коммит**

```bash
git commit -m "feat(mgmt): сервис классификации MGMT-статуса"
```

---

### Task 3: Реестр, compose и конфигурация

**Files:**
- Modify: `configs/services.yaml` (новая секция `analysis_services`)
- Modify: `configs/lesion_types.yaml` (этап 9 и отчёт `mgmt` у глиобластомы)
- Modify: `docker-compose.yml`, `docker-compose.barguzin.yml`
- Test: `services/mgmt-clf/src/test_registry.py`

- [ ] **Step 1: Написать падающие тесты**

```python
def test_the_existing_lesion_type_registry_is_untouched():
    """Секция services: отображает lesion_type -> сегментация и не меняется."""

def test_the_analysis_registry_keys_by_analysis_not_lesion_type():
    """У глиобластомы уже есть сервис; MGMT — второй для того же типа."""

def test_glioblastoma_gains_stage_nine_and_the_mgmt_report():

def test_the_barguzin_override_pins_the_new_port():
    """Каждый новый inference-сервис иначе открывается в сеть (см. KI про tb-clf)."""
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest services/mgmt-clf/src/test_registry.py -q`
Expected: FAIL

- [ ] **Step 3: Правки конфигов и compose**

`docker-compose.yml`: сервис `service-mgmt-clf`, порт 5003, профиль `full`, монтирование весов и `/home`.

`docker-compose.barguzin.yml`: `127.0.0.1:5003:5003`, `restart: unless-stopped`, `/mnt/datastorage` — по тем же основаниям, что у соседей. **Это обязательный шаг, а не косметика**: без него сервис публикуется на 0.0.0.0 на машине с клиническими данными.

- [ ] **Step 4: Прогнать**

Run: `python -m pytest services/mgmt-clf/src/ -q && docker compose --profile full config >/dev/null`
Expected: PASS, compose валиден

- [ ] **Step 5: Коммит**

```bash
git commit -m "feat(mgmt): регистрация сервиса в реестре и compose"
```

---

### Task 4: Этап 09 пайплайна

**Files:**
- Create: `scripts/09_mgmt_status.py`
- Modify: `pipeline_config.yaml` (этап 09, выключён по умолчанию)
- Test: `scripts/test_09_mgmt_status.py`

**Interfaces:**
- Consumes: реестр Задачи 3, сервис Задачи 2.
- Produces: `*_mgmt_report.json` рядом с остальными отчётами сессии.

- [ ] **Step 1: Написать падающие тесты**

```python
def test_only_glioblastoma_sessions_are_sent():
    """РС и туберкулёз к MGMT отношения не имеют."""

def test_a_session_with_an_empty_mask_is_skipped_not_fatal():
    """Review Focus 2: один пациент не должен ронять прогон."""

def test_a_service_failure_is_logged_and_the_run_continues():

def test_the_report_carries_probability_label_and_provenance():
    """Вероятность и контекст лежат в одном файле, а не в разных."""

def test_the_report_names_the_checkpoint_fold():
    """Фолд 2 из пяти — часть происхождения результата."""
```

- [ ] **Step 2: Прогнать, убедиться что падают**

Run: `python -m pytest scripts/test_09_mgmt_status.py -q`
Expected: FAIL

- [ ] **Step 3: Реализовать этап**

По образцу `scripts/06_segmentation.py`: обход сессий, POST на сервис, запись отчёта. Выключен по умолчанию в `pipeline_config.yaml` — включается осознанно, как и отправка в СИГМУ.

- [ ] **Step 4: Прогнать всё**

Run: `python -m pytest scripts/ backend/ services/mgmt-clf/src/ -q`
Expected: PASS

- [ ] **Step 5: Коммит**

```bash
git commit -m "feat(pipeline): этап 09 — определение MGMT-статуса"
```

---

### Task 5: Отчёт в интерфейсе

**Files:**
- Modify: `backend/app.py`, `backend/models.py`, `backend/pipeline_manager.py`
- Modify: `frontend/src/components/ClinicalReportContent.jsx`
- Modify: `frontend/src/services/api.js`
- Create: `frontend/src/utils/mgmtReport.js` + тест
- Modify: `KNOWN_ISSUES.md`, `CLAUDE.md`
- Test: `backend/test_app_mgmt_report.py`

- [ ] **Step 1: Эндпоинт и модель ответа**

`GET /api/mgmt-report/{run_id}` по образцу лобарных отчётов. Поля: вероятность, бинарный вывод, порог, происхождение, расхождения, исследовательская пометка.

- [ ] **Step 2: Чистая логика во фронте — в отдельный модуль**

`mgmtReport.js`: форматирование вероятности, выбор формулировки вывода. Логика компонента в проекте кладётся туда ради проверяемости (см. `lobeOverlay.js`), vitest-тесты рядом.

- [ ] **Step 3: Блок в клиническом отчёте**

Вероятность, вывод при пороге 0.5 — и **в том же блоке, не под катом**: «Исследовательский режим, не заменяет молекулярное исследование» и уровень качества (ансамбль AUC 0.538, один фолд, отобранный задним числом).

- [ ] **Step 4: Проверки**

Run: `python -m pytest backend/ -q && cd frontend && npm test && npm run lint && npm run build`
Expected: бэкенд зелёный, фронт зелёный, линтер не хуже `main`

- [ ] **Step 5: Записать в `KNOWN_ISSUES.md` и `CLAUDE.md`**

`KNOWN_ISSUES.md`: открытые вопросы — лицензия не указана автором, эталонный случай для сверки не получен, а без него верную сборку от неверной не отличить; расхождения с авторским пайплайном.

`CLAUDE.md`: в «Key files» — `configs/services.yaml` теперь с двумя секциями; в «Gotchas» — вендоренный код MGMT не правится, порядок каналов живёт только там.

- [ ] **Step 6: Коммит**

```bash
git commit -m "feat(ui): отчёт о MGMT-статусе с исследовательской пометкой"
```
