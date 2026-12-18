# MGMT по требованию: план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to
> implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** убрать MGMT из автоматического пайплайна и считать его по кнопке
«MGMT статус» на одну сессию, с лаконичной строкой результата и сноской.

**Architecture:** вычитание плюс один эндпоинт. Сервис `mgmt-clf`, вендоренный
код и контракт `*_mgmt_report.json` не меняются. Скрипт этапа 09 становится
импортируемым модулем `scripts/mgmt_status.py` и обслуживает оба входа: CLI для
пакетного исследования и бэкенд для одной сессии по запросу.

**Tech Stack:** FastAPI, SQLAlchemy, pytest; React 19 + Ant Design, vitest.

**Spec:** `docs/superpowers/specs/2026-12-17-mgmt-status-service-design.md`
(раздел «Пересмотр 18.12.2026»).

## Global Constraints

- `services/mgmt-clf/vendor/` и `utils/mgmt_report.py` (контракт отчёта) не
  меняются. Порядок каналов, размер тензора, порог — только вендоренный код.
- Текст сноски — дословно: `Исследовательский режим. Не заменяет молекулярное
  исследование.` Ничего сверх этого в плашке MGMT.
- Прогресс-бар прогона — ровно семь строк. Никаких исключений и зажимов
  процента в `pipeline_manager.get_progress`.
- Тесты пишут только в `tmp_path`, новые файлы не в `tests/`.
- `pipeline_config.yaml`, `configs/preprocessing_config.yaml` и
  `configs/kappa_datasets.yaml` локально грязные — коммитить точечно, никогда
  `git add -A`.
- Веса модели в гит не идут.

## Review Focus

1. Прогон глиобластомы, стартовавший **до** этой правки: `.mgmt/<run>.json`
   нет, раскладка каталогов неизвестна — кнопка обязана объяснить это, а не
   молча ничего не делать.
2. Сессия без маски опухоли (этап 06 не доехал): `process_sessions` глотает
   ошибки и пишет в лог — по кнопке это выглядело бы как успех без результата.
3. Два нажатия подряд и нажатие из двух вкладок на одну сессию: вторая задача
   не должна стартовать поверх первой.
4. Перезапуск контейнера с running-задачей: состояние в памяти потеряно,
   кнопка обязана вернуться в исходное положение, а не залипнуть.
5. Смена файла в просмотрщике: кнопка в панели обязана перенацелиться на
   сессию нового снимка, а не показывать результат предыдущего.
6. Открыта правленая версия маски: результат относился бы к канонической
   маске этапа 06, то есть не к тому, что на экране.
7. Сервис `mgmt-clf` выключен в реестре или не поднят: ошибка должна дойти до
   врача текстом, а не остаться в логе бэкенда.

---

### Task 1: Вынуть этап 09 из пайплайна

**Files:**
- Rename: `scripts/09_mgmt_status.py` → `scripts/mgmt_status.py`
- Rename: `scripts/test_09_mgmt_status.py` → `scripts/test_mgmt_status.py`
- Modify: `utils/config_loader.py` (`_validate_stages_section`,
  `get_stage_input_dir`, `get_stage_output_dir`, `get_enabled_stages`)
- Modify: `orchestrator.py:98-101`, `pipeline_config.yaml`,
  `configs/lesion_types.yaml`
- Modify: `backend/pipeline_manager.py` (`_STAGE_KEY_BY_SCRIPT`,
  `_apply_lesion_stage_set`, `get_progress`, `pin_mgmt_layout`)
- Modify: `backend/test_pipeline_manager_stage_set.py`,
  `utils/test_lesion_type_registry.py`

**Interfaces:**
- Consumes: ничего.
- Produces: `scripts.mgmt_status.run_sessions(input_dir: Path, output_dir: Path,
  *, only_case: str | None = None, max_subjects: int | None = None,
  service_url: str | None = None, skip_existing: bool = True,
  strict: bool = False) -> None` — единственная точка входа для CLI и бэкенда;
  при `strict=True` ошибка сессии поднимается, а не пишется в лог.
  `scripts.mgmt_status.resolve_service_url(override: str | None = None) -> str`.

- [ ] **Step 1: Переименовать скрипт и тест, сохранив историю**

```bash
git mv scripts/09_mgmt_status.py scripts/mgmt_status.py
git mv scripts/test_09_mgmt_status.py scripts/test_mgmt_status.py
```

- [ ] **Step 2: Написать падающие тесты на новый контракт модуля**

В `scripts/test_mgmt_status.py`:

```python
def test_only_case_skips_every_other_session(tmp_path):
    """Запуск по требованию считает ОДНУ сессию, а не весь датасет."""
    # две сессии с масками; predict записывает вызовы
    # run_sessions(..., only_case="sub-002_ses-001") -> вызов ровно один

def test_strict_raises_instead_of_logging(tmp_path):
    """Без маски по кнопке нужна ошибка, иначе это успех без результата."""
    with pytest.raises(ValueError, match="segmentation"):
        run_sessions(input_dir, output_dir, only_case="sub-001_ses-001", strict=True)

def test_batch_mode_still_survives_one_bad_session(tmp_path):
    """CLI по датасету не должен падать из-за одной сессии."""
```

- [ ] **Step 3: Прогнать — тесты падают**

Run: `python -m pytest scripts/test_mgmt_status.py -q`
Expected: FAIL, `ImportError: cannot import name 'run_sessions'`

- [ ] **Step 4: Ввести `resolve_service_url` и `run_sessions` в `scripts/mgmt_status.py`**

`process_sessions` получает `only_case` (пропуск несовпадающих `case`) и
`strict` (вместо `logger.warning` — `raise`). `run_sessions` делает то, что
сейчас делает `main()`: читает `configs/services.yaml`, сверяет
`/manifest`, открывает `requests.Session` и зовёт `process_sessions`.
`main()` становится тонким CLI поверх `run_sessions`. Строки аргументов CLI
не меняются.

- [ ] **Step 5: Прогнать — тесты проходят**

Run: `python -m pytest scripts/test_mgmt_status.py -q`
Expected: PASS

- [ ] **Step 6: Убрать этап 09 из конфигурации пайплайна**

`utils/config_loader.py` — откатить три правки ветки: условный
`required_stages`, обе записи `stage_09_mgmt_status` в маппингах каталогов и
запись в `get_enabled_stages` вместе с ветвлением по `lesion` (оно появилось
только ради MGMT). `orchestrator.py` — убрать `'stage_09_mgmt_status'` из
списка этапов, которым передаётся `--lesion-type`. `pipeline_config.yaml` —
удалить блок `stage_09_mgmt_status`. `configs/lesion_types.yaml` —
`pipeline_stages: [1, 3, 4, 5, 6, 7, 8]`; `mgmt` остаётся в `reports` с
пометкой «по требованию», комментарий про «этапы 07–09» вернуть к «07–08».

- [ ] **Step 7: Убрать этап 09 из прогресса и набора этапов прогона**

`backend/pipeline_manager.py`: убрать `9: MGMT_STAGE_KEY` из
`_STAGE_KEY_BY_SCRIPT`, вернуть `_apply_lesion_stage_set` к
`stage["enabled"] = name in enabled`, убрать из `get_progress` переменную
`mgmt_running` и зажим `min(overall_progress, 99.0)`. В `pin_mgmt_layout`
убрать ранний выход по выключенному этапу: раскладка пишется для каждого
прогона глиобластомы, иначе отложенный запуск не найдёт входы.
Поправить `backend/test_pipeline_manager_stage_set.py` (проверка явного
opt-in для MGMT больше не нужна; добавить проверку, что раскладка пишется
при выключенном MGMT) и `utils/test_lesion_type_registry.py`.

- [ ] **Step 8: Прогнать затронутые наборы**

Run: `python -m pytest scripts/ utils/ backend/ -q`
Expected: PASS, и `grep -rn "stage_09" --include="*.py" --include="*.yaml" .`
не находит ничего, кроме `docs/` и `KNOWN_ISSUES.md`

- [ ] **Step 9: Commit**

```bash
git add scripts/mgmt_status.py scripts/test_mgmt_status.py utils/config_loader.py \
        orchestrator.py configs/lesion_types.yaml backend/pipeline_manager.py \
        backend/test_pipeline_manager_stage_set.py utils/test_lesion_type_registry.py
git commit -m "refactor(mgmt): убрать MGMT из автоматического пайплайна"
```

`pipeline_config.yaml` коммитится отдельной строкой диффа — файл локально
грязный, добавлять его целиком нельзя.

---

### Task 2: Бэкенд — запуск инференса по требованию

**Files:**
- Create: `backend/mgmt_jobs.py`
- Create: `backend/test_mgmt_jobs.py`
- Modify: `backend/app.py` (эндпоинты MGMT), `backend/models.py`
- Modify: `backend/test_app_mgmt_report.py`

**Interfaces:**
- Consumes: `scripts.mgmt_status.run_sessions(..., only_case=, strict=True)`,
  `PipelineManager.get_mgmt_layout`, `PipelineManager.get_mgmt_reports`.
- Produces:
  - `backend/mgmt_jobs.py`: `session_key(patient_id: str, session_id: str) -> str`
    (`"sub-003/ses-001"`); `start(run_id: str, patient_id: str, session_id: str,
    work: Callable[[], None]) -> bool` — `False`, если задача уже идёт;
    `states(run_id: str) -> dict[str, MgmtJobState]`;
    `MgmtJobState(state: Literal["running", "failed"], error: str | None)`.
  - `backend/models.py`: `MgmtJobState`; `MgmtRunResponse(state:
    Literal["running", "done"], report: MgmtReport | None, error: str | None)`;
    `MgmtReportListResponse` получает поле `jobs: dict[str, MgmtJobState]`.
  - HTTP: `POST /api/mgmt-report/{run_id}/{patient_id}/{session_id}`.

- [ ] **Step 1: Написать падающие тесты реестра задач**

В `backend/test_mgmt_jobs.py`:

```python
def test_a_second_start_for_the_same_session_is_refused():
def test_a_finished_job_leaves_no_running_state():       # запись снимается
def test_a_failed_job_keeps_its_message_for_the_doctor():
def test_jobs_are_reported_per_run():                    # чужой run не виден
```

- [ ] **Step 2: Прогнать — падают**

Run: `python -m pytest backend/test_mgmt_jobs.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'mgmt_jobs'`

- [ ] **Step 3: Реализовать `backend/mgmt_jobs.py`**

Словарь `{(run_id, patient_id, session_id): MgmtJobState}` под
`threading.Lock`, поток `daemon=True`. Успех снимает запись — долговременный
результат лежит на диске; провал оставляет `state="failed"` с текстом до
следующего запуска. Состояние живёт в памяти процесса сознательно: после
перезапуска контейнера кнопка обязана вернуться в исходное положение.

- [ ] **Step 4: Прогнать — проходят**

Run: `python -m pytest backend/test_mgmt_jobs.py -q`
Expected: PASS

- [ ] **Step 5: Написать падающие тесты эндпоинта**

В `backend/test_app_mgmt_report.py` (дополнить существующие):

```python
def test_post_starts_inference_and_answers_running():            # 202
def test_post_returns_the_existing_report_without_recomputing(): # 200, work не звался
def test_post_on_a_run_without_a_pinned_layout_explains_itself():# 409 + текст
def test_post_is_refused_for_a_run_that_is_not_glioblastoma():   # 404
def test_a_failed_job_reaches_the_report_listing():              # GET -> jobs[...].error
def test_get_reports_a_running_job_for_its_session():            # GET -> jobs[...] == running
```

- [ ] **Step 6: Прогнать — падают**

Run: `python -m pytest backend/test_app_mgmt_report.py -q`
Expected: FAIL, 405 Method Not Allowed на POST

- [ ] **Step 7: Реализовать эндпоинты в `backend/app.py`**

`POST /api/mgmt-report/{run_id}/{patient_id}/{session_id}`: прогон есть и
глиобластома (иначе 404) → `get_mgmt_layout` непуста (иначе 409 с текстом
«прогон стартовал до появления расчёта по требованию») → готовый валидный
отчёт сессии есть (тогда 200 `state="done"` с отчётом) → иначе `mgmt_jobs.start`
с работой `run_sessions(input_dir, output_dir, only_case=f"{patient}_{session}",
strict=True, skip_existing=True)` и 202 `state="running"`. Каталоги входа и
выхода собираются из `run.output_path` и раскладки, как в
`get_mgmt_reports`. `GET /api/mgmt-report/{run_id}` отдаёт `jobs` из реестра,
а 202 выставляет по наличию running-задачи — не по статусу прогона
(автоматического этапа больше нет); при пустом списке отчётов, но живой или
провалившейся задаче 404 не отдаётся.

- [ ] **Step 8: Прогнать — проходят**

Run: `python -m pytest backend/ -q`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add backend/mgmt_jobs.py backend/test_mgmt_jobs.py backend/app.py \
        backend/models.py backend/test_app_mgmt_report.py
git commit -m "feat(mgmt): запуск классификации по требованию для одной сессии"
```

---

### Task 3: Интерфейс — кнопка в двух местах, строка результата, сноска

**Files:**
- Create: `frontend/src/hooks/useMgmtStatus.js`
- Create: `frontend/src/components/MgmtStatus.jsx`
- Create: `frontend/src/components/MgmtStatus.dom.test.jsx`
- Modify: `frontend/src/utils/mgmtReport.js`, `frontend/src/utils/mgmtReport.test.js`
- Modify: `frontend/src/services/api.js`
- Modify: `frontend/src/components/NIfTIViewer.jsx`, `frontend/src/components/NIfTIViewer.dom.test.jsx`
- Modify: `frontend/src/components/ClinicalReportContent.jsx`,
  `frontend/src/components/ClinicalReportContent.dom.test.jsx`

**Interfaces:**
- Consumes: `POST /api/mgmt-report/{run}/{patient}/{session}`,
  `GET /api/mgmt-report/{run}` с полем `jobs`.
- Produces:
  - `formatMgmtReport(report)` дополнительно возвращает `summary: string` —
    `"MGMT статус: не метилирован (вероятность метилирования 30 %)"`; экспорт
    `MGMT_FOOTNOTE = 'Исследовательский режим. Не заменяет молекулярное
    исследование.'`
  - `runMgmtReport(runId, patientId, sessionId)` в `api.js`
  - `useMgmtStatus(runId: string | null) -> { reportFor(patientId,
    sessionId), jobFor(patientId, sessionId), run(patientId, sessionId),
    hasAny }` — единственное место, где живут запрос, опрос и запуск; при
    `runId === null` не делает ничего
  - `<MgmtStatus report job onRun disabled disabledReason />` — только
    отображение: кнопка, состояние, строка с подсказкой

- [ ] **Step 1: Написать падающие тесты форматирования**

В `frontend/src/utils/mgmtReport.test.js`:

```js
it('builds the one-line summary the doctor reads', () => {
  expect(formatMgmtReport({ ...report, probability_methylated: 0.3, predicted_label: 0 }).summary)
    .toMatch(/^MGMT статус: не метилирован \(вероятность метилирования 30\s%\)$/);
});
it('keeps the footnote text exactly as the acceptance requires', () => {
  expect(MGMT_FOOTNOTE).toBe('Исследовательский режим. Не заменяет молекулярное исследование.');
});
```

- [ ] **Step 2: Прогнать — падают**

Run: `cd frontend && npx vitest run src/utils/mgmtReport.test.js`
Expected: FAIL, `summary` is undefined

- [ ] **Step 3: Дополнить `formatMgmtReport`**

Добавить `summary` и экспорт `MGMT_FOOTNOTE`. `quality` и `deviceNote`
остаются — они уходят в подсказку при наведении, а не в плашку. Проверки
валидности отчёта не ослаблять: невалидный отчёт по-прежнему `null`.

- [ ] **Step 4: Прогнать — проходят**

Run: `cd frontend && npx vitest run src/utils/mgmtReport.test.js`
Expected: PASS

- [ ] **Step 5: Написать падающие тесты кнопки**

В `MgmtStatus.dom.test.jsx` (jsdom), компонент получает пропы напрямую:

```js
it('runs nothing until the doctor clicks')          // onRun не вызван при монтировании
it('blocks a second click while the job runs')      // disabled + «Классификация…»
it('shows one line with a footnote mark when the report arrives')
it('surfaces a failed job and lets the doctor retry')
it('explains why it is off for an edited mask')     // disabledReason в подсказке
```

- [ ] **Step 6: Прогнать — падают**

Run: `cd frontend && npx vitest run src/components/MgmtStatus.dom.test.jsx`
Expected: FAIL, модуль не найден

- [ ] **Step 7: Реализовать `MgmtStatus.jsx` и `useMgmtStatus.js`**

`MgmtStatus` — кнопка `«MGMT статус»`; `loading` + `disabled` пока задача
идёт; по готовности строка `summary` с надстрочной `*` и подсказкой
(`MGMT_FOOTNOTE`, `quality`, `deviceNote`); провал — текст рядом с кнопкой,
кнопка снова активна.

`useMgmtStatus` — `GET` при монтировании, опрос раз в 5 с, пока в `jobs` есть
`running`, `POST` по `run()` с немедленным повторным запросом. Отчёты и
задачи хранятся по ключу `"sub-003/ses-001"`, смена `runId` сбрасывает
состояние.

- [ ] **Step 8: Прогнать — проходят**

Run: `cd frontend && npx vitest run src/components/MgmtStatus.dom.test.jsx`
Expected: PASS

- [ ] **Step 9: Написать падающие тесты двух точек монтирования**

В `NIfTIViewer.dom.test.jsx` — кнопка в панели привязана к выбранному файлу:

```js
it('scopes the panel button to the selected file and re-targets on change')
```

В `ClinicalReportContent.dom.test.jsx` — переписать существующий тест:

```js
it('takes MGMT state from the prop when embedded, without fetching on its own')
it('fetches on its own when opened as a standalone report')
it('puts the MGMT footnote next to the anatomical one, marked * and **')
```

- [ ] **Step 10: Прогнать — падают**

Run: `cd frontend && npx vitest run src/components`
Expected: FAIL

- [ ] **Step 11: Встроить кнопку в оба места**

`NIfTIViewer.jsx`: `const mgmt = useMgmtStatus(gbmRunId)`, где `gbmRunId` —
`resolvedRunId` при глиобластоме, не классификации и отсутствии
`kappaReport`, иначе `null`. `<MgmtStatus>` в `<Space wrap>` правой колонки
панели, с пациентом и сессией из `selectedFile` и `disabledReason` при
`activeMaskLabel`. Проп `mgmt` передаётся во встроенный
`<ClinicalReportContent>`.

`ClinicalReportContent.jsx`: `MgmtReportBlock` (Alert на пять строк)
заменяется на `<MgmtStatus>` в блоке сессии; состояние берётся из пропа
`mgmt`, а при его отсутствии — из собственного `useMgmtStatus(localGbmRun)`
(хук зовётся всегда, с `null` вместо `runId` в управляемом режиме). Внизу
блока сессии — плашка со сноской MGMT (`*`, только при наличии результата) в
стиле существующей; плашка про анатомическую локализацию получает префикс
`**`. Старый эффект опроса MGMT, второй цикл по сессиям без отчёта об
объёмах и примесь `mgmtReports` в `onPatientsChange` убираются: без блока
сессии кнопке негде быть, а такая сессия означает, что клинический отчёт не
собран.

- [ ] **Step 12: Прогнать тесты и линтер**

Run: `cd frontend && npm test && npm run lint`
Expected: тесты PASS; замечаний линтера не больше 17 (10 ошибок), новых нет

- [ ] **Step 13: Commit**

```bash
git add frontend/src/hooks/useMgmtStatus.js frontend/src/components/MgmtStatus.jsx \
        frontend/src/components/MgmtStatus.dom.test.jsx frontend/src/utils/mgmtReport.js \
        frontend/src/utils/mgmtReport.test.js frontend/src/services/api.js \
        frontend/src/components/NIfTIViewer.jsx frontend/src/components/NIfTIViewer.dom.test.jsx \
        frontend/src/components/ClinicalReportContent.jsx \
        frontend/src/components/ClinicalReportContent.dom.test.jsx
git commit -m "feat(ui): MGMT-статус по кнопке в панели визуализации и в отчёте"
```

---

### Task 4: Документация

**Files:**
- Modify: `CLAUDE.md`, `KNOWN_ISSUES.md`, `services/mgmt-clf/manifest.yaml`,
  `services/mgmt-clf/vendor/PROVENANCE.md`, `README` таблицы этапов

- [ ] **Step 1: Привести документацию к фактам**

`CLAUDE.md`: строка `scripts/01..08_*.py`, таблица этапов без строки 09,
абзац про `stage_09_mgmt_status.enabled` заменить на «считается по кнопке в
клиническом отчёте», упоминание `analysis_services` без «этапа 09».
`KNOWN_ISSUES.md` KI-089: дописать, что расчёт выведен из пайплайна и почему
(невидимый этап читается как зависание), и зафиксировать компромисс по
качеству модели в подсказке. `manifest.yaml` — комментарий «Stage 09 reads
output.kind» переписать под вызов из бэкенда.

- [ ] **Step 2: Проверить, что документация не расходится с кодом**

Run: `grep -rn "этап 09\|stage_09\|09_mgmt" --include="*.md" --include="*.yaml" . | grep -v docs/superpowers`
Expected: совпадения только там, где речь о пересмотре

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md KNOWN_ISSUES.md services/mgmt-clf/manifest.yaml \
        services/mgmt-clf/vendor/PROVENANCE.md
git commit -m "docs(mgmt): расчёт по требованию вместо этапа пайплайна"
```
