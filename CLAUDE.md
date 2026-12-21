# MRI AI Service

ИИ-сервис диагностики поражений головного мозга по МРТ. Пайплайн DICOM → BIDS → NIfTI → QA → предобработка → сегментация → нативная маска → анатомическая локализация. Два типа поражений: глиобластома и рассеянный склероз. Модели — отдельные микросервисы (задел под МАС). Интеграция с Kappa (курация датасетов) и 3D Slicer (ручная правка масок).

Owner: Kate. Milestone: v1.0 / Этап 6 Production Readiness (`ROADMAP.md`). Баги и долг: `KNOWN_ISSUES.md`. README.md устарел (Flask, старое дерево) — этому файлу и `ROADMAP.md` верить больше.

## Commands

```bash
# Полный стек (web :8000 + gbm-seg :5000 + ms-seg :5001, GPU)
docker compose --profile full up --build

# Пайплайн без веба
source venv/bin/activate
python orchestrator.py --config pipeline_config.yaml

# Slicer-агент (экспертное редактирование масок) — на хосте, свой venv (fastapi, uvicorn, httpx)
python3 -m venv ~/.venvs/slicer-agent && ~/.venvs/slicer-agent/bin/pip install -r slicer/requirements.txt
~/.venvs/slicer-agent/bin/python slicer/slicer_agent.py

# Тесты (файлы лежат рядом с кодом, не в tests/ — эта папка в .gitignore)
source venv/bin/activate
python -m pytest backend/ -q
python -m pytest test_*.py -q
python -m pytest scripts/ -q
python -m pytest utils/ -q
python -m pytest $(git ls-files 'services/*/src/test_*.py') -q   # только своим прогоном: наборы сервисов правят sys.path и ломают сборку backend/
python -m pytest --import-mode=importlib $(git ls-files 'tests/*.py' | grep /test_) -q   # tracked tests/; resource/ clashes with stdlib without importlib
cd frontend && npm run lint
cd frontend && npm test          # vitest, чистые функции без браузера
```

Локальный frontend-dev: `cd frontend && npm run dev` (Vite проксирует `/api` и `/ws` на `:8000`).

## Architecture

```
orchestrator.py          # CLI-запуск этапов из pipeline_config.yaml
backend/                 # FastAPI: запуски, реестр пациентов, Kappa, маски, WS
frontend/                # React 19 + Ant Design + NiiVue, axios в src/services/api.js
scripts/01..08_*.py      # этапы пайплайна (+ preprocessing_steps/, quality_metrics/)
scripts/mgmt_status.py   # MGMT: не этап, считается по кнопке врача (бэкенд зовёт его сам)
services/gbm-seg         # nnUNet v1, Quart, порт 5000, lesion_type=glioblastoma
services/ms-seg          # nnUNet v2 + CATMIL, порт 5001, lesion_type=multiple_sclerosis
services/common/         # ServiceBase, контракт /predict (JSON с путями, shared volume)
utils/config_loader.py   # YAML, lesion_types, пути этапов
slicer/                  # агент для ручного редактирования сегментации
agents/                  # пустой резерв под будущих МАС-агентов
docs/superpowers/        # specs/ и plans/ на каждую задачу
```

Поток: UI/CLI → `backend/pipeline_manager.py` пишет runtime-конфиг → `orchestrator.py` гоняет этапы → stage 06 POST на сервис из `configs/services.yaml` → результаты в `root_output_dir` (логи в `{output}/logs`) → загрузка в Kappa.

Docker: 3 образа (`web`, `service-gbm-seg`, `service-ms-seg`). `web` ограничен 20g RAM. Контейнеры монтируют `/home:/home` и `./demo_workspace:/workspace` — хостовые пути работают внутри. `pipeline_config.yaml` смонтирован в web, правки подхватываются без rebuild.

## Pipeline stages

| # | Script | Output dir key | Notes |
|---|---------|----------------|-------|
| 01 | `01_reorganize_folders.py` | `bids_organized` | анонимизация, BIDS, completeness по `lesion_types.yaml` |
| 02 | `metadata_extractor.py` | `metadata` | обычно **выключен** (теги уже сняты) |
| 03 | `03_convert_to_nifti.py` | `nifti` | |
| 04 | `04_assess_quality.py` | `quality_reports` | тяжёлый по RAM; workers подобраны под 20g |
| 05 | `05_preprocessing.py` | `preprocessed` | ANTs/FSL; GBM: reference t1c; MS: t1 |
| 06 | `06_segmentation.py` | `segmentation` | диспетчер по `configs/services.yaml` |
| 07 | `07_inverse_transform.py` | `segmentation` | маска в native space |
| 08 | `08_lobar_localization.py` | `segmentation` | GBM: lobar/volume; MS: McDonald zones |

UI в `backend/config.py` нумерует этапы 1–7, пропуская выключенный metadata — не путать с номерами скриптов 01–08.

Запуск можно остановить из UI и затем возобновить. Остановка мгновенная (убийство process-group). При возобновлении настройки предобработки сравниваются со снимком остановленного запуска.

`lesion_type` прокидывается из UI/CLI в `config['general']['lesion_type']`. Канон модальностей: `configs/lesion_types.yaml`. Не хардкодить `{t1,t1c,t2,t2fl}`.

## Key files

- `pipeline_config.yaml` — мастер-конфиг (пути, workers, enable этапов)
- `configs/lesion_types.yaml` — required modalities + reference + reports
- `configs/services.yaml` — `services` выбирает сервис по типу поражения,
  `analysis_services` — по идентификатору анализа (`mgmt`)
- `configs/kappa_datasets.yaml` — Kappa dataset id по lesion_type
- `configs/roles.yaml` — логин Kappa → роль (`radiologist` / `expert`), ПМИ таблица 18
- `configs/quality_config.yaml` — пороги оценки качества, откалиброваны по клинической выборке
- `configs/ms_tracking_config.yaml` — вкладка траекторий очагов РС: `enabled` (откат) и `comparison_mode` (сравнение методов, закрывается врачом) — ключи раздельные
- `data/templates/lobar_atlas/lobar_mapping.json` — общий источник названий, цветов и порядка долей для отчёта и API палитры; во фронтенде не дублируется.
- `backend/schema.sql` — SQLite-схема (не Postgres/Mongo)
- `backend/data/` — volume: `brain_lesion.db` создаётся при первом запуске
- `docs/SPEC.md` — MAS-рефакторинг; актуальный статус — `ROADMAP.md`

## Data stores

- SQLite `backend/data/brain_lesion.db`: pipeline_runs, patient_registry, mask_versions, Kappa sessions, validations, preprocessing_versions
- Kappa: auth `https://kappa.nsu.ru:8061/user-micro-services/v2`, data `.../data-micro-services/v2` (`backend/kappa_auth.py`, `kappa_client.py`, `kappa_uploader.py`). v1 закрыт 13.11.2026 — любой путь под ним отдаёт 401 с пустым телом от nginx (KI-081, KI-082)
- Сессии Kappa в БД, `kappa_session_id` на фронте в localStorage

Секреты: `.env` (не коммитить). Логины Kappa не класть в git/логи.

## Workflow

Ветки: `feat/*`, `fix/*`, `chore/*` от `main`. На задачу: spec в `docs/superpowers/specs/`, план в `docs/superpowers/plans/`, согласовать до кода. Реализация по шагам с проверкой. Коммит и push — только по явной просьбе. Merge commit, не squash.

## Testing

Тесты: `backend/test_*.py`, корневые `test_*.py`, часть в `scripts/` и `utils/`. Папка `tests/` в `.gitignore` — новые тесты туда не класть (отслеживаемые там старые — запускать как в Commands). С 2026-10-23 все наборы зелёные (KI-063) — красный тест теперь значит регрессию, а не фон. Тесты не пишут в рабочие конфиги и в корень репо: только `tmp_path`. CI пока нет. Покрытие наращиваем на затронутых путях, не «тесты ради тестов». Frontend: ESLint (`npm run lint`), форматтера Python в репо нет.

## Gotchas

- **На машине, которая давно не обновлялась, таблица нумерации может быть в
  старом формате** (per-lesion-type вместо scope). Проверять и переводить **до
  первого прогона**, в первую очередь на баргузине:
  `python scripts/migrate_bids_allocation_scopes.py` — сухой прогон, ничего не
  меняет и показывает, что переедет; затем тот же вызов с `--apply`. Иначе
  миграция запустится сама при первом обращении к таблице (KI-060) — путь
  рабочий, но осознанный перевод лучше: видно, что и куда уходит, и копия БД
  делается в понятный момент. Гонка двух процессов на этом пути исправлена
  (KI-079), до фикса одновременное обращение бэкенда и этапа 01 давало
  `no such column: lesion_type`.
- **Скрипт, который логинится в Kappa, обязан выходить.** v2 ограничивает число
  одновременно активных сессий, и каждый вход держит слот устройства около
  недели (KI-083). Диагностические пробы, логинившиеся «на разок», исчерпали
  квоту и заблокировали вход всем. В коде для этого есть
  `kappa_auth.release_kappa_session(token)`; «выйти везде» в API Kappa нет, так
  что разгребать потом нечем.
- **На баргузине стек поднимать только со своим override.**
  `docker-compose.barguzin.yml` — это не удобство, а защита: он привязывает
  порты к `127.0.0.1` (базовый файл слушает `0.0.0.0`, то есть открывает UI с
  клиническими данными всей сети), монтирует `/mnt/datastorage` во все три
  сервиса и ставит `restart: unless-stopped`. Обычный `docker compose up`
  молча снимает всё три. Чтобы не помнить про флаги, на баргузине в `.env`
  (вне git) прибит `COMPOSE_FILE=docker-compose.yml:docker-compose.barguzin.yml`
  — но явный `-f` в командной строке **перебивает** эту переменную, а не
  добавляется к ней: либо передавать оба файла, либо ни одного.
- **Происхождение данных фиксируется на старте прогона, не на выгрузке.**
  `pipeline_runs.preprocessing_id` и `kappa_dataset_id` закрепляются при
  старте (`numbering.pin_preprocessing_id`, `numbering.scope_for_run`), а
  выгрузка их читает: отложенная доставка может случиться через дни или
  месяцы, и живой конфиг к тому времени другой (KI-085). Считать что-либо из
  `configs/preprocessing_config.yaml` в момент выгрузки — значит пометить
  данные чужими настройками. История версий — таблица
  `preprocessing_versions` в БД; `configs/preprocessing_versions.json` только
  читается, писать в него из приложения нельзя (он в гите, `configs/`
  смонтирован на запись).
- **Деперсонализация: действие задаётся у тега, а не флагом.** В
  `configs/dicom_tags.yaml` четвёртый элемент — `keep` / `remove` /
  `pseudonym` / `strip` (прежние `true`/`false` работают). `pseudonym` пишет
  в `PatientID`/`PatientName` значение `sub-XXX` вместо удаления — ПМИ ждёт
  замены на деперсонализированный идентификатор. `strip` снимает тег и **не**
  кладёт его в ключ `metadata/*.json`: ключ уже хранит ФИО и больничный
  номер, расширять его незачем. Оставлены сознательно `StudyInstanceUID`,
  `SeriesInstanceUID`, `StudyDate`, `SeriesDescription` — на них держатся
  `study_hash` (дедупликация выгрузки и реестра), группировка сессий и
  определение модальностей; причины записаны в самом конфиге.
- **Проверка деперсонализации не читает конфиг анонимизации.**
  `utils/deidentification.py` несёт свой список атрибутов по DICOM PS3.15.
  Это не дублирование: тег, забытый в конфиге, иначе был бы невидим и для
  анонимизатора, и для проверки — так и прожила незамеченной дата рождения.
  Ноль проверенных файлов даёт `checked=false`, а не «проверка пройдена».
- **Роли проверяются на сервере, а не только в интерфейсе.** Экспертные
  эндпоинты (правка масок, открытие в Slicer, голосование валидации) зовут
  `roles.require_expert(session_id)` первой строкой: 401 — сессии нет, 403 —
  роль не та. Роль берётся по логину Kappa из `configs/roles.yaml`, у самой
  Kappa понятия наших ролей нет (`userTypeId` — про её модель). Всё
  непонятное — нет файла, битый YAML, опечатка в роли, незнакомый логин —
  даёт `radiologist`, то есть наименьшие права. Файл читается на каждый
  запрос, правка роли работает без перезапуска.
- **Реестр пациентов — одна строка на (исследование, датасет Kappa).** Не на
  исследование: один человек в двух датасетах — это две записи со своими
  `kappa_entity_id` (KI-084). Искать сущность надо с датасетом
  (`find_by_bids_id(key, {dataset_id})`), а `find_by_study_hash` возвращает
  список.
- Не поднимать workers в stage 04/05 без пересчёта RAM: контейнер 20g, иначе OOM хоста. См. комментарии в `pipeline_config.yaml` и KI-042.
- Stage 02 на анонимизированных BIDS ломает смысл — теги уже сняты.
- `skip_existing` + requeue шарят один `output_path`.
- Не коммитить: `data/` (клинические DICOM), веса (`*.pth`, `nnUNet*_data/`, `nnUNet_results/`), `*.db`, `.env`, `demo_workspace/`, `venv/`.
- `venv` живёт на Python 3.12 (`uv`-сборка в `~/.local/share/uv/python/`), а системный python3 на Ubuntu 26.04 — уже 3.14. Пересоздавать venv только так: `uv venv --python 3.12 venv && uv pip install -r requirements.txt`. Через `python3 -m venv` окружение соберётся на 3.14, и `antspyx` (нужен этапу 05) не встанет.
- Новую inference-модель: манифест + наследник `ServiceBase` + запись в `configs/services.yaml` + `lesion_types.yaml`. Контракт — JSON с путями, не multipart.
- Параллелизм этапов разный; простой GPU vs перегруз CPU — смотреть `scripts/performance_monitor.py` и `KNOWN_ISSUES.md`.
- **Динамика РС считается двумя методами, и они расходятся намеренно.**
  `backend/lesion_diff.py` (попарно, дилатация по Чебышёву, порог роста
  «ИЛИ») и `backend/lesion_tracks.py` (сквозные треки, венгерское
  сопоставление, порог «И», есть регресс) живут рядом и дают разные
  вердикты практически у каждого пациента. Это режим сравнения до решения
  врача (KI-088), а не баг. Старый путь **не трогать**: он обслуживает свою
  вкладку, и на этом держится откат.
- **Компоненты для треков берутся из Этапа 08 и заново не выделяются.**
  `scripts/lesion_stats.py` размечает очаги `ndimage_label(binary)` без
  `structure`, то есть scipy-умолчанием — **6-связностью**; апстрим трекинга
  размечает **26-связностью**. Это разное *разбиение* на очаги, а не разная
  нумерация: 26 склеивает диагональные касания. Выделив компоненты заново,
  вкладка траекторий показала бы иные очаги, чем зональный отчёт McDonald и
  подсказка в просмотрщике, которые читают ту же карту меток, и привязать
  зону к треку стало бы нечем. Связность в конфиге трекинга отсутствует
  намеренно: менять её надо в `lesion_stats.py`, вместе со всем отчётом РС
  и уже выгруженным в Каппу.
- **`backend/vendor/` — чужой код, править нельзя.** Правка по месту делает
  ложью «подключено как есть» и закрывает путь к обновлению из апстрима. Вся
  адаптация в модуле рядом; что взято, под какой лицензией и какие функции
  использовать нельзя — в `PROVENANCE.md` рядом с кодом.
- **`services/mgmt-clf/vendor/` тоже не правится.** Порядок каналов, размер
  тензора и порог заданы авторским кодом. Веса `best_auc.ckpt` не коммитятся:
  разместить в `services/mgmt-clf/weights/`, хэш проверяется при старте.
  Если зафиксированная сборка PyTorch не запускает CUDA bfloat16 на GPU,
  сервис использует CPU и помечает результат как не сверенный с CUDA
  (KI-089).
- **MGMT считается по кнопке, а не в пайплайне.** Этапом он был ровно один
  прогон: интерфейс прогона — контракт на семь строк (`ui_stage_script`,
  `TOTAL_STAGES`), восьмая сущность в него не попала и выглядела как
  зависание. Теперь `POST /api/mgmt-report/{run}/{patient}/{session}` считает
  одну сессию, состояние задач живёт в памяти бэкенда
  (`backend/mgmt_jobs.py`), а долговременный результат — отчёт на диске.
  Только глиобластома и только с предобработкой на FSL MNI152 1 мм. Около
  минуты на сессию, и GPU это не меняет: 99 % времени — N4 в авторском
  препроцессинге, сама сеть считается 0.2 с (замер в KI-089). Зажим ITK в два
  потока снят снаружи вендоренного кода (`services/mgmt-clf/src/n4_threads.py`,
  `MGMT_N4_THREADS`, умолчание 8) — измерено, что это меняет вероятность в
  шестом знаке. Пакетный прогон по датасету остался в CLI: `python scripts/mgmt_status.py <preprocessed>
  <segmentation> --service-url http://localhost:5003`.
- **Неимпортированный компонент в JSX роняет весь экран в белое**, и ни
  сборка Vite, ни тесты этого не видят: Vite JSX-идентификаторы не
  разрешает. Статически ловит `react/jsx-no-undef` в `eslint.config.js` — не
  выключать, оно сильнее всего: проверяет все ветки, не добираясь до них.
  Так дважды уезжало в main (`Checkbox`, затем `Tooltip`). Тот же путь с
  18.12.2026 проходится и тестом (`NIfTIViewer.dom.test.jsx` жмёт «Показать
  доли» и ждёт панель) — заглушка NiiVue обязана запоминать холст в
  `attachToCanvas`, иначе сцена не догружается и тест проходит мимо.
- **Фронтовые тесты: чистые функции плюс монтирование.** `npm test` —
  vitest. Логика наложения долей вынесена в
  `frontend/src/utils/lobeOverlay.js` именно ради проверяемости. Заведены
  после двух подряд ошибок, которых не видят ни линтер, ни сборка: поле
  читалось не оттуда, где лежало, а защитный откат маскировал это под
  правдоподобное поведение. Новую чистую логику просмотрщика класть туда же,
  а не в компонент.
- **`npm run lint` сейчас не зелёный гейт**: 17 унаследованных замечаний
  (10 ошибок) в старых компонентах. Сверять надо не «ноль», а «не стало
  больше» (KI-088).
- Номера пациентов (`sub-XXX`) выдаются в рамках датасета Kappa (`utils/bids_allocator.py`), а не глобально по типу поражения. Один и тот же человек в двух датасетах — это два разных номера; искать его нужно по датасету запуска (`pipeline_runs.kappa_dataset_id`, `backend/numbering.py`), а склеивать сессии — по `original_patient_id`. Источник правды о занятых номерах — сам датасет в Kappa (`kappa_dataset_resolver.dataset_floor`), локальная SQLite-таблица лишь кэш с "полом".
