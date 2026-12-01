# Передача событий и свода в СИГМУ — план реализации

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** События о результате и свод за период уходят в точку приёма СИГМЫ сами, без участия врача, и не теряются при её недоступности.

**Architecture:** `sigma_client` знает только про HTTP платформы, `sigma_outbox` — только про очередь и пригодность документа. Оркестратор в конце прогона кладёт события в очередь и пытается вывезти её целиком, поэтому каждый успешный прогон вывозит и чужое застрявшее. Регистрация источников и отправка свода — отдельные скрипты. Проверяется всё против собственного эмулятора точки приёма.

**Tech Stack:** Python 3.12, requests, FastAPI (эмулятор), jsonschema, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-12-01-sigma-event-delivery-design.md`

## Global Constraints

- Тело запроса — `{"msg": {...}}`; схема источника проверяет содержимое `msg`.
- **Завершающий `/`** в пути `/events/` обязателен: без него 401, а не 404.
- Успех отправки — **HTTP 201 с телом `"ok"`**.
- Пять полей ПМИ лежат **наверху** `msg`: `Id`, `modality` (`"Mri"`), `timestamp` (ISO 8601, UTC+7, суффикс `+07:00`), `source`, `description` (`normal` | `glioblastoma` | `multiple sclerosis`). Рядом — `payload` с `correlation_id`.
- `Id = sha256(SIGMA_ID_SALT + original_patient_id).hexdigest()[:16]`.
- Ошибка отправки **никогда** не выходит наружу из прогона: обработка уже состоялась.
- `enabled: false` в `configs/sigma.yaml` — события не копятся и не отправляются.
- `contour` (`emulator` | `external`) печатается в журнале при каждой отправке и пишется в след доставки.
- Секреты только в `.env`, в гит не идут. `configs/sigma.yaml` коммитится и UUID внешнего контура не содержит.
- Тесты пишут только в `tmp_path`; сеть в тестах не используется.
- Коммит и push — только по явной просьбе владельца.

## Review Focus

1. **`SIGMA_ID_SALT` не задана при `enabled: true`** — отказ с внятным текстом при первом использовании, а не хеширование с пустой солью: такой `Id` обратим перебором и молча неверен (тест в задаче 1).
2. **Файл очереди повреждён или нечитаем** — прогон не падает, и новые события не теряются молча (тест в задаче 5).
3. **Два прогона вывозят очередь одновременно** — запись не теряется и не отправляется дважды (тест в задаче 5).
4. **Точка приёма недоступна** — прогон завершается успешно, события остаются в очереди, исключение наружу не выходит (тест в задаче 6).
5. **У пациента нет `original_id`** — событие помечается непригодным с причиной, а не уходит с пустым `Id` (тест в задаче 1).

---

## Структура файлов

| файл | ответственность |
|---|---|
| `backend/sigma_identity.py` *(создать)* | `Id` из больничного номера; единственное место, знающее про соль |
| `backend/sigma_period_stats.py` | правка: `Id` вместо `sub-XXX`, причина непригодности |
| `configs/sigma.yaml` *(создать)* | адреса, контур, имена источников, выключатель |
| `backend/sigma_config.py` *(создать)* | чтение конфига и секретов |
| `backend/sigma_client.py` *(создать)* | транспорт платформы |
| `backend/sigma_outbox.py` *(создать)* | очередь, пригодность, вывоз |
| `orchestrator.py` | правка: после записи событий — положить и вывезти |
| `services/sigma-emulator/` *(создать)* | точка приёма |
| `scripts/sigma_register_sources.py` *(создать)* | регистрация двух источников |
| `scripts/sigma_send_period_stats.py` *(создать)* | свод за период |
| `scripts/sigma_flush_outbox.py` *(создать)* | вывоз по требованию |

---

## Задача 1: `Id` как солёный хеш

**Files:**
- Create: `backend/sigma_identity.py`
- Modify: `backend/sigma_period_stats.py` (`write_run_events`)
- Test: `backend/test_sigma_identity.py`, `backend/test_sigma_period_stats.py`

**Interfaces:**
- Produces: `event_id(original_patient_id: str, salt: str) -> str` — 16 шестнадцатеричных знаков; `IdentityError` при пустой соли или пустом номере.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_same_patient_gives_the_same_id():
    assert event_id("X116441", "s") == event_id("X116441", "s")

def test_different_patients_differ():
    assert event_id("X116441", "s") != event_id("P68571", "s")

def test_salt_changes_the_id():
    """Смена соли делает того же человека другим — отсюда запрет её менять."""
    assert event_id("X116441", "a") != event_id("X116441", "b")

def test_id_is_sixteen_hex_chars():
    value = event_id("X116441", "s")
    assert len(value) == 16 and all(c in "0123456789abcdef" for c in value)

def test_empty_salt_is_refused():
    """Без соли хеш короткого больничного номера перебирается за секунды."""
    with pytest.raises(IdentityError):
        event_id("X116441", "")

def test_empty_patient_number_is_refused():
    with pytest.raises(IdentityError):
        event_id("", "s")
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest backend/test_sigma_identity.py -q`
Expected: FAIL, `ModuleNotFoundError: sigma_identity`

- [ ] **Шаг 3: Реализовать `event_id` в `backend/sigma_identity.py`**

`sha256((salt + original_patient_id).encode("utf-8")).hexdigest()[:16]`. Соль и номер приводятся `strip()`; пустое любое из двух — `IdentityError`.

- [ ] **Шаг 4: Научить `write_run_events` ставить этот `Id`**

Номер берётся из `bids_organized/dataset_mapping.json`: `patients[<sub>]["original_id"]`. Соль — из `SIGMA_ID_SALT`. Сессия без `original_id` или при пустой соли **события не получает**, а попадает в возвращаемый список непригодных с причиной.

Подпись меняется:
`write_run_events(...) -> tuple[Optional[Path], list[dict]]`, где второй элемент — `[{"session": "...", "reason": "..."}]`.

- [ ] **Шаг 5: Тест на новое поведение в `test_sigma_period_stats.py`**

```python
def test_event_id_is_the_hashed_hospital_number(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    path, unusable = _run_with_mapping(tmp_path, {"sub-001": "X116441"})
    assert json.loads(path.read_text())[0]["Id"] == event_id("X116441", "test-salt")
    assert unusable == []

def test_session_without_a_hospital_number_is_reported_not_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    path, unusable = _run_with_mapping(tmp_path, {"sub-001": None})
    assert unusable == [{"session": "sub-001_ses-001", "reason": "нет original_id"}]
    assert json.loads(path.read_text()) == []
```

- [ ] **Шаг 6: Прогнать оба набора**

Run: `venv/bin/python -m pytest backend/test_sigma_identity.py backend/test_sigma_period_stats.py -q`
Expected: PASS

---

## Задача 2: Конфигурация и выключатель

**Files:**
- Create: `configs/sigma.yaml`, `backend/sigma_config.py`
- Modify: `.env.example`
- Test: `backend/test_sigma_config.py`

**Interfaces:**
- Produces: `load_sigma_config(path=None) -> SigmaConfig` с полями `enabled: bool`, `contour: str`, `endpoint: str` (уже выбранный по контуру), `keycloak_url`, `realm`, `client_id`, `redirect_uri`, `sources: dict[str, SourceSpec]`; `SourceSpec` — `name`, `domain`, `ip`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_endpoint_follows_the_contour(tmp_path):
    cfg = _write(tmp_path, contour="emulator")
    assert load_sigma_config(cfg).endpoint.endswith("/api-gateway")
    assert load_sigma_config(cfg).contour == "emulator"

def test_disabled_config_loads_and_says_so(tmp_path):
    assert load_sigma_config(_write(tmp_path, enabled=False)).enabled is False

def test_unknown_contour_is_refused(tmp_path):
    with pytest.raises(ValueError):
        load_sigma_config(_write(tmp_path, contour="prod"))

def test_endpoint_never_keeps_a_trailing_slash(tmp_path):
    """Базовый URL без завершающего слеша — требование инструкции."""
    cfg = _write(tmp_path, emulator_url="http://e:5003/api-gateway/")
    assert not load_sigma_config(cfg).endpoint.endswith("/")
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest backend/test_sigma_config.py -q`
Expected: FAIL, `ModuleNotFoundError`

- [ ] **Шаг 3: Написать `configs/sigma.yaml`**

Содержимое — из раздела «Конфигурация» спецификации, дословно, с комментарием у `ip`, что для внешнего контура подсеть выдаёт оператор, и у `client_id`/`redirect_uri`, что значения временные, из чужого примера.

- [ ] **Шаг 4: Реализовать `load_sigma_config`**

Неизвестный `contour` — `ValueError` с перечислением известных. Завершающий `/` у адреса снимается.

- [ ] **Шаг 5: Дописать `.env.example`**

`SIGMA_ID_SALT` с пометкой: **терять и менять нельзя** — при смене тот же человек получает новый `Id` и в статистике становится двумя людьми.

- [ ] **Шаг 6: Убедиться, что тесты проходят**

Run: `venv/bin/python -m pytest backend/test_sigma_config.py -q`
Expected: PASS

---

## Задача 3: Транспорт `sigma_client`

**Files:**
- Create: `backend/sigma_client.py`
- Test: `backend/test_sigma_client.py`

**Interfaces:**
- Consumes: `SigmaConfig` из задачи 2.
- Produces: `SigmaClient(endpoint_url, *, app_id=None, app_secret=None, user_email=None, user_password=None, keycloak_url=None, realm="sigma", client_id=None, redirect_uri=None, timeout=15.0)` с методами `user_token() -> str`, `app_token() -> str`, `register_source(name, description, domain, ip, data_schema) -> str`, `send_event(source_id, msg) -> dict`, `list_events(source_id, *, processed=False, limit=100) -> list`; `SigmaError`.

- [ ] **Шаг 1: Написать падающий тест (сеть замокана)**

```python
def test_event_url_keeps_the_trailing_slash(monkeypatch):
    """Без завершающего слеша шлюз отвечает 401, а не 404."""
    seen = _capture_post(monkeypatch, status=201, body='"ok"')
    SigmaClient("http://x/api-gateway").send_event("S1", {"Id": "a"})
    assert seen["url"] == "http://x/api-gateway/events/sources/S1/events/"

def test_event_is_wrapped_in_msg(monkeypatch):
    seen = _capture_post(monkeypatch, status=201, body='"ok"')
    SigmaClient("http://x/api-gateway").send_event("S1", {"Id": "a"})
    assert seen["json"] == {"msg": {"Id": "a"}}

def test_non_201_raises_with_the_body(monkeypatch):
    _capture_post(monkeypatch, status=422, body='{"detail":"bad"}')
    with pytest.raises(SigmaError) as excinfo:
        SigmaClient("http://x/api-gateway").send_event("S1", {})
    assert "422" in str(excinfo.value) and "bad" in str(excinfo.value)

def test_app_token_is_reused_until_it_nearly_expires(monkeypatch):
    """300 секунд жизни; ходить в Keycloak на каждое событие незачем."""
    calls = _capture_token(monkeypatch, expires_in=300)
    client = SigmaClient("http://x/api-gateway", app_id="A", app_secret="S")
    client.app_token(); client.app_token()
    assert calls["count"] == 1

def test_register_source_accepts_both_answer_shapes(monkeypatch):
    """Инструкция отдаёт карточку, пример другой команды — строку-URL."""
    for body, expected in (('{"id": "U1"}', "U1"), ('"http://x/events/sources/U1"', "U1")):
        _capture_post(monkeypatch, status=201, body=body)
        assert SigmaClient("http://x/api-gateway").register_source(
            "n", "d", "dom", "0.0.0.0/0", {"type": "object"}) == "U1"
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest backend/test_sigma_client.py -q`
Expected: FAIL, `ModuleNotFoundError`

- [ ] **Шаг 3: Реализовать `SigmaClient`**

`user_token` — Authorization Code + PKCE без браузера по образцу `"/home/ubuntu/Загрузки/Telegram Desktop/main (3).py"`: GET страницы входа, разбор `action` формы, POST учётных данных с `allow_redirects=False`, код из `Location`, обмен на токены. Сверка `state` обязательна.

`app_token` — `client_credentials`, `client_id=app-<app_id>`, тело form-urlencoded; кэш с запасом 30 секунд до истечения.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `venv/bin/python -m pytest backend/test_sigma_client.py -q`
Expected: PASS

---

## Задача 4: Эмулятор точки приёма

**Files:**
- Create: `services/sigma-emulator/{app.py,Dockerfile,requirements.txt,README.md}`
- Modify: `docker-compose.yml`
- Test: `services/sigma-emulator/test_app.py`

**Interfaces:**
- Produces: HTTP-контракт из спецификации; хранилище — JSON-файл по пути из `SIGMA_EMULATOR_STORE`.

- [ ] **Шаг 1: Написать падающий тест (TestClient, без сети)**

```python
def test_accepted_event_is_stored_unchanged():
    """Шаг 3 таблицы 21: принятое видно в неизменном виде."""
    source = _register(client)
    msg = {"Id": "a", "modality": "Mri", "timestamp": "2026-12-01T10:00:00Z",
           "source": "FCN", "description": "glioblastoma",
           "payload": {"correlation_id": "c1"}}
    assert client.post(f"/api-gateway/events/sources/{source}/events/",
                       json={"msg": msg}).status_code == 201
    stored = client.get(f"/api-gateway/events/sources/{source}/events/").json()
    assert stored[0]["msg"] == msg

def test_success_body_is_the_string_ok():
    assert _post_valid(client).json() == "ok"

def test_missing_trailing_slash_is_401():
    """Так ведёт себя шлюз: правило публичного маршрута не совпадает."""
    source = _register(client)
    assert client.post(f"/api-gateway/events/sources/{source}/events",
                       json={"msg": {}}).status_code == 401

def test_body_without_msg_is_422():
    source = _register(client)
    assert client.post(f"/api-gateway/events/sources/{source}/events/",
                       json={"Id": "a"}).status_code == 422

def test_msg_violating_the_source_schema_is_422():
    """Строгое прочтение: описание, отметка времени и payload обязательны."""
    source = _register(client)
    assert client.post(f"/api-gateway/events/sources/{source}/events/",
                       json={"msg": {"Id": "a"}}).status_code == 422

def test_inactive_source_is_403():
    source = _register(client, active=False)
    assert _post_valid(client, source).status_code == 403
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest services/sigma-emulator/test_app.py -q`
Expected: FAIL, нет модуля

- [ ] **Шаг 3: Реализовать эмулятор**

FastAPI, четыре маршрута из спецификации. Проверка `msg` — `jsonschema` по `data_schema` источника плюс строгое прочтение базовой схемы (`description`, `timestamp`, `payload` обязательны). Хранилище читается и пишется целиком, под файловой блокировкой.

- [ ] **Шаг 4: Зарегистрировать сервис**

`docker-compose.yml`: `sigma-emulator`, профиль `full`, **без публикации порта**, том для хранилища, `TZ=Asia/Novosibirsk`.

- [ ] **Шаг 5: Убедиться, что тесты проходят**

Run: `venv/bin/python -m pytest services/sigma-emulator/test_app.py -q`
Expected: PASS

---

## Задача 5: Очередь и пригодность документа

**Files:**
- Create: `backend/sigma_outbox.py`
- Test: `backend/test_sigma_outbox.py`

**Interfaces:**
- Consumes: `SigmaClient` (задача 3), `SigmaConfig` (задача 2).
- Produces: `enqueue(items: list[dict], path: Path) -> int`; `flush(path: Path, client, source_ids: dict[str, str], *, contour: str) -> FlushResult` с полями `sent`, `skipped_as_duplicate`, `failed`, `unusable`; `validate(msg: dict) -> Optional[str]` — причина непригодности или `None`.
- **`payload` с `correlation_id` добавляет `enqueue`, а не `write_run_events`.** В `sigma_events.json` лежат ровно пять полей таблицы 20 — этот файл читает комиссия, и лишнее поле там только мешает. Корреляция нужна транспорту, поэтому и появляется на входе в очередь.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_empty_source_is_unusable_not_sent():
    """Комиссия проверяет ЗНАЧЕНИЯ пяти полей; пустая организация их провалит."""
    assert "организац" in validate(_msg(source=""))

def test_description_outside_the_contract_is_unusable():
    assert validate(_msg(description="tumour")) is not None

def test_valid_message_passes():
    assert validate(_msg()) is None

def test_enqueue_adds_the_payload_with_the_correlation_id(tmp_path):
    """Пять полей ПМИ приходят из файла событий, payload добавляем здесь."""
    path = tmp_path / "outbox.json"
    enqueue([{"kind": "event", "source": "events", "msg": _msg(),
              "correlation_id": "r1:abc:2026-12-01T10:00:00Z"}], path)
    msg = json.loads(path.read_text())[0]["msg"]
    assert msg["payload"] == {"correlation_id": "r1:abc:2026-12-01T10:00:00Z"}
    assert set(msg) == {"Id", "modality", "timestamp", "source",
                        "description", "payload"}

def test_successful_send_leaves_the_queue(tmp_path):
    path = tmp_path / "outbox.json"
    enqueue([_item()], path)
    result = flush(path, _client_ok(), {"events": "S1"}, contour="emulator")
    assert result.sent == 1 and json.loads(path.read_text()) == []

def test_failed_send_keeps_the_item_and_counts_the_attempt(tmp_path):
    path = tmp_path / "outbox.json"
    enqueue([_item()], path)
    result = flush(path, _client_down(), {"events": "S1"}, contour="emulator")
    assert result.failed == 1
    kept = json.loads(path.read_text())
    assert len(kept) == 1 and kept[0]["attempts"] == 1 and kept[0]["last_error"]

def test_duplicate_is_skipped_not_resent(tmp_path):
    """Идемпотентности у платформы нет: повтор создал бы вторую запись."""
    path = tmp_path / "outbox.json"
    enqueue([_item(correlation_id="c1")], path)
    result = flush(path, _client_with_existing("c1"), {"events": "S1"},
                   contour="emulator")
    assert result.skipped_as_duplicate == 1 and result.sent == 0

def test_duplicate_scan_covers_processed_too(tmp_path):
    """При processed=false платформа отдаёт только level IS NULL."""
    client = _client_with_existing("c1", only_when_processed=True)
    enqueue([_item(correlation_id="c1")], tmp_path / "o.json")
    assert flush(tmp_path / "o.json", client, {"events": "S1"},
                 contour="emulator").skipped_as_duplicate == 1

def test_corrupt_queue_does_not_lose_the_new_items(tmp_path):
    """Повреждённый файл — не повод потерять то, что кладут сейчас."""
    path = tmp_path / "outbox.json"
    path.write_text("{не json")
    assert enqueue([_item()], path) == 1
    assert len(json.loads(path.read_text())) == 1

def test_concurrent_flush_does_not_drop_entries(tmp_path):
    """Два прогона могут вывозить очередь одновременно."""
    path = tmp_path / "outbox.json"
    enqueue([_item(correlation_id=f"c{i}") for i in range(10)], path)
    _flush_in_two_threads(path)
    assert json.loads(path.read_text()) == []
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest backend/test_sigma_outbox.py -q`
Expected: FAIL, `ModuleNotFoundError`

- [ ] **Шаг 3: Реализовать очередь**

Чтение и запись целиком под файловой блокировкой (`fcntl.flock`). Нечитаемый файл считается пустой очередью, а прежнее содержимое сохраняется рядом как `.corrupt-<метка>`, чтобы не потерять молча. Непригодный документ в очереди помечается `unusable` с причиной и больше не отправляется.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `venv/bin/python -m pytest backend/test_sigma_outbox.py -q`
Expected: PASS

---

## Задача 6: Отправка в конце прогона

**Files:**
- Modify: `orchestrator.py` (`_write_sigma_events`)
- Test: `test_orchestrator_sigma_send.py`

**Interfaces:**
- Consumes: `enqueue`, `flush` (задача 5), `load_sigma_config` (задача 2).

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_unreachable_platform_does_not_fail_the_run(tmp_path, monkeypatch):
    """Обработка состоялась; аналитика не вправе её испортить."""
    monkeypatch.setattr(sigma_outbox, "flush", _raises(ConnectionError))
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)
    # исключение не поднялось

def test_events_stay_queued_when_sending_fails(tmp_path, monkeypatch):
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)
    assert len(json.loads(_outbox(tmp_path).read_text())) == 1

def test_disabled_config_queues_nothing(tmp_path):
    _write_sigma_events(_config(tmp_path, enabled=False), ROOT, _ok_stats(),
                        NOW, False, LOG)
    assert not _outbox(tmp_path).exists()

def test_contour_is_named_in_the_log(tmp_path, caplog):
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)
    assert "emulator" in caplog.text
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest test_orchestrator_sigma_send.py -q`
Expected: FAIL

- [ ] **Шаг 3: Дополнить `_write_sigma_events`**

После записи файла: при `enabled` — положить события в очередь и вызвать `flush` по **всей** очереди. Любое исключение ловится и пишется предупреждением, как уже делает запись файла. Исход — в `{output}/logs/sigma_delivery.json` с `contour` и адресом.

- [ ] **Шаг 4: Убедиться, что тесты проходят и оркестратор цел**

Run: `venv/bin/python -m pytest test_orchestrator_sigma_send.py test_*.py -q`
Expected: PASS

---

## Задача 7: Три скрипта

**Files:**
- Create: `scripts/sigma_register_sources.py`, `scripts/sigma_send_period_stats.py`, `scripts/sigma_flush_outbox.py`
- Test: `scripts/test_sigma_scripts.py`

**Interfaces:**
- Consumes: всё из задач 2, 3, 5; `build_period_stats` из `backend/sigma_period_stats.py`.

- [ ] **Шаг 1: Написать падающий тест**

```python
def test_register_writes_both_source_ids(tmp_path, monkeypatch):
    _run_register(tmp_path, monkeypatch)
    saved = json.loads((tmp_path / "sigma_sources.json").read_text())
    assert set(saved) == {"events", "stats"}

def test_send_stats_queues_one_document_with_period_correlation(tmp_path):
    _run_send_stats(tmp_path, start="2026-12-01", end="2026-12-02")
    item = json.loads(_outbox(tmp_path).read_text())[0]
    assert item["correlation_id"] == "2026-12-01T00:00:00Z:2026-12-02T00:00:00Z"
    assert item["source"] == "stats"

def test_stats_delivery_trace_is_outside_any_run(tmp_path):
    """Свод покрывает много прогонов, поэтому его след общий."""
    _run_send_stats(tmp_path, start="2026-12-01", end="2026-12-02")
    trace = json.loads((tmp_path / "sigma_delivery_stats.json").read_text())
    assert trace["attempts"][0]["correlation_id"].startswith("2026-12-01")
    assert trace["contour"] == "emulator"

def test_two_periods_leave_two_entries(tmp_path):
    """Шаг 4 таблицы 22: тренд виден по двум записям."""
    _run_send_stats(tmp_path, start="2026-12-01", end="2026-12-02")
    _run_send_stats(tmp_path, start="2026-12-02", end="2026-12-03")
    trace = json.loads((tmp_path / "sigma_delivery_stats.json").read_text())
    assert len(trace["attempts"]) == 2

def test_send_refuses_when_sources_are_not_registered(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        _run_send_stats(tmp_path, registered=False)
    assert "sigma_register_sources" in str(excinfo.value)
```

- [ ] **Шаг 2: Убедиться, что тест падает**

Run: `venv/bin/python -m pytest scripts/test_sigma_scripts.py -q`
Expected: FAIL

- [ ] **Шаг 3: Реализовать три скрипта**

Регистрация кладёт UUID в `backend/data/sigma_sources.json`; схемы источников — из спецификации, с `minLength: 1` у `source`. Отправка свода зовёт `build_period_stats`, кладёт документ в очередь, вывозит её и дописывает исход в общий след `backend/data/sigma_delivery_stats.json` — внутрь каталога прогона его класть нельзя, свод покрывает много прогонов. Отсутствие кэша источников — выход с текстом, называющим скрипт регистрации.

- [ ] **Шаг 4: Убедиться, что тесты проходят**

Run: `venv/bin/python -m pytest scripts/ -q`
Expected: PASS

---

## Задача 8: Сквозная проверка против эмулятора

- [ ] **Шаг 1: Поднять стек**

Run: `docker compose --profile full up -d web sigma-emulator`

- [ ] **Шаг 2: Зарегистрировать источники**

Run: `docker compose exec web python scripts/sigma_register_sources.py`
Expected: два UUID, `backend/data/sigma_sources.json` создан

- [ ] **Шаг 3: Прогнать исследования и убедиться, что событие уехало само**

Прогон `data/pmi_checks/main_nsk48/input` из интерфейса. Ожидается: в `logs/sigma_delivery.json` запись с `201`, `"ok"` и `contour: emulator`; в журнале строка с контуром; очередь пуста.

- [ ] **Шаг 4: Проверить неизменность на стороне приёмника (таблица 21, шаг 3)**

Сравнить `msg` из листинга эмулятора с `logs/sigma_events.json`: совпадение побайтно.

- [ ] **Шаг 5: Проверить выживание при недоступности (анти-цель)**

Остановить эмулятор, прогнать ещё раз. Ожидается: прогон **успешен**, событие осталось в очереди. Поднять эмулятор, прогнать третий раз — уехали оба.

- [ ] **Шаг 6: Свод за два периода (таблица 22, шаги 3–4)**

Run: `docker compose exec web python scripts/sigma_send_period_stats.py --start ... --end ...` дважды с разными периодами
Expected: две записи в источнике свода с разными `studies_total`

- [ ] **Шаг 7: Прогнать все наборы тестов**

Run: `venv/bin/python -m pytest backend/ -q && venv/bin/python -m pytest test_*.py scripts/ utils/ services/sigma-emulator/ -q`
Expected: PASS
