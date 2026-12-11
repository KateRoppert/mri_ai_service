"""Точка приёма СИГМА для демонстрации. Не шлюз: повторяет его контракт.

Порт наружу не публикуется. Бэкенд ходит сюда по имени sigma-emulator.
Хранилище — один JSON-файл, чтобы принятое пережило перезапуск контейнера.
"""
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import jsonschema
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

# Без этого FastAPI сам добавляет слеш и отвечает 307. Шлюз на том же пути
# отвечает 401: правило публичного маршрута просто не совпадает.
app = FastAPI(redirect_slashes=False)

# Базовая схема читается строго, поверх схемы источника. Иначе плоское
# сообщение прошло бы у нас и получило 422 уже на внешнем контуре.
BASE_REQUIRED = ("description", "timestamp", "payload")


def _store_path() -> Path:
    return Path(os.environ.get("SIGMA_EMULATOR_STORE", "/data/store.json"))


def _empty():
    return {"sources": {}, "events": {}}


def _load_locked(handle) -> dict:
    raw = handle.read()
    if not raw.strip():
        return _empty()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return _empty()
    data.setdefault("sources", {})
    data.setdefault("events", {})
    return data


def _dump_locked(handle, data) -> None:
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps(data, ensure_ascii=False))
    handle.flush()
    os.fsync(handle.fileno())


def _with_store(mutator):
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with os.fdopen(os.dup(fd), "r+", encoding="utf-8") as handle:
            data = _load_locked(handle)
            result = mutator(data)
            _dump_locked(handle, data)
            return result
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@app.post("/api-gateway/events/sources/")
async def register_source(request: Request):
    body = await request.json()
    if not isinstance(body, dict) or not body.get("name"):
        raise HTTPException(status_code=422, detail="нужны name и data_schema")
    schema = body.get("data_schema")
    if not isinstance(schema, dict) or "properties" not in schema or "required" not in schema:
        raise HTTPException(status_code=422, detail="data_schema без properties и required")
    source_id = str(uuid4())
    card = {
        "id": source_id,
        "name": body["name"],
        "description": body.get("description") or "",
        "domain": body.get("domain") or "",
        "ip": body.get("ip") or "0.0.0.0/0",
        "active": bool(body.get("active", True)),
        "data_schema": schema,
    }

    def add(data):
        data["sources"][source_id] = card
        data["events"].setdefault(source_id, [])

    _with_store(add)
    return JSONResponse(status_code=201, content=card)


@app.get("/api-gateway/events/sources/")
def list_sources():
    found = {}

    def read(data):
        found["cards"] = list(data["sources"].values())

    _with_store(read)
    return found["cards"]


@app.post("/api-gateway/events/sources/{source_id}/events")
def reject_missing_slash(source_id: str):
    return JSONResponse(status_code=401, content={"detail": "маршрут требует завершающий /"})


@app.post("/api-gateway/events/sources/{source_id}/events/")
async def accept_event(source_id: str, request: Request):
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=422, detail="тело не JSON") from exc
    if not isinstance(body, dict) or "msg" not in body or not isinstance(body["msg"], dict):
        raise HTTPException(status_code=422, detail="тело должно быть конвертом msg")
    msg = body["msg"]

    refusal = {}

    def accept(data):
        source = data["sources"].get(source_id)
        if source is None:
            refusal["status"] = 404
            refusal["detail"] = "источник не зарегистрирован"
            return
        if not source.get("active", True):
            refusal["status"] = 403
            refusal["detail"] = "источник неактивен"
            return
        # Строгая тройка — только у источника, который сам её требует.
        # Свод её не требует, и навязывать её значит браковать каждый свод.
        required = set((source.get("data_schema") or {}).get("required") or [])
        if required.intersection(BASE_REQUIRED):
            missing = [name for name in BASE_REQUIRED if name not in msg]
            if missing:
                refusal["status"] = 422
                refusal["detail"] = f"строгая базовая схема: нет {', '.join(missing)}"
                return
        try:
            jsonschema.validate(msg, source["data_schema"])
        except jsonschema.ValidationError as exc:
            refusal["status"] = 422
            refusal["detail"] = exc.message
            return
        record = {
            "id": str(uuid4()),
            "msg": msg,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": None,
            "regulations": None,
        }
        data["events"].setdefault(source_id, []).append(record)

    _with_store(accept)
    if refusal:
        raise HTTPException(status_code=refusal["status"], detail=refusal["detail"])
    return JSONResponse(status_code=201, content="ok")


@app.get("/api-gateway/events/sources/{source_id}/events/")
def list_events(source_id: str, processed: str | None = None, limit: int = 100):
    found = {}

    def read(data):
        if source_id not in data["sources"]:
            found["missing"] = True
            return
        rows = list(data["events"].get(source_id) or [])
        if processed == "false":
            rows = [row for row in rows if row.get("level") is None]
        elif processed == "true":
            rows = [row for row in rows if row.get("level") is not None]
        found["rows"] = rows[:limit]

    _with_store(read)
    if found.get("missing"):
        raise HTTPException(status_code=404, detail="источник не зарегистрирован")
    return found["rows"]
