"""Панель сводной статистики для платформы СИГМА.

Только чтение: ни одного эндпоинта, изменяющего состояние, и ни одного,
отдающего изображение или персональные данные. БД открывается в режиме `ro`.

Почему отдельный сервис, а не страница в основном интерфейсе — см. `summary`.
Коротко: панель выставлена в контур НГУ, а сервис врача не выставлен, и
разделять их настройкой маршрутов ненадёжно.
"""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from render import render
from summary import build_summary

#: Путь к БД основного сервиса. В контейнере монтируется только на чтение.
DB_PATH = Path(os.environ.get("SIGMA_DASHBOARD_DB", "/data/brain_lesion.db"))

#: Окно фиксированное: ссылка встраивается в интерфейс СИГМЫ как табло, а не
#: как отчётная форма с настройками периода.
WINDOW_DAYS = int(os.environ.get("SIGMA_DASHBOARD_DAYS", "30"))

#: Пояс отображения — тот же, что во всём сервисе (UTC+7).
DISPLAY_TZ = timezone(timedelta(hours=7))

app = FastAPI(title="Сводка МРТ-модуля", docs_url=None, redoc_url=None)


def _summary() -> dict:
    if not DB_PATH.exists():
        raise HTTPException(status_code=503,
                            detail="база данных сервиса недоступна")
    return build_summary(DB_PATH, days=WINDOW_DAYS)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "database": DB_PATH.exists()}


@app.get("/api/summary")
def api_summary() -> JSONResponse:
    return JSONResponse(_summary())


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    generated = datetime.now(DISPLAY_TZ).strftime("%d.%m.%Y %H:%M (UTC+7)")
    return HTMLResponse(render(_summary(), generated_at=generated))
