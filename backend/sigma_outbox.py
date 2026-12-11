"""Очередь документов СИГМА и проверка, что документ вообще можно отправить.

Файл, а не таблица: события прогона уже лежат JSON-файлом, миграция не нужна.
Чтение и запись целиком под блокировкой. Блокировка файлом держит два
процесса, а threading.Lock — два потока одного процесса: flock на Linux
процесс сам с собой не спорит, и без второго замка параллельный вывоз
отправил бы одну запись дважды.

Повреждённый файл не роняет прогон и не проглатывается: прежнее содержимое
остаётся рядом как `.corrupt-<метка>`, а очередь для новых записей пустая.
"""
import fcntl
import json
import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sigma_aggregate import CLASSES_BY_MODALITY

logger = logging.getLogger(__name__)

#: Описания событий. Туберкулёз диагностируется по рентгенограмме и
#: приходит наравне с остальными — список не про модальность.
ALLOWED_DESCRIPTIONS = ("normal", "glioblastoma", "multiple sclerosis",
                        "tuberculosis")

# Один замок на процесс. Очередь на машине одна, разные пути в тестах
# всё равно не вывозятся одновременно из двух потоков одного файла.
_thread_lock = threading.Lock()


@dataclass
class FlushResult:
    sent: int = 0
    skipped_as_duplicate: int = 0
    failed: int = 0
    unusable: int = 0
    attempts: list = field(default_factory=list)


def outbox_path() -> Path:
    override = os.environ.get("SIGMA_OUTBOX_PATH")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "data" / "sigma_outbox.json"


def sources_path() -> Path:
    override = os.environ.get("SIGMA_SOURCES_PATH")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "data" / "sigma_sources.json"


def stats_trace_path() -> Path:
    override = os.environ.get("SIGMA_STATS_TRACE_PATH")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "data" / "sigma_delivery_stats.json"


def validate(msg: dict) -> Optional[str]:
    """Причина, по которой документ отправлять нельзя. None — можно.

    Событие и свод — разные документы. У свода нет организации, и проверять
    его правилом события значит браковать каждый свод.
    """
    if not isinstance(msg, dict):
        return "документ не объект"
    if "period" in msg or "studies_total" in msg:
        return _validate_summary(msg)
    return _validate_event(msg)


def _validate_event(msg: dict) -> Optional[str]:
    source = msg.get("source")
    if not isinstance(source, str) or not source.strip():
        return (
            "пустая организация: source не заполнен, "
            "комиссия проверяет значение этого поля"
        )
    description = msg.get("description")
    if description not in ALLOWED_DESCRIPTIONS:
        allowed = ", ".join(ALLOWED_DESCRIPTIONS)
        return f"description {description!r} вне контракта ({allowed})"
    return None


def _validate_summary(msg: dict) -> Optional[str]:
    period = msg.get("period")
    if not isinstance(period, dict) or not period.get("start") or not period.get("end"):
        return "свод без границ периода"

    # Модальность больше не одна: рентген идёт своим документом, и требовать
    # от него классы МРТ значило бы браковать каждый свод по туберкулёзу.
    modality = msg.get("modality")
    if modality not in CLASSES_BY_MODALITY:
        known = ", ".join(sorted(CLASSES_BY_MODALITY))
        return f"modality свода {modality!r} неизвестна (ожидается {known})"

    by_class = msg.get("by_class")
    needed = CLASSES_BY_MODALITY[modality]
    if not isinstance(by_class, dict) or any(key not in by_class for key in needed):
        return f"свод без by_class по классам модальности {modality} ({', '.join(needed)})"
    if not isinstance(msg.get("studies_total"), int) or not isinstance(msg.get("detected_total"), int):
        return "свод без studies_total и detected_total"
    # Шлюз проверяет базовую схему сверх нашей и требует эти поля у любого
    # сообщения. Без них боевой контур отвечает 422, а эмулятор принимает:
    # ловим у себя, чтобы не узнавать об этом от платформы.
    for field in ("description", "timestamp"):
        value = msg.get(field)
        if not isinstance(value, str) or not value.strip():
            return f"свод без {field}: базовая схема шлюза требует это поле"
    return None


def enqueue(items: list, path: Path) -> int:
    """Дописать документы. payload с correlation_id появляется здесь."""
    path = Path(path)
    with _exclusive(path) as fd:
        queue = _parse(_read_raw(fd), path)
        queued_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for item in items:
            msg = dict(item.get("msg") or {})
            correlation_id = item.get("correlation_id") or ""
            msg["payload"] = {"correlation_id": correlation_id}
            queue.append({
                "kind": item.get("kind") or "event",
                "source": item.get("source") or "events",
                "msg": msg,
                "correlation_id": correlation_id,
                "queued_at": queued_at,
                "attempts": 0,
                "last_error": None,
                "run_id": item.get("run_id"),
            })
        _write(fd, queue)
    return len(items)


def flush(path, client, source_ids, *, contour: str) -> FlushResult:
    """Вывезти всю очередь. Непригодное остаётся помеченным и больше не шлётся."""
    path = Path(path)
    result = FlushResult()
    logger.info("SIGMA flush contour=%s", contour)
    with _exclusive(path) as fd:
        queue = _parse(_read_raw(fd), path)
        kept = []
        for item in queue:
            outcome = _deliver_one(item, client, source_ids or {}, contour, result)
            if outcome is not None:
                kept.append(outcome)
        _write(fd, kept)
    return result


def _deliver_one(item, client, source_ids, contour, result):
    """Вернуть запись, если она остаётся в очереди, иначе None."""
    # Метка непригодности — кеш вердикта, а не приговор. Проверяем заново:
    # непригодным документ делала и наша собственная ошибка в контракте
    # (туберкулёз вне белого списка, свод без полей базовой схемы), и после
    # починки такие записи иначе остались бы в очереди навсегда.
    reason = validate(item.get("msg") or {})
    if not reason and item.get("unusable"):
        logger.info("SIGMA document is usable again: %s", item.get("correlation_id"))
        item.pop("unusable", None)
    if reason:
        item["unusable"] = reason
        result.unusable += 1
        logger.warning("SIGMA document unusable: %s", reason)
        return item

    source_key = item.get("source") or "events"
    source_id = source_ids.get(source_key)
    if not source_id:
        return _fail(
            item, result,
            "источник не зарегистрирован, выполните scripts/sigma_register_sources.py",
        )

    correlation_id = item.get("correlation_id")
    if _already_delivered(client, source_id, correlation_id):
        result.skipped_as_duplicate += 1
        result.attempts.append({
            "correlation_id": correlation_id,
            "status": "duplicate",
            "contour": contour,
        })
        logger.info(
            "SIGMA duplicate skipped contour=%s correlation=%s",
            contour, correlation_id,
        )
        return None

    try:
        sent = client.send_event(source_id, item["msg"])
    except Exception as exc:  # noqa: BLE001 — недоступность платформы не роняет очередь
        return _fail(item, result, str(exc))

    result.sent += 1
    body = sent.get("body") if isinstance(sent, dict) else sent
    status = sent.get("status") if isinstance(sent, dict) else 201
    result.attempts.append({
        "correlation_id": correlation_id,
        "status": status,
        "body": body,
        "contour": contour,
    })
    logger.info(
        "SIGMA sent contour=%s correlation=%s status=%s",
        contour, correlation_id, status,
    )
    return None


def _fail(item, result, error: str):
    item["attempts"] = int(item.get("attempts") or 0) + 1
    item["last_error"] = error
    result.failed += 1
    result.attempts.append({
        "correlation_id": item.get("correlation_id"),
        "error": error,
    })
    return item


def _already_delivered(client, source_id, correlation_id) -> bool:
    rows = []
    for processed in (False, True):
        try:
            rows.extend(client.list_events(source_id, processed=processed) or [])
        except Exception as exc:  # noqa: BLE001
            # Токена приложения может не быть. Тогда от дубля защищает только
            # локальная очередь, и это говорится здесь, а не умалчивается.
            # Уже найденную запись при этом не забываем: сбой второго
            # листинга не отменяет то, что первый её показал.
            logger.warning(
                "SIGMA duplicate scan unavailable, protection is the local "
                "queue only: %s", exc,
            )
            break
    if any(_correlation_of(row) == correlation_id for row in rows):
        return True
    # Совпадения нет. Если листинг оборвался, отправляем: спецификация
    # оставляет тогда защитой только локальную очередь.
    return False


def _correlation_of(row) -> Optional[str]:
    if not isinstance(row, dict):
        return None
    msg = row.get("msg")
    if isinstance(msg, dict):
        payload = msg.get("payload")
        if isinstance(payload, dict) and payload.get("correlation_id"):
            return payload["correlation_id"]
    return row.get("correlation_id")


@contextmanager
def _exclusive(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    _thread_lock.acquire()
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield fd
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        _thread_lock.release()
        os.close(fd)


def _read_raw(fd) -> str:
    with os.fdopen(os.dup(fd), "r", encoding="utf-8") as handle:
        return handle.read()


def _parse(raw: str, path: Path) -> list:
    if not raw.strip():
        return []
    try:
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("очередь — не список")
        return data
    except (json.JSONDecodeError, ValueError):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path.with_name(path.name + f".corrupt-{stamp}").write_text(raw, encoding="utf-8")
        logger.warning("SIGMA outbox unreadable, previous contents kept beside %s", path)
        return []


def _write(fd, items: list) -> None:
    with os.fdopen(os.dup(fd), "r+", encoding="utf-8") as handle:
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(items, ensure_ascii=False, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
