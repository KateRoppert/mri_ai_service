"""Журнал событий, отправляемых в СИГМУ.

Зачем таблица, если события уже лежат в `logs/sigma_events.json` каждого
прогона. Файл живёт рядом с клиническими данными, в каталоге выдачи. Сводная
панель выставлена в контур НГУ, и чтобы прочитать эти файлы, ей пришлось бы
смонтировать разделы с исследованиями — то есть дать сервису, смотрящему
наружу, доступ ко всем снимкам ради четырёх полей, в которых снимков нет.
Таблица разрывает эту связь: панели хватает базы, открытой на чтение.

Файл при этом остаётся. Он читается человеком, лежит рядом с прогоном,
который его породил, и переживает потерю базы; таблица же запрашивается.
Пишутся оба, из одного списка событий, одним вызовом.

Идентификатор `Id` — солёный хеш больничного номера (`sigma_identity`).
Он здесь хранится, но наружу не отдаётся: панель выбирает только время,
организацию и класс, и столбца с идентификатором её запрос не касается.
"""
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

TABLE = "sigma_events"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    event_id    TEXT NOT NULL,
    modality    TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    occurred_utc TEXT NOT NULL,
    source      TEXT,
    description TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sigma_events_run ON {TABLE} (run_id);
CREATE INDEX IF NOT EXISTS ix_sigma_events_time ON {TABLE} (occurred_utc);
"""


def to_utc_text(value) -> str:
    """Отметка события, приведённая к UTC без смещения.

    Выбирать по `occurred_at` нельзя: события несут местное смещение
    (`+07:00`) или `Z`, и сравнение таких строк между собой врёт — «10:00
    +07:00» лексикографически больше, чем «23:00Z», хотя наступило раньше.
    Нормализованный столбец сравнивается как строка корректно, потому что
    у всех значений одно и то же смещение — нулевое.
    """
    text = str(value or "").strip().replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        # Нечитаемая отметка не должна прятать событие от отчётности:
        # пусть попадёт в текущий момент и будет видно в сводке.
        logger.warning("Журнал СИГМА: нечитаемая отметка %r", value)
        moment = datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).replace(tzinfo=None).isoformat()


def ensure_table(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)


def record_events(db_path, run_id: str, events: Sequence[dict]) -> int:
    """Записать события прогона, заменив прежние его события.

    Замена, а не добавление: прогон можно возобновить и догнать, и тогда
    запись случится второй раз. Накопить дубликаты здесь значило бы завысить
    число исследований в отчётности — ошибка, которую потом не отличить от
    настоящего роста нагрузки.

    Сбой записи не поднимается: прогон уже состоялся, и терять его результат
    из-за журнала нельзя. Возвращает число записанных строк.
    """
    if not run_id:
        logger.warning("Журнал СИГМА: пустой run_id, запись пропущена")
        return 0

    stamp = datetime.now(timezone.utc).isoformat()
    rows = [
        (run_id, str(event.get("Id") or ""), str(event.get("modality") or ""),
         str(event.get("timestamp") or ""), to_utc_text(event.get("timestamp")),
         str(event.get("source") or ""),
         str(event.get("description") or ""), stamp)
        for event in events
    ]
    try:
        connection = sqlite3.connect(str(db_path))
        try:
            ensure_table(connection)
            connection.execute(f"DELETE FROM {TABLE} WHERE run_id = ?", (run_id,))
            connection.executemany(
                f"INSERT INTO {TABLE} (run_id, event_id, modality, occurred_at, "
                f"occurred_utc, source, description, recorded_at) "
                f"VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            connection.commit()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        logger.warning("Журнал СИГМА: не удалось записать события прогона %s: %s",
                       run_id, exc)
        return 0
    return len(rows)


def existing_db(db_path) -> Optional[Path]:
    """Путь к базе, если она уже есть; иначе None.

    Базу называет конфиг запуска, а не соглашение о путях. Разница не
    косметическая: пока оркестратор искал базу от корня проекта, тесты
    находили рабочую и писали в неё свои события — в сводке появились
    строки с run_id вида `test_...`.

    Существующий файл, а не любой путь: создавать базу журналом событий
    незачем, а несуществующий путь означает запуск без веба.
    """
    if not db_path:
        return None
    path = Path(db_path)
    return path if path.is_file() else None


def read_events(db_path, since: str) -> List[dict]:
    """События, наступившие начиная с `since` (UTC без смещения).

    Идентификатор события сознательно не выбирается: панель его не
    показывает, а то, что не прочитано, нельзя случайно отдать.
    Отсутствие таблицы означает, что событий ещё не было.
    """
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            f"SELECT run_id, occurred_utc, source, description FROM {TABLE} "
            f"WHERE occurred_utc >= ? ORDER BY occurred_utc",
            (since,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        connection.close()
    return [dict(row) for row in rows]
