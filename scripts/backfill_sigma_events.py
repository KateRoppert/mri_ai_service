#!/usr/bin/env python3
"""Перенести события прошлых прогонов из файлов в журнал базы.

События всегда писались в `logs/sigma_events.json` каждого прогона. Таблица
`sigma_events` появилась позже — вместе со сводной панелью, которой нельзя
давать доступ к каталогам с исследованиями. Без переноса панель покажет ноль
по всему, что обработано до её появления.

Сухой прогон по умолчанию: показывает, что переедет, и ничего не меняет.
Повторный запуск безопасен — события прогона заменяются, а не добавляются.

    python scripts/backfill_sigma_events.py            # показать
    python scripts/backfill_sigma_events.py --apply    # перенести
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from sigma_event_log import record_events  # noqa: E402

DEFAULT_DB = ROOT / "backend" / "data" / "brain_lesion.db"


def _runs(db_path: Path):
    """Прогоны с каталогом выдачи, свежие первыми."""
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(
            "SELECT run_id, output_path, completed_at FROM pipeline_runs "
            "WHERE output_path IS NOT NULL AND output_path != '' "
            "ORDER BY completed_at DESC"
        ).fetchall()
    finally:
        connection.close()


def _events(output_path: str):
    """События прогона из его файла, или None, если файла нет."""
    path = Path(output_path) / "logs" / "sigma_events.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  ! {path}: {exc}")
        return None
    return data if isinstance(data, list) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--apply", action="store_true",
                        help="записать (без флага — только показать)")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"База не найдена: {args.db}")
        return 1

    moved = events_total = missing = 0
    for run in _runs(args.db):
        events = _events(run["output_path"])
        if events is None:
            missing += 1
            continue
        moved += 1
        events_total += len(events)
        # Имя каталога — тот же run_id, что пишет write_run_events.
        run_id = Path(run["output_path"]).name
        print(f"  {run_id}: {len(events)} соб. ({run['output_path']})")
        if args.apply:
            record_events(args.db, run_id, events)

    verb = "перенесено" if args.apply else "будет перенесено"
    print(f"\nПрогонов с файлом событий: {moved}, {verb} событий: {events_total}")
    print(f"Прогонов без файла событий: {missing} "
          f"(до появления интеграции или каталог недоступен)")
    if not args.apply:
        print("\nСухой прогон. Для записи повторите с --apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
