"""Разовая чистка очереди доставки в Kappa от строк, которые не разрешатся.

Зачем. Плашка в истории и `GET /api/kappa/delivery/summary` считают прогоны в
статусах `pending` и `needs_attention` — то есть то, с чем оператор может
что-то сделать. К 30.11.2026 там накопилось 26 прогонов, из которых 25 не
могли разрешиться никаким его действием, и число в плашке обесценилось.

Причины накопления уже исправлены в коде (остановка прогона снимает его с
очереди; доставка без данных даёт терминальный статус). Этот скрипт приводит
в порядок строки, созданные ДО тех правок, и списывает те, по которым принято
решение владельцем.

Четыре группы, и обращение с ними разное:

1. `pending` у ОСТАНОВЛЕННОГО прогона — доставлять нечего: воркер смотрит
   только на завершённые, а возобновление создаёт новый прогон. -> None,
   как у упавших в `pipeline_monitor._abandon_delivery`.
2. `needs_attention` у типа, который в Kappa не едет (пустой `kappa_labels`) —
   в очереди не должен был оказаться вовсе. -> `not_applicable`.
3. `needs_attention` у завершённого прогона с НУЛЁМ выходных файлов —
   выгружать физически нечего. -> `not_applicable`.
4. Списание по решению владельца (30.11.2026): `name_clash` и
   `supersedes_kappa`. Данные у них ЕСТЬ, поэтому в `kappa_upload_detail`
   пишется отметка `written_off` с прежним статусом и причиной — иначе
   происхождение клинических данных теряется.

Прогон с восстановимым сбоем (`reason: network`) НЕ трогается: его нужно
повторить, а не списать.

Запуск:
    python scripts/resolve_stale_kappa_delivery.py            # сухой прогон
    python scripts/resolve_stale_kappa_delivery.py --apply    # с правкой
"""
import argparse
import json
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DB = REPO / "backend" / "data" / "brain_lesion.db"

QUEUED = ("pending", "needs_attention")

# Решение владельца 30.11.2026: списать. Данные целы, но `name_clash` требует
# перенумерации, а `supersedes_kappa` — реализации замены сущности в Kappa.
WRITTEN_OFF_REASONS = {"name_clash", "supersedes_kappa"}

# Эти причины оставляем в очереди: сбой восстановим повторной попыткой.
RETRYABLE_REASONS = {"network"}

# Прогоны, у которых сохранённой причине доверять нельзя.
#
# KI-065: в БД дважды оказывались статус от одной попытки и подробности от
# другой, более ранней. У прогона ниже в `detail` написано `network`, но в
# логе контейнера правильный вердикт, записанный на пять секунд позже, —
# `supersedes_kappa`, то есть ожидание решения человека, а не сетевой сбой.
# Повторная попытка ему не помогла бы: повторять нечего.
#
# Правило «network — повторить» общее и верное, поэтому исключение сделано
# списком, а не ослаблением правила. Механизм расхождения в KI-065 до сих
# пор не установлен, так что список может пополниться.
STALE_DETAIL_RUNS = {
    "2af5d6ed-0c40-4644-8a81-7086954b6fe5":
        "в detail network, фактически supersedes_kappa (KI-065); "
        "списан решением владельца 30.11.2026",
}


def _reason(detail: str | None) -> str | None:
    try:
        return (json.loads(detail or "{}") or {}).get("reason")
    except (ValueError, TypeError):
        return None


def _produced_files(output_path: str | None) -> int:
    """Сколько масок и предобработанных файлов реально лежит на диске."""
    if not output_path:
        return 0
    base = Path(output_path)
    if not base.exists():
        return 0
    count = 0
    for sub in ("preprocessed", "segmentation"):
        directory = base / sub
        if directory.exists():
            count += sum(1 for _ in directory.rglob("*.nii.gz"))
    return count


def _non_uploading_types() -> set[str]:
    """Типы поражений с пустым `kappa_labels` — им в Kappa нечего везти."""
    sys.path.insert(0, str(REPO))
    from utils.lesion_type_registry import known_lesion_types, uploads_to_kappa

    return {name for name in known_lesion_types() if not uploads_to_kappa(name)}


def classify_row(row: sqlite3.Row, non_uploading: set[str]):
    """(новый статус, группа, пояснение) либо None, если трогать не надо."""
    reason = _reason(row["kappa_upload_detail"])

    # Проверяется ДО правила про восстановимые причины: у этих прогонов
    # сохранённая причина и есть то, чему верить нельзя.
    if row["run_id"] in STALE_DETAIL_RUNS:
        return ("not_applicable", "списан решением",
                STALE_DETAIL_RUNS[row["run_id"]])

    if reason in RETRYABLE_REASONS:
        return None

    if row["status"] == "stopped":
        return None, "остановлен", "прогон остановлен, доставлять нечего"

    if row["lesion_type"] in non_uploading:
        return ("not_applicable", "не выгружается",
                f"тип «{row['lesion_type']}» в Kappa не едет")

    if row["status"] == "completed" and _produced_files(row["output_path"]) == 0:
        return ("not_applicable", "пусто на диске",
                "завершён без выходных файлов")

    if reason in WRITTEN_OFF_REASONS:
        return ("not_applicable", "списан решением",
                f"списан 30.11.2026, прежняя причина: {reason}")

    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true",
                        help="внести правки (без флага — только показать)")
    args = parser.parse_args()

    if not DB.exists():
        sys.exit(f"база не найдена: {DB}")

    non_uploading = _non_uploading_types()
    print(f"типы без выгрузки в Kappa: {sorted(non_uploading) or '—'}\n")

    connection = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT run_id, created_at, status, lesion_type, kappa_upload_status, "
        "kappa_upload_detail, output_path FROM pipeline_runs "
        f"WHERE kappa_upload_status IN {QUEUED} ORDER BY created_at"
    ).fetchall()
    connection.close()

    planned, untouched = [], []
    for row in rows:
        verdict = classify_row(row, non_uploading)
        if verdict is None:
            untouched.append(row)
        else:
            planned.append((row, *verdict))

    print(f"в очереди доставки: {len(rows)}")
    print(f"будет снято: {len(planned)}, останется: {len(untouched)}\n")

    groups: dict[str, int] = {}
    for row, new_status, group, note in planned:
        groups[group] = groups.get(group, 0) + 1
        print(f"  {row['run_id'][:8]} {str(row['created_at'])[:10]} "
              f"{str(row['lesion_type']):<18} {row['kappa_upload_status']:<16}"
              f"-> {str(new_status):<15} {note}")

    print("\nпо группам:")
    for group, count in sorted(groups.items(), key=lambda item: -item[1]):
        print(f"  {group:<18} {count}")

    if untouched:
        print("\nостаётся в очереди (восстановимо повторной попыткой):")
        for row in untouched:
            print(f"  {row['run_id'][:8]} {str(row['created_at'])[:10]} "
                  f"{row['lesion_type']} причина: {_reason(row['kappa_upload_detail'])}")

    if not args.apply:
        print("\nсухой прогон: ничего не изменено. Повторите с --apply")
        return 0

    if not planned:
        print("\nнечего менять")
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # Имя по соглашению проекта `*.db.bak-*`: именно его закрывает .gitignore
    # (строка 65). Своё имя с отброшенным `.db` в игнор не попадало, и копия
    # клинической БД оказывалась кандидатом на коммит.
    backup = DB.with_name(f"{DB.name}.bak-delivery-cleanup-{stamp}")
    shutil.copy2(DB, backup)
    print(f"\nкопия базы: {backup.name}")

    now = datetime.now(timezone.utc).isoformat()
    write = sqlite3.connect(DB, timeout=30)
    try:
        for row, new_status, _group, note in planned:
            detail = {}
            try:
                detail = json.loads(row["kappa_upload_detail"] or "{}") or {}
            except (ValueError, TypeError):
                detail = {"unparsed_detail": row["kappa_upload_detail"]}
            # Происхождение клинических данных важнее краткости: прежний
            # статус и причина сохраняются, иначе потом не восстановить,
            # почему строка перестала ждать выгрузки.
            detail["resolved_by_cleanup"] = {
                "at": now,
                "previous_status": row["kappa_upload_status"],
                "previous_reason": _reason(row["kappa_upload_detail"]),
                "note": note,
            }
            write.execute(
                "UPDATE pipeline_runs SET kappa_upload_status = ?, "
                "kappa_upload_next_attempt = NULL, kappa_upload_detail = ? "
                "WHERE run_id = ?",
                (new_status, json.dumps(detail, ensure_ascii=False), row["run_id"]),
            )
        write.commit()
    finally:
        write.close()

    check = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    left = check.execute(
        f"SELECT COUNT(*) FROM pipeline_runs WHERE kappa_upload_status IN {QUEUED}"
    ).fetchone()[0]
    check.close()
    print(f"снято строк: {len(planned)}; осталось в очереди: {left}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
