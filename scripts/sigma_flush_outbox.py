#!/usr/bin/env python3
"""Вывезти очередь СИГМА, когда прогонов давно не было.

Делает то же, что конец успешного прогона: пытается отправить всё, что
лежит в очереди. Сам ничего в неё не кладёт.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

NOT_REGISTERED = (
    "источник не зарегистрирован, выполните scripts/sigma_register_sources.py"
)


def main(argv=None) -> int:
    from sigma_client import client_from_config
    from sigma_config import load_sigma_config
    from sigma_outbox import flush, outbox_path, sources_path

    config = load_sigma_config()
    if not config.enabled:
        print("SIGMA delivery disabled")
        return 0
    source_ids = _source_ids(sources_path())
    if not source_ids:
        raise SystemExit(NOT_REGISTERED)
    result = flush(
        outbox_path(), client_from_config(config), source_ids, contour=config.contour,
    )
    print(
        f"contour={config.contour} sent={result.sent} "
        f"failed={result.failed} skipped={result.skipped_as_duplicate} "
        f"unusable={result.unusable}"
    )
    return 0 if result.failed == 0 else 1


def _source_ids(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


if __name__ == "__main__":
    sys.exit(main())
