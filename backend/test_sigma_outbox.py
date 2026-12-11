"""Очередь СИГМА. Сеть не используется: клиент — подставка."""
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from sigma_outbox import FlushResult, enqueue, flush, validate


def _msg(**overrides):
    msg = {
        "Id": "abcdef0123456789",
        "modality": "Mri",
        "timestamp": "2026-12-01T10:00:00Z",
        "source": "Federal Center of Neurosurgery",
        "description": "glioblastoma",
    }
    msg.update(overrides)
    return msg


def _item(correlation_id="c1"):
    return {
        "kind": "event",
        "source": "events",
        "msg": _msg(),
        "correlation_id": correlation_id,
    }


class _Client:
    def __init__(self, *, fail=False, existing=None, only_when_processed=False):
        self.fail = fail
        self.existing = existing
        self.only_when_processed = only_when_processed
        self.sent = []

    def list_events(self, source_id, *, processed=False, limit=100):
        if self.existing is None:
            return []
        if self.only_when_processed and not processed:
            return []
        return [{"msg": {"payload": {"correlation_id": self.existing}}}]

    def send_event(self, source_id, msg):
        if self.fail:
            raise ConnectionError("connection refused")
        self.sent.append((source_id, msg))
        return {"status": 201, "body": "ok"}


def _client_ok():
    return _Client()


def _client_down():
    return _Client(fail=True)


def _client_with_existing(correlation_id, only_when_processed=False):
    return _Client(existing=correlation_id, only_when_processed=only_when_processed)


def _flush_in_two_threads(path):
    """Два потока делят один клиент. Каждый correlation_id уходит один раз."""
    client = _Client()
    errors = []

    def run():
        try:
            flush(path, client, {"events": "S1"}, contour="emulator")
        except Exception as exc:  # noqa: BLE001 — тест собирает любой сбой потока
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(client.sent) == 10
    assert len({item[1]["payload"]["correlation_id"] for item in client.sent}) == 10


def test_empty_source_is_unusable_not_sent():
    """Комиссия проверяет ЗНАЧЕНИЯ пяти полей; пустая организация их провалит."""
    assert "организац" in validate(_msg(source=""))


def test_description_outside_the_contract_is_unusable():
    assert validate(_msg(description="tumour")) is not None


def test_valid_message_passes():
    assert validate(_msg()) is None


def test_period_document_is_not_judged_as_an_event():
    """Свод — другой документ. У него нет организации, и это не повод его браковать."""
    document = {
        "description": "period-stats",
        "timestamp": "2026-12-08T16:00:00+07:00",
        "period": {"start": "2026-12-01T00:00:00Z", "end": "2026-12-02T00:00:00Z"},
        "modality": "Mri",
        "studies_total": 1,
        "detected_total": 1,
        "by_class": {
            "normal": 0, "glioblastoma": 1, "multiple_sclerosis": 0,
        },
    }
    assert validate(document) is None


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
    assert isinstance(result, FlushResult)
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
    client = _client_with_existing("c1")
    result = flush(path, client, {"events": "S1"}, contour="emulator")
    assert result.skipped_as_duplicate == 1 and result.sent == 0
    assert client.sent == []


def test_a_failed_later_scan_keeps_a_duplicate_already_seen(tmp_path):
    """Первый листинг уже нашёл запись. Сбой второго не повод отправить её ещё раз."""
    class _Partial:
        def list_events(self, source_id, *, processed=False, limit=100):
            if processed:
                raise ConnectionError("processed listing down")
            return [{"msg": {"payload": {"correlation_id": "c1"}}}]

        def send_event(self, source_id, msg):
            raise AssertionError("повторно отправлять нельзя")

    path = tmp_path / "o.json"
    enqueue([_item(correlation_id="c1")], path)
    result = flush(path, _Partial(), {"events": "S1"}, contour="emulator")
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
    saved = list(tmp_path.glob("outbox.json.corrupt-*"))
    assert saved and saved[0].read_text().startswith("{не json")


def test_concurrent_flush_does_not_drop_entries(tmp_path):
    """Два прогона могут вывозить очередь одновременно."""
    path = tmp_path / "outbox.json"
    enqueue([_item(correlation_id=f"c{i}") for i in range(10)], path)
    _flush_in_two_threads(path)
    assert json.loads(path.read_text()) == []


def test_unusable_document_stays_and_is_not_sent_again(tmp_path):
    path = tmp_path / "outbox.json"
    enqueue([_item()], path)
    stored = json.loads(path.read_text())
    stored[0]["msg"]["source"] = ""
    path.write_text(json.dumps(stored))
    client = _client_ok()
    first = flush(path, client, {"events": "S1"}, contour="emulator")
    second = flush(path, client, {"events": "S1"}, contour="emulator")
    assert first.unusable == 1 and first.sent == 0
    assert second.unusable == 1 and client.sent == []
    assert "организац" in json.loads(path.read_text())[0]["unusable"]


def test_a_radiograph_event_passes_the_contract():
    """Туберкулёз приходит наравне с остальными описаниями."""
    from sigma_outbox import validate

    assert validate({
        "Id": "h", "modality": "Cr", "timestamp": "t",
        "source": "НИИ туберкулёза", "description": "tuberculosis",
    }) is None


def test_a_radiograph_summary_is_not_judged_by_mri_classes():
    """Требовать от рентгена глиобластому значило бы браковать каждый свод."""
    from sigma_outbox import validate

    assert validate({
        "description": "period-stats",
        "timestamp": "2026-12-08T16:00:00+07:00",
        "period": {"start": "a", "end": "b"},
        "modality": "Cr",
        "studies_total": 2,
        "detected_total": 1,
        "by_class": {"normal": 1, "tuberculosis": 1},
    }) is None


def test_a_summary_of_an_unknown_modality_is_refused():
    from sigma_outbox import validate

    reason = validate({
        "period": {"start": "a", "end": "b"},
        "modality": "Ct",
        "studies_total": 0, "detected_total": 0,
        "by_class": {"normal": 0},
    })

    assert reason is not None and "неизвестна" in reason


def test_an_mri_summary_still_needs_its_three_classes():
    from sigma_outbox import validate

    reason = validate({
        "period": {"start": "a", "end": "b"},
        "modality": "Mri",
        "studies_total": 0, "detected_total": 0,
        "by_class": {"normal": 0},
    })

    assert reason is not None and "by_class" in reason


def test_a_summary_without_the_gateway_base_fields_is_refused():
    """Шлюз проверяет базовую схему сверх нашей: без этих полей — 422.

    Эмулятор такой документ принимал, боевой контур отвечал
    «'description' is a required property». Ловим у себя.
    """
    from sigma_outbox import validate

    reason = validate({
        "period": {"start": "a", "end": "b"},
        "modality": "Cr",
        "studies_total": 1, "detected_total": 0,
        "by_class": {"normal": 1, "tuberculosis": 0},
    })

    assert reason is not None and "description" in reason


def test_a_document_marked_unusable_by_a_wrong_contract_is_retried(tmp_path):
    """Непригодным документ делала и наша собственная ошибка в контракте.

    Туберкулёз не был в белом списке описаний, и годные события осели в
    очереди с меткой. Без перепроверки они остались бы там навсегда.
    """
    import json

    from sigma_outbox import flush

    path = tmp_path / "outbox.json"
    path.write_text(json.dumps([{
        "kind": "event", "source": "events",
        "msg": {"Id": "x", "modality": "Cr", "timestamp": "t",
                "source": "НИИ туберкулёза", "description": "tuberculosis",
                "payload": {"correlation_id": "c"}},
        "correlation_id": "c", "attempts": 0, "last_error": None,
        "unusable": "description 'tuberculosis' вне контракта",
    }]), encoding="utf-8")

    sent = []

    class _Client:
        def list_events(self, source_id, **kwargs):
            return []

        def send_event(self, source_id, msg):
            sent.append(msg)
            return {"ok": True}

    result = flush(path, _Client(), {"events": "S1"}, contour="emulator")

    assert result.sent == 1 and result.unusable == 0
    assert [m["description"] for m in sent] == ["tuberculosis"]
    assert json.loads(path.read_text(encoding="utf-8")) == []
