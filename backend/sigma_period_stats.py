"""Свод и события МРТ-исследований для платформы СИГМА.

Считает исследования, а не запуски: один запуск держит много сессий BIDS,
а у запуска один lesion_type. Класс сессии читается из отчёта, который
пайплайн уже записал. Запрос за период ничего не пишет. Успешный прогон
кладёт в logs этого запуска по одному событию на исследование.
"""
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from collections import Counter
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import sqlalchemy
import sqlalchemy.exc

from database import PipelineRun
from sigma_aggregate import by_modality, modality_of
from sigma_identity import IdentityError, event_id
from sigma_event_log import record_events

logger = logging.getLogger(__name__)

CLASS_KEYS = ("normal", "glioblastoma", "multiple_sclerosis", "tuberculosis")

#: Значение `description` у документа свода. Событие несёт в этом
#: поле класс, свод — свой род: это не класс поражения, и путать
#: их на платформе нельзя.
SUMMARY_DESCRIPTION = "period-stats"

#: Норматив ПМИ на обработку одного исследования, секунды.
PROCESSING_LIMIT_SECONDS = 300

# Новосибирск, без летнего времени. Платформа показывает timestamp как
# написано: суффикс Z — это UTC, и 15:34 местного уезжает как 08:34.
NOVOSIBIRSK = timezone(timedelta(hours=7))

# Пока две тестовые учётки. Имя в Kappa — не название центра, поэтому
# соответствие задано здесь, а в событие уходит английское название.
ORGANIZATION_BY_LOGIN = {
    "e.roppert": "Federal Center of Neurosurgery",
    "test_med1": "International Tomography Center",
}

_DESCRIPTION = {
    "normal": "normal",
    "glioblastoma": "glioblastoma",
    "multiple_sclerosis": "multiple sclerosis",
    "tuberculosis": "tuberculosis",
}

#: Модальность события зависит от типа поражения, а не прошита одним
#: значением. Туберкулёз диагностируется по рентгенограмме грудной клетки,
#: и отправить её под видом МРТ значит исказить отчётность: по модальности
#: считают загрузку оборудования. Написание — по образцу "Mri" из примера
#: СИГМЫ, а не DICOM-овское "CR"; значение ждёт подтверждения оператора.
MODALITY_BY_LESION_TYPE = {
    "glioblastoma": "Mri",
    "multiple_sclerosis": "Mri",
    "tuberculosis": "Cr",
}

DEFAULT_MODALITY = "Mri"

_REPORT_GLOB = {
    "glioblastoma": "*_volume_report.json",
    "multiple_sclerosis": "*_lesion_stats_report.json",
    # Туберкулёз — классификация, а не сегментация: вердикт лежит рядом с
    # тем местом, где у других типов лежала бы маска.
    "tuberculosis": "*_classification.json",
}


class PeriodBoundsError(ValueError):
    """Границы периода нельзя применить. Сообщение годится оператору."""


def parse_period(start: Optional[str], end: Optional[str]):
    """Разобрать ISO 8601. Без зоны — UTC. end обязан быть позже start."""
    if start is None or end is None or not str(start).strip() or not str(end).strip():
        raise PeriodBoundsError("Нужны границы периода start и end в ISO 8601")
    try:
        start_dt = _parse_iso(str(start))
        end_dt = _parse_iso(str(end))
    except ValueError as exc:
        raise PeriodBoundsError("start и end должны быть датой ISO 8601") from exc
    if end_dt <= start_dt:
        raise PeriodBoundsError("end должен быть позже start")
    return start_dt, end_dt


def _hospital_numbers(root: Path) -> Dict[str, Optional[str]]:
    """Субъект -> больничный номер из bids_organized/dataset_mapping.json.

    Пустая карта при любой беде с файлом: каждая сессия тогда попадёт в
    непригодные с внятной причиной, а не получит пустой идентификатор.
    """
    path = root / "bids_organized" / "dataset_mapping.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Событие СИГМА: карта пациентов не читается (%s): %s",
                       path, exc)
        return {}
    patients = (data or {}).get("patients") or {}
    return {sub: (info or {}).get("original_id")
            for sub, info in patients.items()}


def write_run_events(
    output_path,
    lesion_type: str,
    *,
    finished_at: datetime,
    kappa_user_name: Optional[str] = None,
    db_path=None,
) -> Tuple[Optional[Path], List[dict]]:
    """Положить события исследований этого запуска в его logs/.

    Возвращает путь к файлу и список НЕПРИГОДНЫХ сессий с причинами. Второе
    не менее важно первого: документ без организации или без устойчивого
    идентификатора провалит таблицу 20 на стороне платформы, и лучше
    увидеть это у себя, чем узнать от комиссии.

    `Id` — солёный хеш больничного номера, а не `sub-XXX`: см.
    `sigma_identity`. Организация берётся по логину того, кто стартовал
    прогон; неизвестный логин не получает чужой центр.

    `db_path` — база сервиса, куда те же события уходят в журнал
    `sigma_events`. None означает «журнала нет», а не ошибку: пайплайн
    умеет работать и без веба.

    Ошибка записи не поднимается: прогон уже состоялся.
    """
    root = Path(output_path)
    path = root / "logs" / "sigma_events.json"
    source = ORGANIZATION_BY_LOGIN.get((kappa_user_name or "").strip(), "")
    if not source:
        logger.warning(
            "Событие СИГМА: логин %r не закреплён за организацией, source пустой",
            kappa_user_name,
        )

    run = SimpleNamespace(
        run_id=root.name,
        output_path=str(root),
        lesion_type=lesion_type,
        kappa_dataset_id=None,
    )
    stamp = _iso_novosibirsk(finished_at)
    classes = _classes_for_run(run)
    numbers = _hospital_numbers(root)
    salt = os.environ.get("SIGMA_ID_SALT", "")

    events: List[dict] = []
    unusable: List[dict] = []
    for session_key in sorted(classes):
        subject = session_key.split("_", 1)[0]
        number = numbers.get(subject)
        if not number:
            unusable.append({"session": session_key, "reason": "нет original_id"})
            continue
        try:
            identifier = event_id(number, salt)
        except IdentityError as exc:
            unusable.append({"session": session_key, "reason": str(exc)})
            continue
        events.append({
            "Id": identifier,
            "modality": MODALITY_BY_LESION_TYPE.get(
                lesion_type, DEFAULT_MODALITY),
            "timestamp": stamp,
            "source": source,
            "description": _DESCRIPTION[classes[session_key]],
        })

    if unusable:
        logger.warning("Событие СИГМА: непригодных сессий %s (%s)",
                       len(unusable), unusable[0]["reason"])

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(events, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("События СИГМА не записаны в %s: %s", path, exc)
        return None, unusable
    logger.info("События СИГМА записаны: %s (%s)", path, len(events))

    # Те же события — в журнал базы. Файл и таблица пишутся из одного списка
    # и одним вызовом: разойтись им негде. Таблица нужна сводной панели,
    # которой нельзя давать доступ к каталогам с исследованиями.
    if db_path is not None:
        record_events(db_path, run.run_id, events)
    return path, unusable


def build_period_stats(db, start: datetime, end: datetime) -> List[dict]:
    """Документы свода за период — по одному на модальность.

    Считается по журналу `sigma_events`, то есть по тому, что реально уехало
    в СИГМУ, а не по отчётам заново. Так сводная панель и документ на
    платформе показывают одни и те же числа по построению. Разбивка по
    организациям иначе и невозможна: отчёты сегментации организацию не знают,
    она есть только в поле `source` события.

    Период полуоткрытый: начало входит, конец нет. Модальность без единого
    события документа не порождает — см. `sigma_aggregate.by_modality`.
    """
    start_utc = _as_utc(start)
    end_utc = _as_utc(end)

    rows = _events_between(db, start_utc, end_utc)
    spans = _processing_by_modality(db, rows, start_utc, end_utc)

    documents = []
    for modality, numbers in sorted(by_modality(rows).items()):
        document = {
            # Шлюз СИГМЫ проверяет базовую схему СВЕРХ нашей data_schema и
            # требует description, timestamp и payload у любого сообщения.
            # У события они есть по смыслу, у свода их не было, и боевой
            # контур отвечал 422 «'description' is a required property» —
            # притом что эмулятор документ принимал. Пункт 2.5 инструкции
            # читался двояко; теперь ясно, что обёртка жёсткая.
            "description": SUMMARY_DESCRIPTION,
            "timestamp": _iso_novosibirsk(datetime.now(timezone.utc)),
            "period": {"start": _iso_z(start_utc), "end": _iso_z(end_utc)},
            "modality": modality,
            "studies_total": numbers["studies_total"],
            "detected_total": numbers["detected_total"],
            "by_class": numbers["by_class"],
            "by_organization": numbers["by_organization"],
        }
        if modality in spans:
            document["processing"] = spans[modality]
        documents.append(document)
    return documents


def _events_between(db, start_utc: datetime, end_utc: datetime) -> List[dict]:
    """События периода из журнала. Нет таблицы — значит событий ещё не было."""
    query = sqlalchemy.text(
        "SELECT run_id, modality, source, description FROM sigma_events "
        "WHERE occurred_utc >= :start AND occurred_utc < :end"
    )
    naive = lambda moment: moment.replace(tzinfo=None).isoformat()  # noqa: E731
    try:
        result = db.execute(query, {"start": naive(start_utc),
                                    "end": naive(end_utc)})
    except sqlalchemy.exc.SQLAlchemyError:
        logger.warning("Свод СИГМА: журнала событий нет, свод пуст")
        return []
    return [dict(row._mapping) for row in result]


def _processing_by_modality(db, rows, start_utc, end_utc) -> Dict[str, dict]:
    """Время обработки одного исследования, по модальностям.

    Событие помнит прогон по имени каталога выдачи, а `pipeline_runs.run_id`
    — это UUID: связывать их напрямую нельзя, совпадений не будет никогда.
    Ключ связи — каталог. Один каталог могут делить несколько прогонов
    (повторная обработка, `skip_existing` + requeue); события в нём от
    последнего, его время и берётся.
    """
    counts: Dict[str, Counter] = {}
    for row in rows:
        counts.setdefault(modality_of(row.get("modality")), Counter())[
            row.get("run_id")] += 1

    latest: Dict[str, tuple] = {}
    for run in db.query(PipelineRun).filter(
            PipelineRun.completed_at.isnot(None)).all():
        stamp = _as_utc(run.completed_at)
        if not (start_utc <= stamp < end_utc) or run.started_at is None:
            continue
        folder = PurePosixPath(run.output_path or "").name
        if not folder:
            continue
        previous = latest.get(folder)
        if previous is None or stamp > previous[0]:
            latest[folder] = (stamp, (stamp - _as_utc(run.started_at)).total_seconds())

    spans: Dict[str, dict] = {}
    for modality, per_folder in counts.items():
        measured = []
        for folder, studies in per_folder.items():
            if folder in latest and studies:
                # На исследование, а не на прогон: норматив про исследование.
                measured.append(latest[folder][1] / studies)
        if not measured:
            continue
        measured.sort()
        spans[modality] = {
            "median_seconds": round(measured[len(measured) // 2]),
            "max_seconds": round(measured[-1]),
            "limit_seconds": PROCESSING_LIMIT_SECONDS,
        }
    return spans

def _classes_for_run(run) -> Dict[str, str]:
    pattern = _REPORT_GLOB.get(run.lesion_type)
    if pattern is None:
        logger.warning(
            "Свод СИГМА: запуск %s пропущен, тип поражения %r не из свода",
            run.run_id, run.lesion_type,
        )
        return {}

    root = Path(run.output_path) / "segmentation"
    if not root.is_dir():
        logger.warning(
            "Свод СИГМА: запуск %s пропущен, нет каталога segmentation",
            run.run_id,
        )
        return {}

    grouped: Dict[str, set] = {}
    for path in sorted(root.rglob(pattern)):
        session_key = _session_key(path)
        if session_key is None:
            logger.warning(
                "Свод СИГМА: запуск %s, файл %s без ключа сессии",
                run.run_id, path.name,
            )
            continue
        outcome = _class_from_report(run.lesion_type, path)
        if outcome is None:
            logger.warning(
                "Свод СИГМА: запуск %s, сессия %s, отчёт %s не читается",
                run.run_id, session_key, path.name,
            )
            continue
        grouped.setdefault(session_key, set()).add(outcome)

    decided = {}
    for session_key, outcomes in grouped.items():
        if len(outcomes) != 1:
            logger.warning(
                "Свод СИГМА: запуск %s, сессия %s, отчёты расходятся — сессия не в своде",
                run.run_id, session_key,
            )
            continue
        decided[session_key] = next(iter(outcomes))
    return decided


def _class_from_report(lesion_type: str, path: Path) -> Optional[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None

    if lesion_type == "glioblastoma":
        tumor = data.get("total_tumor")
        if not isinstance(tumor, dict) or "voxel_count" not in tumor:
            return None
        voxels = _as_int(tumor.get("voxel_count"))
        if voxels is None:
            return None
        return "normal" if voxels == 0 else "glioblastoma"

    if lesion_type == "multiple_sclerosis":
        if "lesion_count" not in data:
            return None
        count = _as_int(data.get("lesion_count"))
        if count is None:
            return None
        return "normal" if count == 0 else "multiple_sclerosis"

    if lesion_type == "tuberculosis":
        # Класс берётся из готового вердикта, а не выводится из объёма:
        # у рентгенограммы нет маски, из которой его можно было бы вывести.
        label = data.get("label")
        # Незнакомая метка сессию в свод не пускает. Записать её нормой
        # значило бы занизить выявляемость, а это хуже пропуска.
        return label if label in ("normal", "tuberculosis") else None

    return None


def _as_int(value) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _session_key(path: Path) -> Optional[str]:
    sub = ses = None
    for part in path.parts[:-1]:
        if sub is None and part.startswith("sub-"):
            sub = part
        elif ses is None and part.startswith("ses-"):
            ses = part
    if sub and ses:
        return f"{sub}_{ses}"

    name = path.name
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith(".nii"):
        name = name[:-4]
    if name.endswith(".json"):
        name = name[:-5]
    parts = name.split("_")
    for index, part in enumerate(parts[:-1]):
        if part.startswith("sub-") and parts[index + 1].startswith("ses-"):
            return f"{part}_{parts[index + 1]}"
    return None


def _parse_iso(value: str) -> datetime:
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return _as_utc(parsed)


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso_z(moment: datetime) -> str:
    return _as_utc(moment).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_novosibirsk(moment: datetime) -> str:
    local = _as_utc(moment).astimezone(NOVOSIBIRSK).replace(microsecond=0)
    return local.isoformat()
