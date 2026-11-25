"""Where each stage leaves its validator summary, and what it says.

Every stage runs InputOutputValidator and writes an
``{stage}_incomplete_data.json`` beside its own output. Two very different
consumers read those files: the backend aggregates them for display
(losses, per-stage counters), and the orchestrator asks whether there is
anything left to process. The paths therefore live here once — two copies
would drift the day a stage changes its output directory.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Union

logger = logging.getLogger(__name__)

# (метка этапа, путь отчёта относительно root_output_dir). Порядок — тот,
# в каком этапы идут в пайплайне.
STAGE_REPORT_FILES = [
    ("01_reorganize", "bids_organized/incomplete_data/01_reorganize_folders_incomplete_data.json"),
    ("03_convert", "nifti/incomplete_data/03_convert_to_nifti_incomplete_data.json"),
    ("04_quality", "quality_reports/incomplete_data/04_assess_quality_incomplete_data.json"),
    ("05_preprocessing", "preprocessed/incomplete_data/preprocessing_incomplete_data.json"),
    ("06_segmentation", "segmentation/incomplete_data/segmentation_incomplete_data.json"),
]

# Имя этапа в pipeline_config.yaml -> метка его отчёта. Этапы 07 и 08
# своих отчётов не пишут — известный пробел.
STAGE_NAME_TO_REPORT = {
    "stage_01_reorganize": "01_reorganize",
    "stage_03_convert": "03_convert",
    "stage_04_quality": "04_quality",
    "stage_05_preprocessing": "05_preprocessing",
    "stage_06_segmentation": "06_segmentation",
}

_REPORT_BY_LABEL = dict(STAGE_REPORT_FILES)


def read_stage_statistics(output_path: Union[str, Path],
                          stage_label: str) -> Optional[Dict]:
    """Блок statistics из отчёта этапа, или None, если его нет.

    None означает «отчёта нет» — этап ещё не дошёл до конца, вернулся
    раньше или вовсе не пишет отчёта. Это не то же самое, что нулевые
    цифры, и путать их нельзя.
    """
    relative = _REPORT_BY_LABEL.get(stage_label)
    if relative is None:
        return None
    path = Path(output_path) / relative
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Отчёт этапа не читается (%s): %s", path, exc)
        return None
    statistics = report.get("statistics")
    if not isinstance(statistics, dict) or "total_sessions" not in statistics:
        return None
    return statistics


def nothing_left_to_process(output_path: Union[str, Path],
                            stage_name: str) -> Optional[str]:
    """Причина остановки пайплайна после этого этапа, или None.

    Останавливаемся, только когда этап что-то получил на вход и не выпустил
    НИ ОДНОЙ полной сессии: дальше работать не над чем. Отдельные потери
    остановкой не являются — девять неполных пациентов из пятисот не повод
    бросать прогон.

    Возвращается текст для журнала, а не исключение: это не ошибка. Этап
    отработал правильно и честно сообщил, что годных данных нет.
    """
    label = STAGE_NAME_TO_REPORT.get(stage_name)
    if label is None:
        return None
    statistics = read_stage_statistics(output_path, label)
    if statistics is None:
        return None

    total = int(statistics.get("total_sessions") or 0)
    complete = int(statistics.get("complete_sessions") or 0)
    if total > 0 and complete == 0:
        return (f"после этапа {label} не осталось ни одной полной сессии "
                f"(на входе было {total}) — обрабатывать нечего")
    return None
