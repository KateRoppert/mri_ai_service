"""
Pydantic модели для API
"""

from pydantic import BaseModel, Field, ConfigDict
from typing import Any, Literal, Optional, List, Dict, Union
from datetime import datetime
from enum import Enum

from utils.mgmt_report import MgmtReport


class PipelineStatus(str, Enum):
    """Статусы выполнения pipeline"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    # Deliberately ended by an operator — distinct from FAILED, which is a
    # defect. Mixing them would make the failure rate meaningless.
    STOPPED = "stopped"


class QualityCategory(str, Enum):
    """Категории качества изображения"""
    GOOD = "GOOD"
    ACCEPTABLE = "ACCEPTABLE"
    FAIR = "FAIR"
    POOR = "POOR"
    BAD = "BAD"

class NIfTIFile(BaseModel):
    """Информация о NIfTI файле"""
    filename: str = Field(..., description="Имя preprocessed файла")
    mask_filename: str = Field(..., description="Имя файла маски сегментации")
    patient_id: str = Field(..., description="ID пациента")
    session_id: str = Field(..., description="ID сессии")
    modality: str = Field(..., description="Модальность (T1, T2, FLAIR)")
    image_url: str = Field(..., description="URL для получения preprocessed файла")
    mask_url: str = Field(..., description="URL для получения маски")
    native_image_url: Optional[str] = Field(None, description="URL нативного изображения из nifti/")
    native_mask_url: Optional[str] = Field(None, description="URL нативной маски сегментации")
    # Labeled mask (MS only) — each voxel carries its lesion's integer label
    mask_labels_url: Optional[str] = None
    # Map label→volume_cm3 for hover tooltip (one entry per lesion)
    lesion_volumes_by_label: Optional[Dict[str, float]] = None
    lobar_report: Optional[Dict[str, Any]] = None

class NIfTIFilesResponse(BaseModel):
    """Список доступных NIfTI файлов"""
    total: int = Field(..., description="Количество файлов")
    files: List[NIfTIFile] = Field(..., description="Список файлов")

# ============================================
# МОДЕЛИ ДЛЯ ОТЧЁТА ОБ ОБЪЁМАХ ОПУХОЛИ
# ============================================

class VolumeClass(BaseModel):
    """Объём одного класса сегментации"""
    name: str = Field(..., description="Название класса")
    voxel_count: int = Field(..., description="Количество вокселей")
    volume_mm3: float = Field(..., description="Объём в мм³")
    volume_cm3: float = Field(..., description="Объём в см³")

class VolumeReportResponse(BaseModel):
    """Отчёт об объёмах опухоли для одной маски"""
    mask_file: str = Field(..., description="Имя файла маски")
    patient_id: str = Field(..., description="ID пациента")
    session_id: str = Field(..., description="ID сессии")
    report_text: str = Field(..., description="Полный текст отчёта")

class VolumeReportListResponse(BaseModel):
    """Список отчётов об объёмах"""
    total: int = Field(..., description="Количество отчётов")
    reports: List[VolumeReportResponse] = Field(..., description="Список отчётов")

class LobarClassVolume(BaseModel):
    """Объём одного класса поражения в доле"""
    name_en: str = Field(..., description="Название класса (EN)")
    name_ru: str = Field(..., description="Название класса (RU)")
    voxel_count: int = Field(..., description="Количество вокселей")
    volume_mm3: float = Field(..., description="Объём в мм³")
    volume_cm3: float = Field(..., description="Объём в см³")

class LobarResult(BaseModel):
    """Результат локализации для одной доли"""
    name_en: str = Field(..., description="Название доли (EN)")
    name_ru: str = Field(..., description="Название доли (RU)")
    color: str = Field(..., description="Цвет для визуализации")
    total_voxels: int = Field(..., description="Всего вокселей поражения в доле")
    total_volume_mm3: float = Field(..., description="Объём в мм³")
    total_volume_cm3: float = Field(..., description="Объём в см³")
    percent_of_lesion: float = Field(..., description="Процент от общего объёма поражения")
    classes: Dict[str, LobarClassVolume] = Field(default_factory=dict, description="Объёмы по классам")

class LobarReportResponse(BaseModel):
    """Отчёт о лобарной локализации для одной маски"""
    mask_file: str = Field(..., description="Имя файла маски")
    patient_id: str = Field(..., description="ID пациента")
    session_id: str = Field(..., description="ID сессии")
    atlas_name: str = Field(..., description="Название атласа")
    total_lesion_voxels: int = Field(..., description="Всего вокселей поражения")
    total_lesion_volume_mm3: float = Field(..., description="Общий объём поражения мм³")
    total_lesion_volume_cm3: float = Field(..., description="Общий объём поражения см³")
    lobes: Dict[str, LobarResult] = Field(default_factory=dict, description="Результаты по долям")

class LobarReportListResponse(BaseModel):
    """Список лобарных отчётов"""
    total: int = Field(..., description="Количество отчётов")
    reports: List[LobarReportResponse] = Field(..., description="Список отчётов")


class MgmtJobState(BaseModel):
    """Состояние расчёта MGMT, который идёт прямо сейчас или не удался.

    Успешный расчёт состояния не оставляет: его результат — отчёт на диске.
    """
    state: Literal["running", "failed"]
    error: Optional[str] = Field(None, description="Причина, которую читает врач")


class MgmtReportListResponse(BaseModel):
    total: int
    reports: list[MgmtReport]
    jobs: Dict[str, MgmtJobState] = Field(
        default_factory=dict, description="Идущие и неудавшиеся расчёты, ключ — 'sub-003/ses-001'",
    )


class MgmtRunResponse(BaseModel):
    """Ответ на запрос расчёта: либо он уже посчитан, либо запущен."""
    state: Literal["running", "done"]
    report: Optional[MgmtReport] = None


class McDonaldZoneResult(BaseModel):
    """Результат классификации очагов МС по одной McDonald-зоне"""
    lesion_count: int = Field(..., description="Количество очагов в зоне")
    total_volume_cm3: float = Field(..., description="Суммарный объём очагов в зоне, см³")

class McDonaldSpinalCordStatus(BaseModel):
    """Зона spinal cord не реализована в этой версии — явный статус, не пропуск поля"""
    supported: bool = Field(False, description="Всегда False — зона не поддерживается")

class McDonaldReportResponse(BaseModel):
    """Отчёт о McDonald-классификации очагов МС для одной маски"""
    mask_file: str = Field(..., description="Имя файла маски")
    patient_id: str = Field(..., description="ID пациента")
    session_id: str = Field(..., description="ID сессии")
    total_lesion_count: int = Field(..., description="Всего очагов")
    zones: Dict[str, Union[McDonaldZoneResult, McDonaldSpinalCordStatus]] = Field(
        ..., description="Результаты по зонам, включая spinal_cord как {'supported': false}"
    )
    lesion_zones_by_label: Dict[str, str] = Field(default_factory=dict, description="Зона для каждого очага по его label")

class McDonaldReportListResponse(BaseModel):
    """Список McDonald-отчётов"""
    total: int = Field(..., description="Количество отчётов")
    reports: List[McDonaldReportResponse] = Field(..., description="Список отчётов")

class ExcludedSeriesInfo(BaseModel):
    """Серия, не попавшая в финальный набор — не распознана алгоритмом,
    или распознана, но проиграла дедупликацию другому кандидату"""
    original_path: str = Field(..., description="Путь к исходной DICOM-серии")
    series_description: str = Field(..., description="ProtocolName | SeriesDescription")
    slice_count: int = Field(..., description="Число DICOM-файлов в серии")
    detected_modality: Optional[str] = Field(None, description="Модальность по мнению алгоритма (null — вообще не распознана)")
    reason: str = Field(..., description="unrecognized | lost_deduplication | replaced_by_manual_relabel | from_other_session")


class SelectedModality(BaseModel):
    """Модальность, которую алгоритм (или врач) уже отобрал."""
    modality: str = Field(..., description="t1 | t1c | t2 | t2fl")
    series_description: str = Field("", description="Имя серии из протокола")
    original_path: str = Field("", description="Путь к исходной DICOM-серии")
    slice_count: int = Field(0, description="Число DICOM-файлов в серии")


class SeriesAssignment(BaseModel):
    """Серия и присвоенная ей модальность — строка таблицы сопоставления"""
    modality: str = Field(..., description="Присвоенная модальность (t1, t1c, t2, t2fl)")
    series_description: str = Field("", description="Имя серии из протокола DICOM")
    original_path: str = Field("", description="Путь к исходной серии")
    slice_count: int = Field(0, description="Число срезов")
    required: bool = Field(
        True, description="Обязательна ли эта модальность для типа поражения")


class IncompletePatientSession(BaseModel):
    """Одна неполная сессия, требующая внимания врача"""
    patient_id: str = Field(..., description="BIDS ID пациента (sub-XXX)")
    original_id: str = Field(..., description="Исходный ID пациента из источника данных")
    session_id: str = Field(..., description="BIDS ID сессии (ses-XXX)")
    date: str = Field(..., description="Дата сессии YYYYMMDD")
    status: str = Field(..., description="Статус сессии: 'incomplete', или 'complete' если есть excluded_series кандидаты на пересмотр")
    available: List[str] = Field(..., description="Модальности, которые уже есть")
    missing: List[str] = Field(..., description="Модальности, которых не хватает (lesion-type-aware)")
    excluded_series: List[ExcludedSeriesInfo] = Field(
        default_factory=list, description="Серии вне финального набора — кандидаты на ручную переразметку"
    )
    selected: List[SelectedModality] = Field(
        default_factory=list, description="Что уже отобрано, с именами из протокола"
    )
    required: List[str] = Field(
        default_factory=list,
        description="Обязательные модальности ДЛЯ ЭТОГО типа поражения",
    )
    merged_into_session_id: Optional[str] = Field(None, description="Если статус 'merged' — ID сессии, в которую объединили")
    review_reason: Optional[str] = Field(
        None,
        description="Почему сессия требует внимания: incomplete | alternatives | "
                    "discarded | merged | reviewed. None — решать нечего. "
                    "По этому полю интерфейс раскладывает сессии на группы",
    )
    all_series: List[SeriesAssignment] = Field(
        default_factory=list,
        description="Все серии сессии с присвоенными модальностями, включая "
                    "необязательные для данного типа поражения",
    )


class IncompletePatientsResponse(BaseModel):
    """Список неполных сессий текущего запуска"""
    total: int = Field(..., description="Количество неполных сессий")
    sessions: List[IncompletePatientSession] = Field(..., description="Список неполных сессий")
    queued_requeue: bool = Field(
        False,
        description=(
            "На этом пути уже стоит отложенный запуск. Нужно, чтобы состояние "
            "переживало перезагрузку страницы, а не жило в одной вкладке."
        ),
    )
    path_busy: bool = Field(
        False,
        description=(
            "На этом пути прямо сейчас работает прогон, поэтому запуск встанет "
            "в очередь. Считается по факту занятости пути, а не по статусу "
            "этого прогона: остановленный прогон путь не занимает."
        ),
    )


class RelabelSeriesRequest(BaseModel):
    """Запрос на ручную переразметку нераспознанной серии"""
    original_path: str = Field(..., description="Путь к исходной DICOM-серии (из excluded_series)")
    modality: str = Field(..., description="Модальность, назначаемая врачом: t1, t1c, t2 или t2fl")


class RelabelSeriesResponse(BaseModel):
    """Результат переразметки"""
    status: str = Field(..., description="Статус сессии после переразметки: complete или incomplete")
    available: List[str] = Field(..., description="Модальности, доступные после переразметки")


class AssignmentRequest(BaseModel):
    """Желаемый итоговый набор модальностей сессии.

    Именно набор, а не список действий: тогда его можно проверить целиком
    до первой записи на диск, и порядок правок не влияет на результат.
    """
    assignments: Dict[str, str] = Field(
        ..., description="модальность -> original_path выбранной серии"
    )


class AssignmentResponse(BaseModel):
    """Состояние сессии после сохранения набора."""
    status: str = Field(..., description="complete | incomplete")
    selected: List[SelectedModality] = Field(default_factory=list)
    excluded_series: List[ExcludedSeriesInfo] = Field(default_factory=list)
    needs_reprocess: bool = Field(
        False, description="Набор изменился — пациент будет переобработан"
    )
    kappa_warning: Optional[str] = Field(
        None, description="Предупреждение, если старая версия уже в Kappa"
    )


class ReplaceEntityResponse(BaseModel):
    """Результат замены содержимого сущности в Kappa."""
    patched: int = Field(0, description="Файлов заменено на месте")
    added: int = Field(0, description="Файлов добавлено")
    deleted: int = Field(0, description="Файлов удалено")
    failed: List[str] = Field(default_factory=list, description="Что не удалось")
    delete_job: Optional[str] = Field(
        None, description="succeeded | failed | running — итог удаления"
    )


class DiscardSessionResponse(BaseModel):
    """Результат исключения сессии из очереди review"""
    status: str = Field(..., description="Статус сессии после исключения: discarded")


class MergeSessionsRequest(BaseModel):
    """Запрос на объединение сессии-донора с основной сессией"""
    primary_session_id: str = Field(..., description="ID основной (целевой) сессии — BIDS ses-XXX")
    donor_session_id: str = Field(..., description="ID сессии-донора, чьи серии переносятся — BIDS ses-XXX")


class MergeSessionsResponse(BaseModel):
    """Результат объединения сессий"""
    status: str = Field(..., description="Статус после объединения: merged")
    primary_session_id: str = Field(..., description="ID основной (целевой) сессии")
    donor_session_id: str = Field(..., description="ID сессии-донора")
    pulled_series: int = Field(..., description="Сколько новых серий добавлено в excluded_series основной сессии")


class PipelineLoss(BaseModel):
    """Один потерянный пациент/сессия на одном из этапов пайплайна"""
    stage: str = Field(..., description="Этап пайплайна, на котором пациент был потерян")
    patient_id: str = Field(..., description="ID пациента, как его сообщает данный этап (формат может отличаться между этапами)")
    session_id: str = Field(..., description="ID сессии")
    reason: str = Field(..., description="Причина потери, как её описывает данный этап")


class PipelineLossesResponse(BaseModel):
    """Агрегированный отчёт о пациентах, потерянных на любом этапе пайплайна"""
    total: int = Field(..., description="Количество потерянных пациентов/сессий по всем этапам")
    losses: List[PipelineLoss] = Field(..., description="Список потерь")

# ============================================
# МОДЕЛИ ДЛЯ ЗАПУСКА PIPELINE
# ============================================

class PipelineStartRequest(BaseModel):
    """Запрос на запуск pipeline"""
    input_path: str = Field(
        ..., 
        description="Путь к директории с DICOM данными",
        min_length=1
    )
    output_path: Optional[str] = Field(
        None, 
        description="Путь для сохранения результатов (опционально)"
    )
    use_default_output: bool = Field(
        False, 
        description="Использовать путь по умолчанию для результатов"
    )
    kappa_session_id: Optional[str] = None
    lesion_type: Optional[str] = None

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "input_path": "/data/dicom/patient_001",
                "output_path": "/data/results/patient_001",
                "use_default_output": False
            }
        }
    )


class DeleteRunsRequest(BaseModel):
    """Какие записи истории удалить.

    Список, а не один идентификатор, даже для удаления одной строки: тогда
    «удалить выбранные» и «очистить историю» идут одной веткой кода с
    одинаковыми правилами отказа, а очистка истории не превращается в
    несколько сотен запросов.
    """
    run_ids: List[str] = Field(
        ..., min_length=1,
        description="Идентификаторы запусков, которые нужно удалить",
    )


class DeleteRunsResponse(BaseModel):
    """Что удалено и что отклонено — по каждому запуску отдельно.

    Отказ не делает весь вызов неуспешным: при очистке истории нормально,
    что один прогон идёт прямо сейчас, а остальные удаляются.
    """
    deleted: List[str] = Field(default_factory=list)
    refused: List[dict] = Field(
        default_factory=list,
        description="[{run_id, reason}], reason: not_found | pending | running",
    )


class RequeueRequest(BaseModel):
    """Опции повторного запуска."""
    use_snapshot: bool = Field(
        False,
        description="Использовать настройки остановленного запуска, а не текущие",
    )
    queue_if_busy: bool = Field(
        False,
        description=(
            "Если путь занят другим прогоном — поставить запуск в очередь "
            "вместо отказа. Этот же эндпоинт обслуживает возобновление "
            "остановленного прогона, а возобновлять идущий бессмысленно, "
            "поэтому намерение указывает вызывающий, а не угадываем мы."
        ),
    )
    kappa_session_id: Optional[str] = Field(
        None,
        description=(
            "Сессия Kappa для выгрузки результатов. Без неё мониторинг не "
            "создаёт загрузчик, и повторный прогон молча не попадает в Kappa"
        ),
    )


class PipelineStartResponse(BaseModel):
    """Ответ на запуск pipeline"""
    run_id: str = Field(..., description="Уникальный ID запуска")
    status: PipelineStatus = Field(..., description="Текущий статус")
    message: str = Field(..., description="Информационное сообщение")
    created_at: datetime = Field(..., description="Время создания задачи")
    lesion_type: Optional[str] = Field(None, description="Тип поражения")
    numbering_scope: Optional[str] = Field(
        None,
        description="Пространство нумерации BIDS, зафиксированное на старте",
    )
    queued: bool = Field(
        False,
        description=(
            "Запуск не начат, а поставлен в очередь: путь занят. run_id — "
            "это прогон, чьего завершения ждём, а не новый."
        ),
    )


# ============================================
# МОДЕЛИ ДЛЯ СТАТУСА ВЫПОЛНЕНИЯ
# ============================================

class StageProgress(BaseModel):
    """Прогресс выполнения одного этапа"""
    stage_number: int = Field(..., ge=1, le=7, description="Номер этапа (1-7)")
    stage_name: str = Field(..., description="Название этапа на русском")
    status: str = Field(..., description="Статус: pending/running/completed/failed")
    progress: float = Field(0.0, ge=0.0, le=100.0, description="Прогресс в процентах")
    started_at: Optional[datetime] = Field(None, description="Время начала этапа")
    completed_at: Optional[datetime] = Field(None, description="Время завершения этапа")
    error: Optional[str] = Field(None, description="Сообщение об ошибке (если есть)")


class PipelineStatusResponse(BaseModel):
    """Ответ с текущим статусом pipeline"""
    run_id: str = Field(..., description="ID запуска")
    status: PipelineStatus = Field(..., description="Общий статус pipeline")
    current_stage: Optional[int] = Field(None, description="Номер текущего этапа (1-6)")
    overall_progress: float = Field(0.0, ge=0.0, le=100.0, description="Общий прогресс")
    stages: List[StageProgress] = Field(default_factory=list, description="Детали по каждому этапу")
    created_at: datetime = Field(..., description="Время запуска")
    completed_at: Optional[datetime] = Field(None, description="Время завершения")
    error: Optional[str] = Field(None, description="Сообщение об ошибке")
    lesion_type: Optional[str] = Field(None, description="Тип поражения (glioblastoma / multiple_sclerosis)")
    parent_run_id: Optional[str] = Field(None, description="ID исходного запуска, если это requeue")
    classification: Optional[Any] = Field(
        None,
        description=(
            "Вердикт классификации из файла прогона. Один файл — объект, "
            "несколько сессий — список, файла нет — null. Столбца в БД нет."
        ),
    )


# ============================================
# МОДЕЛИ ДЛЯ ОТЧЁТА О КАЧЕСТВЕ
# ============================================

class QualityMetrics(BaseModel):
    """Метрики качества изображения"""
    snr: float = Field(..., description="Signal-to-Noise Ratio")
    cnr: float = Field(..., description="Contrast-to-Noise Ratio")
    efc: float = Field(..., description="Entropy Focus Criterion")
    fber: float = Field(..., description="Foreground-Background Energy Ratio")
    gradient_sharpness: float = Field(..., description="Gradient Sharpness")
    voxel_anisotropy: float = Field(..., description="Voxel Anisotropy")
    intensity_variance: float = Field(..., description="Intensity Variance")
    coefficient_of_variation: float = Field(..., description="Coefficient of Variation")


class QualityReportResponse(BaseModel):
    """Отчёт о качестве изображения"""
    file: str = Field(..., description="Имя файла")
    patient_id: str = Field(..., description="ID пациента")
    modality: str = Field(..., description="Модальность (t1, t2, flair и т.д.)")
    quality_score: float = Field(..., ge=0.0, le=100.0, description="Общая оценка качества")
    quality_category: QualityCategory = Field(..., description="Категория качества")
    quality_category_ru: str = Field(..., description="Категория качества на русском")
    metrics: QualityMetrics = Field(..., description="Подробные метрики")
    # Verdict fields (stage 04 `quality_verdict`). Optional on purpose: runs
    # processed before they existed must keep opening, so an old report
    # without them is valid and simply carries no verdict.
    suitable: Optional[bool] = Field(
        None, description="Заключение о пригодности для дальнейшего анализа")
    conclusion: str = Field("", description="Заключение о пригодности, текстом")
    recommendation: str = Field(
        "", description="Рекомендация оператору; пусто, если ничего не требуется")

class QualityReportListResponse(BaseModel):
    total: int
    reports: List[QualityReportResponse]
    
    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={
            "example": {
                "total": 3,
                "reports": [
                    {
                        "file": "sub-001_ses-001_t1_quality.json",
                        "patient_id": "sub-001",
                        "modality": "t1",
                        "quality_score": 85.64,
                        "quality_category": "GOOD",
                        "quality_category_ru": "Хорошее",
                        "metrics": {
                            "snr": 12.456,
                            "cnr": 8.234,
                            # ...
                        }
                    }
                ]
            }
        }
    )


# ============================================
# МОДЕЛИ ДЛЯ ИСТОРИИ ЗАПУСКОВ
# ============================================

class KappaBlockedSession(BaseModel):
    """Одна сессия, которую повтор не починит."""
    session: Optional[str] = Field(None, description="BIDS-ключ сессии")
    reason: str = Field(
        ..., description="name_clash | missing_files | supersedes_kappa"
    )
    message: str = Field("", description="Объяснение для оператора")
    expert_masks: int = Field(
        0, description="Сколько экспертных масок у сессии — они переживут замену"
    )


class KappaNotProcessedSession(BaseModel):
    """Сессия, потерянная при обработке: в счёт входит, в Kappa не грузится."""
    session: Optional[str] = Field(None, description="BIDS-ключ сессии")
    message: str = Field("", description="Чего не хватает, например «нет t2fl и маски сегментации»")


class KappaDeliveryStatus(BaseModel):
    """Состояние выгрузки прогона в Kappa."""
    status: str = Field(..., description="pending | done | needs_attention")
    delivered: int = Field(0, description="Сколько сессий уже в датасете")
    total: int = Field(0, description="Сколько сессий вышло из этапа 01")
    blocked: List[KappaBlockedSession] = Field(default_factory=list)
    not_processed: List[KappaNotProcessedSession] = Field(default_factory=list)
    next_attempt_at: Optional[datetime] = Field(
        None, description="Когда будет следующая автоматическая попытка"
    )
    reason: Optional[str] = Field(
        None, description="network | no_session | name_clash | missing_files | stuck"
    )


class PipelineRunHistoryItem(BaseModel):
    """История одного запуска"""
    run_id: str = Field(..., description="ID запуска")
    input_path: str = Field(..., description="Путь к входным данным")
    output_path: str = Field(..., description="Путь к выходным данным")
    status: PipelineStatus = Field(..., description="Статус выполнения")
    current_stage: Optional[int] = Field(0, description="Текущий этап (1-6)")
    quality_score: Optional[float] = Field(None, description="Оценка качества")
    quality_category: Optional[str] = Field(None, description="Категория качества")
    created_at: datetime = Field(..., description="Время создания")
    started_at: Optional[datetime] = Field(None, description="Время начала выполнения")
    completed_at: Optional[datetime] = Field(None, description="Время завершения")
    duration_seconds: Optional[int] = Field(None, description="Длительность в секундах")
    lesion_type: Optional[str] = Field(None, description="Тип поражения")
    kappa_upload: Optional[KappaDeliveryStatus] = Field(
        None, description="Состояние выгрузки в Kappa; None — выгрузка не предполагалась"
    )
    classification: Optional[Any] = Field(
        None,
        description="Вердикт классификации из файла прогона; null, если файла нет",
    )


class PipelineHistoryResponse(BaseModel):
    """Список истории запусков"""
    total: int = Field(..., description="Общее количество запусков")
    runs: List[PipelineRunHistoryItem] = Field(..., description="Список запусков")


# ============================================
# СЛУЖЕБНЫЕ МОДЕЛИ
# ============================================

class HealthCheckResponse(BaseModel):
    """Ответ health check"""
    status: str = Field("ok", description="Статус сервиса")
    timestamp: datetime = Field(..., description="Текущее время сервера")
    version: str = Field(..., description="Версия API")


# ============================================
# МОДЕЛИ ДЛЯ МС-ОТЧЁТА
# ============================================

class LesionStatsReport(BaseModel):
    """Статистика очагов МС для одной сессии"""
    patient_id: str
    session_id: str
    lesion_count: int
    total_volume_cm3: float
    mean_lesion_volume_cm3: float
    lesion_volumes_cm3: List[float]
    lesion_volumes_by_label: Dict[str, float] = Field(default_factory=dict)

class LesionStatsListResponse(BaseModel):
    total: int
    reports: List[LesionStatsReport]

class LongitudinalPoint(BaseModel):
    """Одна точка лонгитюдного ряда"""
    session_id: str
    scan_date: Optional[str] = None
    total_volume_cm3: float
    lesion_count: Optional[int] = None
    # Клинические классы глиобластомы из отчёта этапа 06. У РС их нет, у ГБМ
    # нет lesion_count: очаг один, мерой служит объём. total_volume_cm3 у ГБМ
    # равен tumor_core — так основная линия графика остаётся одной и той же.
    tumor_core_cm3: Optional[float] = None
    ce_positive_cm3: Optional[float] = None
    ce_negative_cm3: Optional[float] = None
    edema_cm3: Optional[float] = None

class LongitudinalResponse(BaseModel):
    patient_id: str
    lesion_type: str
    points: List[LongitudinalPoint]

class DeidentificationTag(BaseModel):
    """Один идентифицирующий тег в проверке деперсонализации"""
    tag: str = Field(..., description="Адрес тега, например (0010,0030)")
    name: str = Field(..., description="Имя тега")
    pseudonym_target: bool = Field(
        False, description="В этот тег пишется sub-XXX; значение-псевдоним "
                           "нарушением не считается")
    present: int = Field(..., description="В скольких файлах тег присутствует")
    with_value: int = Field(..., description="В скольких из них он непустой")
    violations: int = Field(
        ..., description="В скольких файлах найдено персональное значение")
    example_file: Optional[str] = Field(
        None, description="Где смотреть; само значение не сохраняется")
    source_with_value: Optional[int] = Field(
        None, description="Для сравнения: в скольких исходных файлах заполнен")


class DeidentificationResponse(BaseModel):
    """Проверка деперсонализации сформированного исследования (ПМИ, таблица 3)"""
    checked: bool = Field(
        ..., description="False — проверять было нечего; это не «проверка прошла»")
    sampled: bool = Field(False, description="Проверена выборка, а не все файлы")
    files_per_directory: Optional[int] = None
    files_checked: int
    files_unreadable: int = 0
    violations_total: int
    source_files_checked: Optional[int] = Field(
        None, description="Сколько исходных файлов просмотрено для сравнения")
    tags: List[DeidentificationTag]


class StageStatistics(BaseModel):
    """Сколько сессий вошло в этап и сколько вышло полными"""
    stage_number: int = Field(..., description="Номер этапа, как его показывает интерфейс")
    stage: str = Field(..., description="Внутреннее имя этапа, например 03_convert")
    complete_sessions: int = Field(..., description="Вышло полными")
    total_sessions: int = Field(..., description="Вошло в этап")
    lost_sessions: int = Field(
        ...,
        description="Разница total - complete. Потерей это становится только "
                    "у завершённого этапа: у идущего несделанное ещё не "
                    "потеряно. Вердикт выносит тот, кто знает статус этапа",
    )
    live: bool = Field(
        False,
        description="Число посчитано по файлам на диске, а не взято из отчёта "
                    "валидатора. Это про ИСТОЧНИК числа, а не про состояние "
                    "этапа: у 07 и 08 отчётов нет вовсе, и их завершённый "
                    "итог тоже приходит живым счётом",
    )
    complete_patients: Optional[int] = None
    total_patients: Optional[int] = None
    success_rate_percent: Optional[float] = None


class StageStatisticsResponse(BaseModel):
    """Итоги этапов прогона. Этап без отчёта в список не попадает."""
    stages: List[StageStatistics] = Field(default_factory=list)


class RejectedFile(BaseModel):
    """Входной файл, отклонённый проверкой корректности (этап 01)"""
    file: str = Field(..., description="Имя файла")
    reason: str = Field(..., description="Причина отклонения, текстом для оператора")
    patient_id: str = Field("", description="Пациент, если файл удалось отнести")
    session_id: str = Field("", description="Сессия")
    modality: str = Field("", description="Модальность серии")
    path: str = Field("", description="Полный путь к исходному файлу")

class ValidationErrorsResponse(BaseModel):
    """Отчёт о проверке корректности входных данных прогона"""
    total_rejected: int
    rejected_files: List[RejectedFile]
    timestamp: Optional[str] = None

class VolumeDeltaEntry(BaseModel):
    """Изменение объёма одного класса между двумя сессиями"""
    name: str = Field(..., description="tumor_core | ce_positive | ce_negative | edema")
    name_ru: str = Field(..., description="Название класса для оператора")
    from_cm3: float = Field(..., description="Объём в более ранней сессии, см³")
    to_cm3: float = Field(..., description="Объём в более поздней сессии, см³")
    delta_cm3: float = Field(..., description="Разница объёмов, см³")
    delta_percent: Optional[float] = Field(
        None,
        description="Относительное изменение, %. None, если в ранней сессии "
                    "объём нулевой — делить не на что",
    )
    # Направление по знаку разницы, без клинической трактовки. Категории
    # ответа на лечение (RANO и подобные) требуют врачебных порогов, которых
    # у нас нет: выдумывать их в коде нельзя.
    direction: str = Field(..., description="growth | reduction | stable")

class VolumeDiffPair(BaseModel):
    """Динамика объёмов между двумя соседними по времени сессиями"""
    from_session_id: str
    to_session_id: str
    from_scan_date: Optional[str] = None
    to_scan_date: Optional[str] = None
    classes: List[VolumeDeltaEntry]

class VolumeDiffResponse(BaseModel):
    """Количественная оценка динамики по всем парам соседних сессий"""
    patient_id: str
    lesion_type: str
    pairs: List[VolumeDiffPair]

class LesionDiffEntry(BaseModel):
    """Классификация одного очага между двумя сессиями"""
    label: int = Field(..., description="Label очага в labeled-маске")
    status: str = Field(..., description="new | growing | stable | resolved")
    volume_cm3: float = Field(..., description="Объём в текущей сессии, см³ (0 если resolved)")
    previous_volume_cm3: float = Field(..., description="Объём в предыдущей сессии, см³ (0 если new)")
    # Раскрытие пограничных вердиктов (KI-074). Допуск сопоставления
    # dilation_voxels подбирали под дрожание модели, которого нет (KI-037), —
    # значит он не гасит шум, а принимает клинические решения. Правильное
    # значение требует врача, поэтому вердикт не меняем, а показываем, где он
    # решён на грани.
    margin_mm: Optional[float] = Field(
        None,
        description="Зазор до встречной стороны, мм: для new — до ближайшего "
                    "прежнего очага, для resolved — до текущего, для "
                    "сопоставленных — 0 при прямом пересечении. "
                    "None, если в другой сессии нет зачтённых очагов",
    )
    borderline: bool = Field(
        False,
        description="Вердикт переворачивается при сдвиге допуска на один воксель",
    )
    matched_prev_count: int = Field(
        0,
        description="Сколько прежних очагов сопоставлено с этим. >1 означает, "
                    "что их объёмы просуммированы — растущий очаг мог стать "
                    "«стабильным», а прежние не попасть в resolved",
    )

class LongitudinalDiffPair(BaseModel):
    """Диагностика очагов между двумя соседними по времени сессиями"""
    from_session_id: str = Field(..., description="Более ранняя сессия")
    to_session_id: str = Field(..., description="Более поздняя сессия")
    new_count: int
    growing_count: int
    stable_count: int
    resolved_count: int
    # Сколько вердиктов в паре решены на грани допуска (см. LesionDiffEntry).
    borderline_count: int = 0
    lesions: List[LesionDiffEntry]
    # Диагностика недостоверна, если сессии плохо ко-регистрированы: очаги не
    # пересекаются и всё считается как «новое + исчезло». reliable=False → фронт
    # показывает предупреждение вместо цифр.
    reliable: bool = True
    coregistration_dice: Optional[float] = Field(
        None, description="Dice перекрытия мозга сессий; ниже порога — недостоверно"
    )

class LongitudinalDiffResponse(BaseModel):
    """Диагностика очагов по всем парам соседних сессий пациента"""
    patient_id: str
    pairs: List[LongitudinalDiffPair]

class LesionTrackPoint(BaseModel):
    """Очаг одного трека в одной сессии"""
    session_id: str
    component_id: Optional[int] = Field(
        None,
        description="Номер очага в карте меток Этапа 08 — по нему же "
                    "подтягиваются зоны McDonald. None у исчезнувшего очага: "
                    "в этой сессии его нет",
    )
    volume_mm3: Optional[float] = Field(
        None, description="None у исчезнувшего очага",
    )
    event: str = Field(
        ...,
        description="new / growing / shrinking / stable / disappeared. "
                    "Считается относительно предыдущей сессии трека",
    )


class LesionTrack(BaseModel):
    """Траектория одного очага по истории сессий пациента"""
    track_id: str
    points: List[LesionTrackPoint]
    needs_visual_check: bool = Field(
        False,
        description="Сопоставление ненадёжно: далеко разъехались центроиды, "
                    "нет перекрытия при заметном расстоянии между "
                    "поверхностями, или объём изменился более чем втрое",
    )
    overall_trend: str = Field(
        ...,
        description="Тренд по всей истории очага: growing / shrinking / "
                    "stable / resolved / single. Сравнивается первая точка с "
                    "последней, а не соседние — иначе очаг, выросший и "
                    "вернувшийся к исходному объёму, числился бы растущим",
    )


class MethodDivergenceEntry(BaseModel):
    """Один очаг, по которому два метода сказали разное"""
    component_id: int
    track_id: Optional[str] = Field(
        None, description="None — очаг виден только попарному дифу",
    )
    old_status: Optional[str] = Field(
        None, description="None — попарный диф об этом очаге промолчал",
    )
    new_event: Optional[str] = Field(
        None, description="None — трекинг об этом очаге промолчал",
    )


class MethodDivergence(BaseModel):
    """Расхождение двух методов динамики по одной паре соседних сессий.

    Счёта считают ОЧАГИ, а не записи: одно разногласие об одном очаге может
    дать две записи (прежняя метка «исчезла», текущая «новая»), и они
    схлопываются по треку.
    """
    from_session_id: str
    to_session_id: str
    conflict_count: int = Field(
        0, description="Очаги, по которым методы прямо противоречат друг другу",
    )
    new_category_count: int = Field(
        0,
        description="Очаги, где новый метод уточняет старый, а не спорит с ним. "
                    "Единственный случай — регресс: у попарного дифа категории "
                    "«уменьшается» нет вовсе",
    )
    conflicts: List[MethodDivergenceEntry] = []
    new_categories: List[MethodDivergenceEntry] = []


class LongitudinalTracksResponse(BaseModel):
    """Сквозные траектории очагов РС по всей истории пациента"""
    patient_id: str
    sessions: List[str]
    tracks: List[LesionTrack]
    comparison_mode: bool = Field(
        False,
        description="Включён режим явного сравнения с попарным дифом. "
                    "Временный, закрывается решением врача",
    )
    divergence: List[MethodDivergence] = Field(
        default_factory=list,
        description="Пусто, если режим сравнения выключен",
    )
    unreliable_pairs: List[str] = Field(
        default_factory=list,
        description="Пары сессий, забракованные по со-регистрации: через них "
                    "треки не проходят, потому что тождество очага нельзя "
                    "утверждать через границу, где снимки не совмещены",
    )
