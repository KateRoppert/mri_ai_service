"""
Основное FastAPI приложение
"""

import asyncio
import uuid
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, WebSocket, WebSocketDisconnect, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta, timezone
from pathlib import Path
from contextlib import asynccontextmanager
import json
import logging
import re
import shutil
import signal
import subprocess
import uvicorn
import os
import yaml
from pydantic import BaseModel
from typing import Optional, List, Dict, Any, Literal

from lesion_diff import cached_compare_labeled_masks, coregistration_dice
from lesion_tracks import cached_build_tracks
from lobar_overlay import (
    OUTSIDE_ATLAS_INDEX, atlas_on_grid, legacy_report_grid_is_compatible, load_lobe_mapping, nifti_bytes,
)
from preprocessing_version import compute_preprocessing_id, get_version_config
from track_divergence import compare_verdicts
from patient_registry import find_by_patient_id, find_by_bids_id, find_by_bids_subject

from config import applicable_stage_numbers, settings

# Persistent cache for longitudinal lesion diffs (see cached_compare_labeled_masks).
# Lives under the mounted data dir so it survives container restarts.
DIFF_CACHE_DIR = Path(__file__).parent / "data" / "diff_cache"

# Кэш сквозных треков (см. cached_build_tracks). Отдельный от кэша дифа: это
# другой метод с другими параметрами, и смешивать их ключи незачем.
TRACKS_CACHE_DIR = Path(__file__).parent / "data" / "tracks_cache"

# Below this brain-overlap Dice, two sessions are treated as not co-registered:
# the lesion diff would be meaningless (lesions don't overlap, everything counts
# as new+resolved), so the pair is flagged unreliable instead of reported.
# Well-registered pairs measure ~0.88-0.98; a gross failure (partial coverage /
# bad registration) measures ~0.4.
COREG_DICE_THRESHOLD = 0.7
from roles import require_expert, role_for_login, ROLE_NAMES_RU
from models import (
    PipelineStartRequest,
    PipelineStartResponse,
    DeleteRunsRequest,
    DeleteRunsResponse,
    RequeueRequest,
    PipelineStatusResponse,
    PipelineStatus,
    StageProgress,
    PipelineHistoryResponse,
    PipelineRunHistoryItem,
    HealthCheckResponse,
    QualityReportResponse,
    QualityReportListResponse,
    QualityMetrics,
    NIfTIFile,
    NIfTIFilesResponse,
    VolumeReportListResponse,
    LobarReportListResponse,
    MgmtReportListResponse,
    MgmtRunResponse,
    McDonaldReportListResponse,
    LesionStatsReport,
    LesionStatsListResponse,
    LongitudinalPoint,
    LongitudinalResponse,
    LongitudinalDiffResponse,
    LongitudinalDiffPair,
    LesionDiffEntry,
    VolumeDeltaEntry,
    VolumeDiffPair,
    VolumeDiffResponse,
    ValidationErrorsResponse,
    StageStatisticsResponse,
    DeidentificationResponse,
    IncompletePatientsResponse,
    SeriesAssignment,
    RelabelSeriesRequest,
    RelabelSeriesResponse,
    AssignmentRequest,
    AssignmentResponse,
    DiscardSessionResponse,
    MergeSessionsRequest,
    MergeSessionsResponse,
    PipelineLossesResponse,
    KappaDeliveryStatus,
    KappaBlockedSession,
    ReplaceEntityResponse,
    KappaNotProcessedSession,
    LesionTrack,
    LesionTrackPoint,
    LongitudinalTracksResponse,
    MethodDivergence,
    MethodDivergenceEntry,
)
from config_diff import diff_configs
from database import (
    get_db,
    init_db,
    create_pipeline_run,
    get_pipeline_run,
    get_active_run_by_output_path,
    queue_requeue,
    clear_queued_requeue,
    clear_all_queued_requeues,
    delete_pipeline_runs,
    update_pipeline_run,
    update_pipeline_run_if_active,
    get_stage_executions,
    update_stage_execution,
    get_pipeline_history,
    reconcile_orphaned_runs,
    get_kappa_delivery,
    SessionLocal,
    PipelineRun,
)
from websocket_manager import ws_manager
from pipeline_monitor import pipeline_monitor, PREPROCESSING_CONFIG
from pipeline_manager import PipelineManager, wait_for_pipeline, append_master_log_note
from mgmt_jobs import mgmt_jobs, session_key as mgmt_session_key
from scripts.mgmt_status import run_sessions as run_mgmt_sessions
import requeue_service
import numbering
from fastapi.middleware.cors import CORSMiddleware

# Настройка логирования
logging.basicConfig(
    level=settings.log_level,
    format='%(asctime)s | %(levelname)-7s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Зеркалируем консольный лог сервиса в файл с посуточной ротацией:
#   logs/service.log            — сегодняшний день
#   logs/service-YYYY-MM-DD.log — прошлые дни (хранится 14 последних)
# Это журнал САМОГО сервиса (старт, API-запросы, активность Каппы, ошибки).
# Детальные логи каждого прогона пишутся отдельно в папку прогона
# (<output>/logs/pipeline_master.log + per-stage), здесь их не дублируем.
from logging.handlers import TimedRotatingFileHandler  # noqa: E402

_SERVICE_LOG_DIR = os.environ.get("SERVICE_LOG_DIR", "/app/logs")
try:
    os.makedirs(_SERVICE_LOG_DIR, exist_ok=True)
    _svc_handler = TimedRotatingFileHandler(
        os.path.join(_SERVICE_LOG_DIR, "service.log"),
        when="midnight", backupCount=14, encoding="utf-8",
    )
    # Rotated files become service-YYYY-MM-DD.log instead of service.log.YYYY-MM-DD.
    _svc_handler.suffix = "%Y-%m-%d"
    _svc_handler.namer = lambda path: path.replace(".log.", "-") + ".log"
    _svc_handler.setFormatter(logging.Formatter(
        fmt='%(asctime)s | %(levelname)-7s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    ))
    logging.getLogger().addHandler(_svc_handler)  # root: app + library loggers propagate here
    logger.info(
        "Service log file: %s/service.log (daily rotation, 14-day retention)",
        _SERVICE_LOG_DIR,
    )
except Exception as _svc_log_err:
    logger.warning(
        "Could not set up service log file in %s: %s", _SERVICE_LOG_DIR, _svc_log_err
    )


# Lifespan context manager для инициализации/завершения
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения"""
    # Startup
    logger.info(f"Запуск {settings.app_name} v{settings.app_version}")
    init_db()
    from patient_registry import ensure_tables, reconcile_registry_bids_ids
    ensure_tables()
    logger.info("Таблицы реестра и валидаций инициализированы")
    logger.info("База данных инициализирована")

    # Keep registry BIDS ids in sync with the persistent allocator (the source of
    # truth). Historically register_patient did not update bids_id, so patients
    # re-numbered by the allocator kept a stale subject id and their longitudinal
    # view broke. Idempotent — a no-op once everything already matches.
    try:
        n_bids = reconcile_registry_bids_ids()
        if n_bids:
            logger.warning(f"Реконсиляция реестра: обновлено bids_id у {n_bids} записей")
    except Exception as e:
        logger.error(f"Реконсиляция реестра не удалась: {e}")

    # A pipeline run is a subprocess of this backend, so it cannot survive a
    # restart. Reconcile any run left 'running'/'pending' from a previous process
    # to 'failed' — otherwise the frontend history auto-refresh polls them forever.
    _reco_db = SessionLocal()
    try:
        n = reconcile_orphaned_runs(_reco_db)
        if n:
            logger.warning(f"Реконсиляция: {n} осиротевших прогонов помечены failed")
    finally:
        _reco_db.close()

    # A run is a subprocess of this backend, so anything it was waiting for
    # is gone after a restart. Starting a queued requeue automatically would
    # be unsafe — the orchestrator may have died midway through writing
    # dataset_mapping.json — so the intent is dropped and the doctor clicks
    # again, with the history showing why.
    _q_db = SessionLocal()
    try:
        n_queued = clear_all_queued_requeues(_q_db)
        if n_queued:
            logger.warning(
                "Сняты с очереди %d запуск(ов): прогон, которого они ждали, "
                "не пережил перезапуск бэкенда", n_queued,
            )
    finally:
        _q_db.close()

    from kappa_delivery_worker import start_delivery_worker
    _delivery_task = start_delivery_worker()

    yield

    # Shutdown
    _delivery_task.cancel()
    logger.info("Завершение работы приложения")


# Создаём приложение с lifespan
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API для веб-интерфейса AI-сервиса распознавания поражений головного мозга",
    lifespan=lifespan
)

# CORS middleware для production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Для Docker - фронт и бэк на одном порту
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Создаём экземпляр менеджера pipeline
pipeline_manager = PipelineManager()


# ============================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================

def preprocessing_snapshot_path(run_id: str) -> Path:
    """Where a stopped run's preprocessing settings were copied at stop time."""
    return pipeline_manager.runtime_config_path(run_id).parent / f"preprocessing_{run_id}.yaml"


def load_config_snapshot(config_path: Optional[str]) -> dict:
    """Settings a stopped run was started with, or {} if not retained."""
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning("Could not read config snapshot %s: %s", path, e)
        return {}


def _kill_process_tree(process: subprocess.Popen) -> None:
    """
    Kill the whole process group of a subprocess, not just the direct
    child. orchestrator.py runs each pipeline stage as its own child
    subprocess; process.kill() only signals the immediate orchestrator.py
    process, leaving a currently-running stage subprocess orphaned and
    still executing — invisible to the DB/UI — for however long it takes
    to finish on its own (see KI-052 in KNOWN_ISSUES.md). Requires the
    process to have been started with start_new_session=True so it has
    its own group to kill (see PipelineManager.start_pipeline).
    """
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except ProcessLookupError:
        # Already exited on its own — nothing to kill.
        pass


def run_pipeline_background(
    run_id: str,
    input_path: str,
    output_path: str,
    db: Session,
    lesion_type: str = "glioblastoma",
    snapshot_runtime_config: Optional[Path] = None,
    preprocessing_snapshot: Optional[Path] = None,
    numbering_scope: Optional[str] = None,
    kappa_user_name: Optional[str] = None,
):
    """
    Фоновая задача для запуска pipeline
    
    Args:
        run_id: ID запуска
        input_path: Путь к входным данным
        output_path: Путь к результатам
        db: Сессия БД
        snapshot_runtime_config: retained pipeline runtime YAML when resuming
            a stopped run with use_snapshot
        preprocessing_snapshot: retained preprocessing YAML for that resume
    """
    logger.info(f"Фоновый запуск pipeline для run_id: {run_id}")
    
    # only_if_active: a stop may have already committed on another Session
    updated = update_pipeline_run_if_active(
        db, run_id, status="running", started_at=datetime.now(timezone.utc)
    )
    if updated is None:
        logger.info("Run %s is no longer active — not starting pipeline", run_id)
        return
    
    # Запускаем pipeline
    process = pipeline_manager.start_pipeline(
        run_id, input_path, output_path,
        lesion_type=lesion_type,
        snapshot_runtime_config=snapshot_runtime_config,
        preprocessing_snapshot=preprocessing_snapshot,
        numbering_scope=numbering_scope,
        kappa_user_name=kappa_user_name,
    )
    
    if not process:
        # Ошибка запуска — do not clobber a stop that committed during start
        update_pipeline_run_if_active(
            db,
            run_id,
            status="failed",
            error_message="Не удалось запустить pipeline",
            completed_at=datetime.now(timezone.utc)
        )
        logger.error(f"Не удалось запустить pipeline для run_id: {run_id}")
        return
    
    # Ждём завершения процесса
    try:
        # Stop may have committed while validate_input_path / Popen ran.
        db.expire_all()
        run = get_pipeline_run(db, run_id)
        if run and run.status == PipelineStatus.STOPPED.value:
            logger.info(
                "Run %s was stopped before the process was waited on — killing",
                run_id,
            )
            _kill_process_tree(process)
            return

        # Killed for being stuck, not for being long — see wait_for_pipeline
        # and KI-052. No total-duration limit: Stop covers "end it now".
        stall_seconds = settings.pipeline_stall_timeout_seconds
        logger.info(
            "Порог простоя для run_id %s: %ss без изменений в %s",
            run_id, stall_seconds, output_path,
        )
        waited = wait_for_pipeline(process, output_path, stall_seconds)

        if waited.stalled:
            idle_min = int(waited.idle_seconds // 60)
            limit_min = int(stall_seconds // 60)
            logger.error(
                "Pipeline %s завис: нет изменений в %s %s мин — останавливаем",
                run_id, output_path, idle_min,
            )
            # Before the kill: SIGKILL gives the orchestrator no chance to
            # log, and the master log would otherwise just stop mid-line.
            append_master_log_note(
                output_path,
                f"PIPELINE KILLED BY BACKEND: no file changed under the output "
                f"folder for {idle_min} min (stall timeout {limit_min} min)",
            )
            _kill_process_tree(process)
            update_pipeline_run_if_active(
                db,
                run_id,
                status="failed",
                error_message=(
                    f"Запуск остановлен: нет активности {idle_min} мин "
                    f"(порог простоя {limit_min} мин)"
                ),
                completed_at=datetime.utcnow()
            )
            return

        stdout, stderr = waited.stdout, waited.stderr
        return_code = waited.returncode

        if return_code == 0:
            # Успешное завершение
            logger.info(f"Pipeline успешно завершён для run_id: {run_id}")
            
            # Получаем отчёты о качестве (теперь это список)
            quality_reports = pipeline_manager.get_quality_report(output_path)
            quality_score = None
            quality_category = None

            if quality_reports and len(quality_reports) > 0:
                # Берём первый отчёт для общей оценки
                first_report = quality_reports[0]
                quality_score = first_report.get('quality_score')
                quality_category = first_report.get('quality_category')
                
                logger.info(f"Качество: {quality_score} ({quality_category}), всего отчётов: {len(quality_reports)}")
            
            # only_if_active: a stop may have already committed on another Session
            update_pipeline_run_if_active(
                db,
                run_id,
                status="completed",
                overall_progress=100.0,
                quality_score=quality_score,
                quality_category=quality_category,
                completed_at=datetime.utcnow()
            )
        else:
            # Ошибка выполнения
            logger.error(f"Pipeline завершился с ошибкой для run_id: {run_id}, код: {return_code}")
            
            # Логируем полный stderr для отладки
            if stderr:
                logger.error(f"STDERR от pipeline:\n{stderr}")
            if stdout:
                logger.info(f"STDOUT от pipeline:\n{stdout}")
            
            error_msg = stderr[-500:] if stderr else "Неизвестная ошибка"
            
            update_pipeline_run_if_active(
                db,
                run_id,
                status="failed",
                error_message=error_msg,
                completed_at=datetime.utcnow()
            )
            
    except Exception as e:
        # Другие ошибки
        logger.error(f"Ошибка выполнения pipeline для run_id: {run_id}: {e}")

        update_pipeline_run_if_active(
            db,
            run_id,
            status="failed",
            error_message=str(e),
            completed_at=datetime.utcnow()
        )
    
    finally:
        # Мониторинг остановится автоматически когда pipeline завершится
        # (проверка статуса в _monitor_loop)

        # Normal completion, failure and timeout all land here — the process
        # is no longer running, so a stop request must stop finding it.
        pipeline_manager.unregister_process(run_id)

        # Stopped runs keep the runtime config as a snapshot for resume.
        # Re-read past this Session's cache — stop commits on another Session.
        # Keep if status is stopped OR config_path was recorded (belt after races).
        db.expire_all()
        run = get_pipeline_run(db, run_id)
        keep_as_snapshot = bool(
            run and (
                run.status == PipelineStatus.STOPPED.value
                or run.config_path
            )
        )
        pipeline_manager.cleanup_runtime_config(
            run_id,
            keep_for_debug=settings.keep_runtime_configs,
            keep_as_snapshot=keep_as_snapshot,
        )


# ============================================
# API ENDPOINTS
# ============================================

@app.get("/api/fs/directories")
def browse_directories(path: str = ""):
    """Содержимое папки для полей пути на форме запуска.

    Файлы перечисляются наравне с папками и помечаются `is_dir: false`:
    они показываются для ориентира, но выбрать их нельзя.
    """
    from fs_browser import list_directories

    try:
        return list_directories(path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Папка не найдена")
    except NotADirectoryError:
        raise HTTPException(status_code=400, detail="Это не папка")
    except PermissionError:
        # Одним ответом и выход за корни, и нечитаемый каталог: для
        # оператора это один и тот же исход — сюда ходить нельзя. Список
        # корней в тексте, иначе набравший /data не узнает, куда можно.
        from fs_browser import ALLOWED_ROOTS

        raise HTTPException(
            status_code=403,
            detail=f"Эта папка недоступна. Доступны: {', '.join(ALLOWED_ROOTS)}",
        )


@app.get("/api/health", response_model=HealthCheckResponse)
async def root():
    """Health check endpoint"""
    return HealthCheckResponse(
        status="ok",
        timestamp=datetime.now(timezone.utc),
        version=settings.app_version
    )


def _refuse_if_path_busy(db: Session, output_path: str) -> None:
    """409 if another pending/running run already writes to `output_path`.

    KI-068: two clicks on «Запуск» 40 s apart started two runs into the same
    folder. They shared bids_organized/, preprocessed/ and temp/; HD-BET was
    OOM-killed and the host ran out of memory. The guard this calls already
    existed and was used by three other endpoints — the one that starts a run
    was the only entrance without it.

    The frontend's loading button is not a substitute: start_pipeline hands the
    work to BackgroundTasks and returns within about a second, so the button
    re-enables while the run keeps going for minutes.
    """
    active_on_path = get_active_run_by_output_path(db, output_path)
    if active_on_path is None:
        return
    raise HTTPException(
        status_code=409,
        detail=(
            f"В эту папку уже идёт обработка (запуск {active_on_path.run_id}) — "
            f"дождитесь её завершения или укажите другую папку"
        ),
    )


@app.post("/api/pipeline/start", response_model=PipelineStartResponse)
async def start_pipeline(
    request: PipelineStartRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Запуск pipeline для обработки DICOM данных
    
    Args:
        request: Параметры запуска (пути входа/выхода)
        background_tasks: FastAPI background tasks
        db: Сессия БД
        
    Returns:
        Информация о созданном запуске
    """
    logger.info(f"Получен запрос на запуск pipeline: {request.input_path}")
    
    # Определяем output_path
    if request.use_default_output:
        output_path = str(settings.default_output_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    elif request.output_path:
        output_path = request.output_path
    else:
        output_path = str(settings.default_output_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    
    # Валидация входного пути
    if not pipeline_manager.validate_input_path(request.input_path):
        raise HTTPException(
            status_code=400,
            detail="Входная директория не существует или пуста"
        )

    # Before numbering, not after: numbering.scope_for_run can CREATE a Kappa
    # dataset (kappa_dataset_resolver.resolve_or_create) and raise the
    # numbering floor. A request we are about to refuse must not leave traces
    # in an external system.
    _refuse_if_path_busy(db, output_path)

    # BIDS numbering scope: the Kappa dataset this run numbers subjects in
    # and uploads to. Resolved (or created) here, before the run row exists,
    # so a permissions error surfaces before GPU time is spent (KI-057) and
    # so numbering and upload cannot target different datasets. A run must
    # start even when Kappa is unreachable — see numbering.scope_for_run.
    lesion_type = request.lesion_type or "glioblastoma"
    run_id = str(uuid.uuid4())
    # A disease with empty kappa_labels has no mask to deliver. Asking Kappa
    # for a dataset here would create one (resolve_or_create) and then leave
    # the run pending forever, because the worker can never finish it.
    from utils.lesion_type_registry import uploads_to_kappa
    intends_upload = uploads_to_kappa(lesion_type)
    numbering_scope, kappa_dataset_id, scope_warning = await numbering.scope_for_run(
        run_id, lesion_type, request.kappa_session_id,
        intends_upload=intends_upload,
    )

    # Pinned here, next to the dataset and for the same reason: by upload time
    # the live preprocessing config may be a different file, and a deferred
    # delivery would then label this run's data with settings it never used
    # (KI-085). Deliberately above the busy-path check below — nothing may sit
    # between that check and the row write.
    run_preprocessing_id = numbering.pin_preprocessing_id()

    # Upload intent, recorded at birth. A run that will go to Kappa is
    # pending even when Kappa is unreachable — that is the point of deferred
    # delivery. A disease with nothing to upload is terminal instead:
    # `not_applicable` is outside the worker's and the summary's
    # pending/needs_attention filter, so the badge does not grow.
    # The owning account may be unknown for now; logging in adopts pending
    # runs (kappa_delivery_worker.adopt_orphan_runs). CLI and orchestrator
    # runs do not pass through here and so stay out of the queue by construction.
    upload_status = "pending" if intends_upload else "not_applicable"
    upload_user_id = None
    upload_user_name = None
    if request.kappa_session_id:
        from kappa_auth import get_session as _get_kappa_session
        _session = _get_kappa_session(request.kappa_session_id)
        if _session:
            upload_user_id = _session.get("user_id")
            upload_user_name = _session.get("user_name")

    # Again, with the row write as the very next statement. `await
    # scope_for_run` above yields the event loop, so two simultaneous starts
    # both pass the early check while neither has written its row yet. Checking
    # where nothing can intervene before the write is what actually closes it.
    _refuse_if_path_busy(db, output_path)

    # Создаём запись в БД
    run = create_pipeline_run(
        db,
        run_id=run_id,
        input_path=request.input_path,
        output_path=output_path,
        lesion_type=lesion_type,
        kappa_dataset_id=kappa_dataset_id,
        kappa_upload_status=upload_status,
        kappa_user_id=upload_user_id,
        preprocessing_id=run_preprocessing_id,
    )

    # Открываем лог выгрузки в папке запуска: куда поедут пациенты и
    # знаем ли мы это уже сейчас.
    import kappa_run_log
    kappa_run_log.log_start(output_path, kappa_dataset_id, scope_warning)

    # Запускаем pipeline в фоновой задаче
    background_tasks.add_task(
        run_pipeline_background,
        run.run_id,
        run.input_path,
        run.output_path,
        db,
        lesion_type=lesion_type,
        numbering_scope=numbering_scope,
        kappa_user_name=upload_user_name,
    )

    # Запускаем мониторинг (из асинхронного контекста)
    asyncio.create_task(pipeline_monitor.start_monitoring(
        run.run_id, run.output_path, request.kappa_session_id, request.lesion_type
    ))

    logger.info(f"Pipeline запущен с run_id: {run.run_id}")
    
    return PipelineStartResponse(
        run_id=run.run_id,
        status=PipelineStatus.PENDING,
        message=(scope_warning or "Pipeline запущен и будет выполнен в фоновом режиме"),
        created_at=run.created_at,
        lesion_type=run.lesion_type,
        numbering_scope=numbering_scope,
    )


@app.post("/api/pipeline-runs/{run_id}/stop")
async def stop_pipeline_run(
    run_id: str,
    db: Session = Depends(get_db),
):
    """
    Остановить выполняющийся запуск, сохранив уже полученные результаты.

    Kills the whole process group immediately — draining the current stage
    was rejected at design time because the wait is unbounded from the
    operator's point of view. Files being written at that moment are left
    truncated; the stages' completeness check (utils/nifti_integrity.py)
    makes sure they are recomputed rather than skipped on the next run.
    """
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    if run.status not in (PipelineStatus.PENDING, PipelineStatus.RUNNING):
        raise HTTPException(
            status_code=409,
            detail=f"Запуск уже завершён (статус: {run.status})",
        )

    # Commit stopped + snapshot path BEFORE kill so communicate() returning
    # on the background task cannot race a failed write into the gap.
    update_pipeline_run(
        db,
        run_id,
        status=PipelineStatus.STOPPED.value,
        stopped_at_stage=run.current_stage,
        config_path=str(pipeline_manager.runtime_config_path(run_id)),
        completed_at=datetime.utcnow(),
        # Снимаем прогон с очереди доставки здесь же, а не отдельным вызовом:
        # возобновление создаёт НОВЫЙ прогон из снимка, а этот остаётся
        # остановленным навсегда, и воркер доставки смотрит только на
        # завершённые. Оставленный `pending` не разрешится ничем и будет
        # вечно надувать плашку в истории числом, которое оператор не может
        # убрать никаким действием (так накопилось 12 прогонов к 30.11.2026).
        # Та же причина и то же значение, что у упавших прогонов в
        # pipeline_monitor._abandon_delivery.
        kappa_upload_status=None,
        kappa_upload_next_attempt=None,
    )

    # Retain preprocessing settings as they were at stop — resume compares
    # this copy against the live file (pipeline runtime YAML has no steps).
    try:
        if PREPROCESSING_CONFIG.is_file():
            snap = preprocessing_snapshot_path(run_id)
            snap.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PREPROCESSING_CONFIG, snap)
    except OSError as e:
        logger.warning(
            "Could not snapshot preprocessing config for run %s: %s", run_id, e
        )

    process = pipeline_manager.get_process(run_id)
    if process is not None:
        _kill_process_tree(process)
        pipeline_manager.unregister_process(run_id)
        logger.info("Stopped run %s at stage %s", run_id, run.current_stage)
    else:
        # No process for a run the DB calls active: the backend was restarted,
        # which killed the pipeline with it. Correct the record rather than
        # reporting an error for something already true.
        logger.warning(
            "Run %s marked active but no process found — recording as stopped",
            run_id,
        )

    # Push the new state to every open tab watching this run.
    await ws_manager.broadcast(run_id, {
        "type": "status",
        "status": PipelineStatus.STOPPED.value,
        "stopped_at_stage": run.current_stage,
    })

    return {
        "run_id": run_id,
        "status": PipelineStatus.STOPPED.value,
        "stopped_at_stage": run.current_stage,
    }


@app.post("/api/pipeline-runs/{run_id}/requeue", response_model=PipelineStartResponse)
async def requeue_pipeline_run(
    run_id: str,
    response: Response,
    body: RequeueRequest = Body(default_factory=RequeueRequest),
    db: Session = Depends(get_db),
):
    """
    Перезапускает pipeline на тех же input/output путях, что и исходный
    запуск. skip_existing (базовый конфиг) гарантирует, что реально
    обработается только дособранный вручную пациент.
    """
    original_run = get_pipeline_run(db, run_id)
    if not original_run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    # Another run may be writing to this output_path right now — either this
    # very run, or an earlier requeue-child of it. Two orchestrator
    # subprocesses over one bids_organized/dataset_mapping.json must never
    # exist, so we do not start; but refusing outright used to mean the
    # doctor had to come back later and remember to click again. The request
    # is remembered instead and starts itself when the path frees up.
    #
    # The flag goes on the run occupying the path, not on the one clicked
    # from: those are routinely different (a completed run's review is open
    # while its requeue-child still works), and it is the occupant's
    # completion that releases the path.
    active_on_path = get_active_run_by_output_path(db, original_run.output_path)
    if active_on_path and not body.queue_if_busy:
        # Unchanged refusal for callers that did not ask to be queued —
        # notably resuming a stopped run, which shares this endpoint and
        # makes no sense for a run that is still working.
        raise HTTPException(
            status_code=409,
            detail=(
                "Запуск ещё выполняется — дождитесь завершения перед "
                "повторным запуском"
                if active_on_path.run_id == original_run.run_id
                else "На этом пути уже выполняется другая обработка — "
                     "дождитесь её завершения"
            ),
        )
    if active_on_path:
        queue_requeue(db, active_on_path.run_id)
        response.status_code = 202
        logger.info(
            "Requeue поставлен в очередь на %s: ждём завершения %s",
            original_run.output_path, active_on_path.run_id,
        )
        return PipelineStartResponse(
            run_id=active_on_path.run_id,
            status=active_on_path.status,
            message="Запуск поставлен в очередь — начнётся после завершения текущего",
            created_at=active_on_path.created_at,
            lesion_type=active_on_path.lesion_type,
            queued=True,
        )

    # A stopped run may be resumed, but not blindly: resuming adopts current
    # settings, so a configuration changed since the stop would split the
    # output between two behaviours with nothing recording it.
    if original_run.status == PipelineStatus.STOPPED and not body.use_snapshot:
        # Compare the preprocessing copy taken at stop — not the pipeline
        # runtime YAML (config_path), which has no steps[].params.
        snapshot = load_config_snapshot(
            str(preprocessing_snapshot_path(original_run.run_id))
        )
        if not snapshot:
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": "snapshot_unavailable",
                    "message": (
                        "Снимок настроек предобработки недоступен — "
                        "возобновление на прежних настройках невозможно"
                    ),
                },
            )
        with open(PREPROCESSING_CONFIG, encoding="utf-8") as f:
            current = yaml.safe_load(f) or {}
        differences = diff_configs(snapshot, current)
        if differences:
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": "settings_changed",
                    "message": "Настройки изменились с момента остановки",
                    "differences": differences,
                },
            )

    # Resume on saved settings: require both retained files before creating
    # a new run. Falling back to live templates would silently mix stop-time
    # stage enablement with today's preprocessing steps.
    snapshot_runtime_config = None
    preprocessing_snapshot = None
    if (
        original_run.status == PipelineStatus.STOPPED
        and body.use_snapshot
    ):
        retained = (
            Path(original_run.config_path)
            if original_run.config_path
            else pipeline_manager.runtime_config_path(original_run.run_id)
        )
        pre = preprocessing_snapshot_path(original_run.run_id)
        if not retained.is_file():
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": "snapshot_unavailable",
                    "message": (
                        "Сохранённые настройки запуска недоступны — "
                        "возобновление на прежних настройках невозможно"
                    ),
                },
            )
        if not pre.is_file():
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": "snapshot_unavailable",
                    "message": (
                        "Снимок настроек предобработки недоступен — "
                        "возобновление на прежних настройках невозможно"
                    ),
                },
            )
        snapshot_runtime_config = retained
        preprocessing_snapshot = pre

    # No Kappa call here — resume/requeue inherits the parent run's already-
    # fixed dataset rather than resolving one, matching how the rest of this
    # path (no kappa_session_id below) already avoids Kappa on resume.
    # Everything from here is shared with the queue, which starts a run from
    # pipeline_monitor when a path frees up. It lives in requeue_service so
    # the purge and the superseding-session list are produced at the moment
    # of the actual start, never at click time.
    run = await requeue_service.start_requeue(
        db, original_run, body.kappa_session_id,
        snapshot_runtime_config=snapshot_runtime_config,
        preprocessing_snapshot=preprocessing_snapshot,
    )

    return PipelineStartResponse(
        run_id=run.run_id,
        status=PipelineStatus.PENDING,
        message="Pipeline перезапущен (skip_existing обработает только новые/изменённые данные)",
        created_at=run.created_at,
        lesion_type=run.lesion_type,
    )


@app.post("/api/pipeline-runs/delete", response_model=DeleteRunsResponse)
async def delete_runs(request: DeleteRunsRequest,
                      db: Session = Depends(get_db)):
    """Удалить записи истории запусков.

    Один эндпоинт и для «удалить выбранные», и для «очистить историю»: правила
    отказа одинаковые, а очистка не превращается в сотни запросов.

    Удаляется только запись. Файлы результатов на диске остаются (решение
    владельца 30.11.2026) — чистка диска ручная.

    Отказ по одному прогону не делает неуспешным весь вызов: при очистке
    истории нормально, что один прогон идёт прямо сейчас, а остальные
    удаляются. Поэтому 200 и разбор по строкам, а не 409 на всю партию.
    """
    result = delete_pipeline_runs(db, request.run_ids)
    return DeleteRunsResponse(**result)


@app.delete("/api/pipeline-runs/{run_id}/requeue")
async def cancel_queued_requeue(run_id: str, db: Session = Depends(get_db)):
    """Снять запуск с очереди на пути этого прогона.

    Врач мог нажать по ошибке или ещё не доразметить — ждать час, чтобы
    потом отменять уже начавшуюся обработку, значит заставлять его
    торопиться там, где спешка не нужна.
    """
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Запуск не найден")

    # Флаг лежит на занимающем путь прогоне, а не на этом — снимаем там же,
    # где ставили.
    active_on_path = get_active_run_by_output_path(db, run.output_path)
    target = active_on_path or run
    cancelled = clear_queued_requeue(db, target.run_id)
    if cancelled:
        logger.info("Requeue снят с очереди на %s", run.output_path)
    return {"cancelled": cancelled}


@app.get("/api/pipeline/status/{run_id}", response_model=PipelineStatusResponse)
async def get_pipeline_status(
    run_id: str,
    db: Session = Depends(get_db)
):
    """
    Получить текущий статус выполнения pipeline
    
    Args:
        run_id: ID запуска
        db: Сессия БД
        
    Returns:
        Текущий статус и прогресс выполнения
    """
    # Получаем информацию о запуске
    run = get_pipeline_run(db, run_id)
    
    if not run:
        raise HTTPException(status_code=404, detail="Запуск не найден")
    
    # Получаем информацию об этапах
    stage_executions = get_stage_executions(db, run_id)
    
    # Если pipeline запущен, обновляем прогресс из логов
    if run.status == "running":
        log_path = pipeline_manager.get_log_file(run.output_path)
        if log_path:
            progress_info = pipeline_manager.parse_log_for_progress(log_path)
            
            # Обновляем current_stage
            if progress_info['current_stage'] > 0:
                update_pipeline_run(
                    db,
                    run_id,
                    current_stage=progress_info['current_stage'],
                    overall_progress=progress_info['overall_progress']
                )
                run.current_stage = progress_info['current_stage']
                run.overall_progress = progress_info['overall_progress']
    
    # Семь строк в базе остаются. В ответе — только этапы, которые этот
    # тип поражения действительно запускает. Номера глобальные: 06 это 5.
    applicable = set(applicable_stage_numbers(getattr(run, "lesion_type", None)))
    stages = [
        StageProgress(
            stage_number=stage.stage_number,
            stage_name=stage.stage_name,
            status=stage.status,
            progress=stage.progress,
            started_at=stage.started_at,
            completed_at=stage.completed_at,
            error=stage.error_message
        )
        for stage in stage_executions
        if stage.stage_number in applicable
    ]
    
    return PipelineStatusResponse(
        run_id=run.run_id,
        status=PipelineStatus(run.status),
        current_stage=run.current_stage,
        overall_progress=run.overall_progress,
        stages=stages,
        created_at=run.created_at,
        completed_at=run.completed_at,
        error=run.error_message,
        lesion_type=getattr(run, "lesion_type", None),
        parent_run_id=getattr(run, "parent_run_id", None),
        classification=_read_classification(run.output_path),
    )


def _read_classification(output_path: Optional[str]):
    """Вердикт из файла прогона. Столбца нет: файл пишется этапом 06.

    Один файл — сам объект (так устроен ответ для одной сессии). Несколько
    сессий — список в порядке пути, чтобы история не теряла второй снимок.
    """
    if not output_path:
        return None
    root = Path(output_path)
    if not root.is_dir():
        return None
    verdicts = []
    for path in sorted(root.rglob("*_classification.json")):
        try:
            verdicts.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    if not verdicts:
        return None
    if len(verdicts) == 1:
        return verdicts[0]
    return verdicts


def _delivery_status(run) -> Optional[KappaDeliveryStatus]:
    """Delivery state for the history list. None means this run never
    intended to upload (CLI, no Kappa session), which the UI shows as a dash
    rather than as a problem."""
    if getattr(run, "kappa_upload_status", None) in (None, "", "not_applicable"):
        return None
    detail = get_kappa_delivery(run)

    def _expert_masks(session_key: str) -> int:
        """How many expert masks this session has. They survive a
        replacement, but they were drawn on the superseded data, so the
        operator is told before confirming."""
        dataset_id = getattr(run, "kappa_dataset_id", None)
        if not dataset_id or not session_key:
            return 0
        try:
            from mask_service import get_mask_history
            records = find_by_bids_id(session_key, {dataset_id}) or []
            entity_id = next((r.get("kappa_entity_id") for r in records
                              if r.get("kappa_entity_id")), None)
            if not entity_id:
                return 0
            return sum(1 for v in get_mask_history(entity_id)
                       if v.get("source") == "expert")
        except Exception as e:  # noqa: BLE001
            # Счётчик — украшение подтверждения. История запусков не должна
            # падать из-за того, что его не удалось посчитать.
            logger.warning("Не удалось посчитать экспертные маски %s: %s",
                           session_key, e)
            return 0

    return KappaDeliveryStatus(
        status=run.kappa_upload_status,
        delivered=detail.get("delivered", 0),
        total=detail.get("total", 0),
        blocked=[
            KappaBlockedSession(
                session=b.get("session"),
                reason=b.get("reason", "name_clash"),
                message=b.get("message", ""),
                # Только для вытесняющих: иначе каждая страница истории
                # платила бы двумя запросами за строку.
                expert_masks=(
                    _expert_masks(b.get("session") or "")
                    if b.get("reason") == "supersedes_kappa" else 0
                ),
            )
            for b in (detail.get("blocked") or [])
        ],
        not_processed=[
            KappaNotProcessedSession(
                session=s.get("session"),
                message=s.get("message", ""),
            )
            for s in (detail.get("not_processed") or [])
        ],
        next_attempt_at=run.kappa_upload_next_attempt,
        reason=detail.get("reason"),
    )


@app.get("/api/pipeline/history", response_model=PipelineHistoryResponse)
async def get_history(
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db)
):
    """
    Получить историю запусков pipeline
    
    Args:
        limit: Количество записей
        offset: Смещение
        db: Сессия БД
        
    Returns:
        Список запусков с пагинацией
    """
    runs, total = get_pipeline_history(db, limit, offset)
    
    history_items = [
        PipelineRunHistoryItem(
            run_id=run.run_id,
            input_path=run.input_path,
            output_path=run.output_path,
            status=PipelineStatus(run.status),
            current_stage=run.current_stage if run.current_stage is not None else 0,
            quality_score=run.quality_score,
            quality_category=run.quality_category,
            created_at=run.created_at,
            started_at=run.started_at,
            completed_at=run.completed_at,
            duration_seconds=(
                int((run.completed_at - run.started_at).total_seconds())
                if run.completed_at and run.started_at else None
            ),
            lesion_type=getattr(run, 'lesion_type', None) or 'glioblastoma',
            kappa_upload=_delivery_status(run),
            classification=_read_classification(run.output_path),
        )
        for run in runs
    ]
    
    return PipelineHistoryResponse(
        total=total,
        runs=history_items
    )


@app.get("/api/stage-statistics/{run_id}", response_model=StageStatisticsResponse)
async def get_stage_statistics_endpoint(
    run_id: str,
    db: Session = Depends(get_db)
):
    """Сколько сессий вошло в каждый этап и сколько вышло полными.

    ПМИ, таблица 5: сверка состава и количества на выходе этапа с тем, что
    было на входе. Числа не считаются заново — их уже посчитал
    InputOutputValidator внутри каждого этапа.

    Этап, у которого отчёта нет (07 и 08 его не пишут, либо очередь до
    этапа не дошла), в ответе отсутствует: ноль прочитался бы как «всё
    потеряно».
    """
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    stats = pipeline_manager.get_stage_statistics(run.output_path)

    try:
        from utils.config_loader import load_lesion_type_config
        required = load_lesion_type_config(
            run.lesion_type or 'glioblastoma')['required_modalities']
    except Exception:  # noqa: BLE001 — без канона считаем по умолчанию ГБМ
        required = ['t1', 't1c', 't2', 't2fl']

    stages = []
    previous_complete = None
    for number in range(1, 8):
        payload = stats.get(number)
        if payload:
            stages.append({"stage_number": number, "live": False, **payload})
            previous_complete = payload["complete_sessions"]
            continue

        # Отчёта нет: этап ещё идёт, либо это 07/08, которые его не пишут.
        live = pipeline_manager.count_live_sessions(
            run.output_path, number, required_modalities=required)
        if not live or (live["seen_sessions"] == 0
                        and number != (run.current_stage or 0)):
            continue
        stages.append({
            "stage_number": number,
            "stage": f"этап {number}",
            "live": True,
            "complete_sessions": live["complete_sessions"],
            "total_sessions": previous_complete or live["seen_sessions"],
            # Просто разница. Потерей она становится только у завершённого
            # этапа, и решает это тот, кто знает его статус, — интерфейс.
            "lost_sessions": max(
                0, (previous_complete or live["seen_sessions"])
                - live["complete_sessions"]),
        })

    return StageStatisticsResponse(stages=stages)

@app.get("/api/deidentification/{run_id}", response_model=DeidentificationResponse)
async def get_deidentification_endpoint(
    run_id: str,
    sample: bool = False,
    with_source: bool = True,
    db: Session = Depends(get_db)
):
    """Проверка деперсонализации сформированного исследования (ПМИ, таблица 3).

    Сканирует дерево заново, а не читает отчёт этапа: отчёт, написанный тем
    же кодом, который снимал теги, — это утверждение, а проверка должна быть
    измерением. Список тегов у сканера свой, по DICOM PS3.15, а не из
    configs/dicom_tags.yaml — иначе забытый в конфиге тег был бы невидим и
    для анонимизатора, и для проверки.

    with_source=true добавляет колонку «в исходных данных» для сравнения:
    исходник просматривается выборочно, по одному файлу на серию.
    """
    from utils.deidentification import sample_per_directory, scan_files, scan_tree
    from utils.dicom_file_ops import find_dicom_files

    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    bids_dir = Path(run.output_path) / "bids_organized"
    report = scan_tree(bids_dir, limit_per_dir=1 if sample else None)

    source_files_checked = None
    if with_source and run.input_path:
        source_root = Path(run.input_path)
        if source_root.is_dir():
            source_report = scan_files(
                sample_per_directory(find_dicom_files(source_root)),
                root=source_root,
            )
            source_files_checked = source_report["files_checked"]
            source_by_name = {t["name"]: t["with_value"]
                              for t in source_report["tags"]}
            for tag in report["tags"]:
                tag["source_with_value"] = source_by_name.get(tag["name"])

    return DeidentificationResponse(
        source_files_checked=source_files_checked, **report)

@app.get("/api/validation-errors/{run_id}", response_model=ValidationErrorsResponse)
async def get_validation_errors_endpoint(
    run_id: str,
    db: Session = Depends(get_db)
):
    """Входные файлы, отклонённые как некорректные (ПМИ, таблица 19).

    404 — отчёта нет: этап 01 ещё не дошёл до конца либо прогон старше
    самой проверки. Пустой список при 200 означает, что проверка прошла и
    отклонять было нечего.
    """
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    report = pipeline_manager.get_validation_errors(run.output_path)
    if report is None:
        raise HTTPException(status_code=404, detail="Validation report not found")

    return ValidationErrorsResponse(
        total_rejected=report.get("total_rejected", 0),
        rejected_files=report.get("rejected_files", []),
        timestamp=report.get("timestamp"),
    )

@app.get("/api/quality-report/{run_id}", response_model=QualityReportListResponse)
async def get_quality_report_endpoint(
    run_id: str,
    db: Session = Depends(get_db)
):
    """Получить отчёты о качестве для всех обработанных файлов"""
    logger.info(f"Запрос отчётов о качестве для run_id: {run_id}")
    
    # Получаем run из БД
    run = get_pipeline_run(db, run_id)
    
    if not run:
        logger.error(f"Run не найден: {run_id}")
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    
    logger.info(f"Output path: {run.output_path}, Current stage: {run.current_stage}")
    
    # Проверяем что 3-й этап завершён
    if run.current_stage < 3:
        logger.warning(f"Этап 3 ещё не завершён для run_id: {run_id}")
        raise HTTPException(
            status_code=400, 
            detail="Quality assessment stage not yet completed"
        )
    
    # Получаем отчёты (список)
    reports = pipeline_manager.get_quality_report(run.output_path)
    
    if not reports:
        logger.error(f"Отчёты не найдены для run_id: {run_id}")
        raise HTTPException(status_code=404, detail="Quality reports not found")
    
    logger.info(f"Найдено {len(reports)} отчётов для run_id: {run_id}")
    
    return QualityReportListResponse(
        total=len(reports),
        reports=reports
    )

@app.websocket("/ws/pipeline/{run_id}")
async def websocket_endpoint(websocket: WebSocket, run_id: str):
    """
    WebSocket endpoint для real-time обновлений прогресса pipeline
    
    Args:
        websocket: WebSocket соединение
        run_id: ID запуска pipeline
    """
    await ws_manager.connect(run_id, websocket)
    
    try:
        # Отправляем приветственное сообщение
        await websocket.send_json({
            "type": "connected",
            "run_id": run_id,
            "message": "Подключено к мониторингу pipeline"
        })
        
        # Держим соединение открытым
        while True:
            # Ждём сообщения от клиента (ping для keep-alive)
            data = await websocket.receive_text()
            
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    
    except WebSocketDisconnect:
        logger.info(f"WebSocket отключён для run_id: {run_id}")
    
    except Exception as e:
        logger.error(f"Ошибка WebSocket для run_id {run_id}: {e}")
    
    finally:
        ws_manager.disconnect(run_id, websocket)

@app.get("/api/nifti/{run_id}/{file_type}/{filename}")
async def get_nifti_file(
    run_id: str,
    file_type: str,  # "preprocessed" или "segmentation"
    filename: str,
    db: Session = Depends(get_db)
):
    """
    Получить NIfTI файл для визуализации
    
    Args:
        run_id: ID запуска pipeline
        file_type: Тип файла (preprocessed/segmentation)
        filename: Имя файла
    """
    logger.info(f"Запрос NIfTI файла: {file_type}/{filename} для run_id: {run_id}")
    
    # Получаем run из БД
    run = get_pipeline_run(db, run_id)
    
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    
    # Проверяем что 5-й этап завершён
    if run.current_stage < 5:
        raise HTTPException(
            status_code=400,
            detail="Segmentation stage not yet completed"
        )
    
    if file_type not in ["preprocessed", "segmentation", "nifti"]:
        raise HTTPException(status_code=400, detail="Invalid file_type. Must be 'preprocessed', 'segmentation', or 'nifti'")
    
    # Формируем путь к файлу
    base_dir = Path(run.output_path) / file_type
    
    # Рекурсивный поиск файла
    file_path = None
    for root, dirs, files in os.walk(base_dir):
        if filename in files:
            file_path = Path(root) / filename
            break
    
    if not file_path or not file_path.exists():
        logger.error(f"Файл не найден: {filename} в {base_dir}")
        raise HTTPException(status_code=404, detail="NIfTI file not found")
    
    logger.info(f"Отдаём файл: {file_path}")
    
    return FileResponse(
        path=str(file_path),
        media_type="application/gzip",
        filename=filename
    )

@app.get("/api/nifti-files/{run_id}", response_model=NIfTIFilesResponse)
async def get_nifti_files_list(
    run_id: str,
    db: Session = Depends(get_db)
):
    """
    Получить список доступных NIfTI файлов для визуализации
    
    Args:
        run_id: ID запуска pipeline
    """
    logger.info(f"Запрос списка NIfTI файлов для run_id: {run_id}")
    
    # Получаем run из БД
    run = get_pipeline_run(db, run_id)
    
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    
    # Проверяем что 5-й этап завершён
    if run.current_stage < 5:
        raise HTTPException(
            status_code=400,
            detail="Segmentation stage not yet completed"
        )
    
    # Ищем файлы в preprocessed и segmentation директориях
    output_base = Path(run.output_path)
    preprocessed_dir = output_base / "preprocessed"
    segmentation_dir = output_base / "segmentation"
    nifti_dir = output_base / "nifti"
    
    # A radiograph has no preprocessed volume and no mask. The viewer lists
    # the NIfTI from stage 03 and leaves the mask fields empty.
    if getattr(run, "lesion_type", None) == "tuberculosis":
        if not nifti_dir.is_dir():
            raise HTTPException(status_code=404, detail="NIfTI directory not found")
        radiographs = []
        for image_path in sorted(nifti_dir.rglob("*_cxr.nii.gz")):
            stem = image_path.name.replace(".nii.gz", "")
            parts = stem.split("_")
            radiographs.append(NIfTIFile(
                filename=image_path.name,
                mask_filename="",
                patient_id=parts[0],
                session_id=parts[1] if len(parts) > 1 else "ses-001",
                modality="CXR",
                image_url=f"/api/nifti/{run_id}/nifti/{image_path.name}",
                mask_url="",
            ))
        return NIfTIFilesResponse(total=len(radiographs), files=radiographs)

    if not preprocessed_dir.exists():
        raise HTTPException(status_code=404, detail="Preprocessed directory not found")
    
    if not segmentation_dir.exists():
        raise HTTPException(status_code=404, detail="Segmentation directory not found")
    
    nifti_files = []
    
    # Сначала находим все preprocessed файлы
    preprocessed_files = {}
    for nifti_path in preprocessed_dir.rglob("*.nii.gz"):
        filename = nifti_path.name
        
        # Создаём ключ без расширения для сопоставления с маской
        base_name = filename.replace(".nii.gz", "")
        preprocessed_files[base_name] = filename
    
    logger.info(f"Найдено {len(preprocessed_files)} preprocessed файлов")
    
    # Теперь находим сегментационные маски и сопоставляем с preprocessed
    for mask_path in segmentation_dir.rglob("*_segmask.nii.gz"):
        mask_filename = mask_path.name
        
        # Извлекаем base name без _segmask
        base_name = mask_filename.replace("_segmask.nii.gz", "")
        parts = base_name.split("_")
        
        try:
            patient_id = parts[0]  # sub-001
            session_id = parts[1] if len(parts) > 1 else "ses-001"
            
            # Формируем префикс пациент+сессия
            prefix = f"{patient_id}_{session_id}_"
            lobar_report = None
            report_name = f"{base_name}_lobar_report.json"
            # Stage 08 stores reports under anat/<lesion_type>; older runs
            # may have them directly under anat.
            for report_path in sorted((segmentation_dir / patient_id / session_id).rglob(report_name)):
                try:
                    report_data = json.loads(report_path.read_text(encoding="utf-8"))
                    if isinstance(report_data.get("lobes"), dict):
                        lobar_report = _lobar_hover_report(run, mask_path, report_data)
                        break
                except (OSError, ValueError, AttributeError) as exc:
                    logger.warning("Cannot read lobar report %s: %s", report_path.name, exc)
            
            # Ищем ВСЕ preprocessed файлы с этим префиксом
            for prep_base, prep_filename in preprocessed_files.items():
                if prep_base.startswith(prefix):
                    prep_parts = prep_base.split("_")
                    modality = prep_parts[2] if len(prep_parts) > 2 else "unknown"
                    
                    # Ищем нативные файлы
                    native_image_url = None
                    native_mask_url = None
                    
                    # Нативное изображение в nifti/
                    native_image_name = f"{patient_id}_{session_id}_{modality}.nii.gz"
                    native_image_path = nifti_dir / patient_id / session_id / "anat" / native_image_name
                    if native_image_path.exists():
                        native_image_url = f"/api/nifti/{run_id}/nifti/{native_image_name}"
                    
                    # Нативная маска в segmentation/
                    native_mask_name = f"{base_name}_segmask_native_{modality}.nii.gz"
                    for native_mask_path in segmentation_dir.rglob(native_mask_name):
                        native_mask_url = f"/api/nifti/{run_id}/segmentation/{native_mask_name}"
                        break
                    
                    # Resolve labeled mask (MS: one label per lesion instance)
                    labels_name = mask_filename.replace("_segmask.nii.gz", "_segmask_labels.nii.gz")
                    mask_labels_url = None
                    for labels_path in segmentation_dir.rglob(labels_name):
                        mask_labels_url = f"/api/nifti/{run_id}/segmentation/{labels_name}"
                        break

                    # Resolve per-lesion volume map from the lesion stats JSON
                    volumes_by_label = None
                    stats_name = f"{base_name}_lesion_stats_report.json"
                    for stats_p in segmentation_dir.rglob(stats_name):
                        try:
                            with open(stats_p, "r", encoding="utf-8") as sf:
                                volumes_by_label = json.load(sf).get("lesion_volumes_by_label")
                        except Exception:
                            volumes_by_label = None
                        break

                    nifti_files.append(NIfTIFile(
                        filename=prep_filename,
                        mask_filename=mask_filename,
                        patient_id=patient_id,
                        session_id=session_id,
                        modality=modality.upper(),
                        image_url=f"/api/nifti/{run_id}/preprocessed/{prep_filename}",
                        mask_url=f"/api/nifti/{run_id}/segmentation/{mask_filename}",
                        native_image_url=native_image_url,
                        native_mask_url=native_mask_url,
                        mask_labels_url=mask_labels_url,
                        lesion_volumes_by_label=volumes_by_label,
                        lobar_report=lobar_report,
                    ))
                    
                    logger.info(f"Добавлен файл: {prep_filename} с маской {mask_filename}"
                               f"{' (+native)' if native_mask_url else ''}")
        
        except Exception as e:
            logger.warning(f"Не удалось распарсить имя файла {mask_filename}: {e}")
            continue
    
    logger.info(f"Итого подготовлено {len(nifti_files)} пар файлов для визуализации")
    
    return NIfTIFilesResponse(
        total=len(nifti_files),
        files=nifti_files
    )

@app.get("/api/volume-reports/{run_id}", response_model=VolumeReportListResponse)
async def get_volume_reports(
    run_id: str,
    db: Session = Depends(get_db)
):
    """
    Получить отчёты об объёмах опухоли
    """
    logger.info(f"Запрос отчётов об объёмах для run_id: {run_id}")
    
    run = get_pipeline_run(db, run_id)
    
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    
    if run.current_stage < 5:
        raise HTTPException(
            status_code=400,
            detail="Segmentation stage not yet completed"
        )
    
    reports = pipeline_manager.get_volume_reports(run.output_path)
    
    if not reports:
        raise HTTPException(status_code=404, detail="Volume reports not found")
    
    logger.info(f"Найдено {len(reports)} отчётов об объёмах для run_id: {run_id}")
    
    return VolumeReportListResponse(
        total=len(reports),
        reports=reports
    )

@app.get("/api/lobar-reports/{run_id}", response_model=LobarReportListResponse)
async def get_lobar_reports(
    run_id: str,
    db: Session = Depends(get_db)
):
    """
    Получить отчёты о лобарной локализации поражений
    """
    logger.info(f"Запрос лобарных отчётов для run_id: {run_id}")
    
    run = get_pipeline_run(db, run_id)
    
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    
    if run.current_stage < 7:
        raise HTTPException(
            status_code=400,
            detail="Lobar localization stage not yet completed"
        )
    
    reports = pipeline_manager.get_lobar_reports(run.output_path)
    
    if not reports:
        raise HTTPException(status_code=404, detail="Lobar reports not found")
    
    logger.info(f"Найдено {len(reports)} лобарных отчётов для run_id: {run_id}")
    
    return LobarReportListResponse(
        total=len(reports),
        reports=reports
    )

#: Расчёт MGMT ведётся только для глиобластомы и только по BIDS-именам.
MGMT_PATIENT_ID = re.compile(r"^sub-\d+$")
MGMT_SESSION_ID = re.compile(r"^ses-\d+$")


def _mgmt_run_or_404(run_id: str, db: Session):
    """Прогон, для которого MGMT вообще имеет смысл."""
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    if run.lesion_type != "glioblastoma":
        raise HTTPException(status_code=404, detail="MGMT reports are only available for glioblastoma")
    return run


@app.get("/api/mgmt-report/{run_id}", response_model=MgmtReportListResponse,
         responses={202: {"model": MgmtReportListResponse, "description": "MGMT inference in progress"}})
async def get_mgmt_report(run_id: str, response: Response, db: Session = Depends(get_db)):
    """Research-only MGMT results per session, plus whatever is running right now.

    An empty answer is a normal state, not an error: since 18.12.2026 nothing
    computes MGMT until the doctor asks for it.
    """
    run = _mgmt_run_or_404(run_id, db)
    layout = pipeline_manager.get_mgmt_layout(run.output_path, run_id)
    reports = pipeline_manager.get_mgmt_reports(run.output_path, layout)
    jobs = mgmt_jobs.states(run_id)
    if any(job.state == "running" for job in jobs.values()):
        response.status_code = 202  # The open report polls until the job settles.
    return MgmtReportListResponse(total=len(reports), reports=reports, jobs=jobs)


@app.post("/api/mgmt-report/{run_id}/{patient_id}/{session_id}", response_model=MgmtRunResponse,
          responses={202: {"model": MgmtRunResponse, "description": "Inference started"}})
async def run_mgmt_report(run_id: str, patient_id: str, session_id: str, response: Response,
                          db: Session = Depends(get_db)):
    """Start research-only MGMT inference for one session, on the doctor's request.

    Scoped to a single session on purpose: the answer belongs to the image the
    doctor is looking at, and the model costs minutes per session.
    """
    run = _mgmt_run_or_404(run_id, db)
    if not (MGMT_PATIENT_ID.match(patient_id) and MGMT_SESSION_ID.match(session_id)):
        raise HTTPException(status_code=404, detail="Session not found")
    layout = pipeline_manager.get_mgmt_layout(run.output_path, run_id)
    for report in pipeline_manager.get_mgmt_reports(run.output_path, layout):
        if (report.patient_id, report.session_id) == (patient_id, session_id):
            return MgmtRunResponse(state="done", report=report)

    root = Path(run.output_path)
    mgmt_jobs.start(run_id, patient_id, session_id, lambda: run_mgmt_sessions(
        root / layout["stage_05_data"], root / layout["stage_06"],
        only_case=f"{patient_id}_{session_id}", skip_existing=True, strict=True,
    ))
    logger.info("MGMT запрошен для %s / %s", run_id, mgmt_session_key(patient_id, session_id))
    response.status_code = 202
    return MgmtRunResponse(state="running")


@app.get("/api/mcdonald-reports/{run_id}", response_model=McDonaldReportListResponse)
async def get_mcdonald_reports(
    run_id: str,
    db: Session = Depends(get_db)
):
    """
    Получить отчёты о McDonald-классификации очагов МС (зональная локализация)
    """
    logger.info(f"Запрос McDonald-отчётов для run_id: {run_id}")

    run = get_pipeline_run(db, run_id)

    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    if run.current_stage < 7:
        raise HTTPException(
            status_code=400,
            detail="Anatomical analysis stage not yet completed"
        )

    reports = pipeline_manager.get_mcdonald_reports(run.output_path)

    if not reports:
        raise HTTPException(status_code=404, detail="McDonald reports not found (MS only)")

    logger.info(f"Найдено {len(reports)} McDonald-отчётов для run_id: {run_id}")

    return McDonaldReportListResponse(
        total=len(reports),
        reports=reports
    )

@app.get("/api/incomplete-patients/{run_id}", response_model=IncompletePatientsResponse)
async def get_incomplete_patients(
    run_id: str,
    scope: str = "review",
    db: Session = Depends(get_db)
):
    """Сессии прогона с присвоенными модальностями по каждой серии.

    scope="review" — только требующие внимания врача (как было).
    scope="all" — все сессии прогона: ПМИ, таблица 4, шаг 3 требует видеть
    присвоенный тип последовательности по КАЖДОЙ серии, а не только у
    проблемных пациентов. Просмотр побочных эффектов не имеет.
    """
    logger.info(f"Запрос неполных пациентов для run_id: {run_id}")

    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    sessions = pipeline_manager.get_incomplete_patients(
        run.output_path, lesion_type=run.lesion_type or 'glioblastoma',
        current_run_id=run_id, scope=scope,
    )

    # Флаг лежит на прогоне, занимающем путь, — там же его и спрашиваем.
    active_on_path = get_active_run_by_output_path(db, run.output_path)
    queued = bool(
        active_on_path is not None
        and getattr(active_on_path, "queued_requeue_at", None) is not None
    )

    return IncompletePatientsResponse(
        total=len(sessions),
        sessions=sessions,
        queued_requeue=queued,
        path_busy=active_on_path is not None,
    )

@app.post(
    "/api/incomplete-patients/{run_id}/{patient_id}/{session_id}/relabel",
    response_model=RelabelSeriesResponse,
)
async def relabel_series(
    run_id: str,
    patient_id: str,
    session_id: str,
    request: RelabelSeriesRequest,
    db: Session = Depends(get_db)
):
    """Вручную назначить модальность нераспознанной серии"""
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    try:
        result = pipeline_manager.relabel_series(
            output_path=run.output_path,
            patient_id=patient_id,
            session_id=session_id,
            original_path=request.original_path,
            modality=request.modality,
            lesion_type=run.lesion_type or 'glioblastoma',
        )
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))

    logger.info(f"Переразметка {patient_id}/{session_id}: {request.original_path} -> {request.modality}")
    return RelabelSeriesResponse(**result)

@app.put(
    "/api/incomplete-patients/{run_id}/{patient_id}/{session_id}/assignment",
    response_model=AssignmentResponse,
)
async def save_assignment(
    run_id: str,
    patient_id: str,
    session_id: str,
    request: AssignmentRequest,
    db: Session = Depends(get_db),
):
    """Сохранить набор модальностей сессии целиком."""
    from session_assignment import AssignmentError

    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    try:
        result = pipeline_manager.apply_assignment(
            output_path=run.output_path,
            patient_id=patient_id,
            session_id=session_id,
            assignments=request.assignments,
            lesion_type=getattr(run, "lesion_type", None) or "glioblastoma",
        )
    except AssignmentError as e:
        # Набор невозможен — это ошибка запроса, а не сбой сервиса. И текст
        # должен дойти до экрана: врачу нужно знать, что именно не так.
        raise HTTPException(status_code=400, detail=str(e))
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))

    logger.info(
        "Набор модальностей сохранён: %s/%s -> %s",
        patient_id, session_id, sorted(request.assignments),
    )

    # Переобработка даёт тот же study_hash (он считается от
    # PatientID:StudyInstanceUID, а не от изображений), поэтому загрузчик
    # сочтёт пациента дубликатом и сам ничего не перезапишет. Но заменить
    # данные в Kappa теперь можно — кнопкой после прогона, с подтверждением.
    # Поэтому это сообщение описывает следующий шаг, а не тупик: пугать
    # оператора тем, что у него под контролем, значит учить его не доверять
    # предупреждениям вообще.
    kappa_warning = None
    if result.get("needs_reprocess") and getattr(run, "kappa_dataset_id", None):
        import kappa_run_log

        session_key = f"{patient_id}_{session_id}"
        # Со скоупом по датасету: sub-NNN уникален только внутри датасета,
        # и неквалифицированный поиск выдал бы чужого пациента.
        records = find_by_bids_id(session_key, {run.kappa_dataset_id}) or []
        if any(r.get("kappa_entity_id") for r in records):
            kappa_warning = (
                "Этот пациент уже выгружен в Kappa. После переобработки "
                "сервис предложит заменить его там — кнопкой «Заменить в "
                "Kappa» в истории запусков."
            )
            kappa_run_log.append(
                run.output_path,
                f"Набор модальностей {session_key} изменён врачом; "
                f"после прогона потребуется подтвердить замену в Kappa",
            )

    return AssignmentResponse(**result, kappa_warning=kappa_warning)


@app.post(
    "/api/incomplete-patients/{run_id}/{patient_id}/{session_id}/discard",
    response_model=DiscardSessionResponse,
)
async def discard_session(
    run_id: str,
    patient_id: str,
    session_id: str,
    db: Session = Depends(get_db)
):
    """Пометить сессию как намеренно исключённую из очереди review"""
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    try:
        pipeline_manager.discard_session(run.output_path, patient_id, session_id)
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))

    logger.info(f"Сессия {patient_id}/{session_id} отброшена (run_id={run_id})")
    return DiscardSessionResponse(status="discarded")

@app.post(
    "/api/incomplete-patients/{run_id}/{patient_id}/merge",
    response_model=MergeSessionsResponse,
)
async def merge_sessions(
    run_id: str,
    patient_id: str,
    request: MergeSessionsRequest,
    db: Session = Depends(get_db)
):
    """Объединить сессию-донора с основной сессией пациента"""
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    try:
        result = pipeline_manager.merge_sessions(
            output_path=run.output_path,
            patient_id=patient_id,
            primary_session_id=request.primary_session_id,
            donor_session_id=request.donor_session_id,
            run_id=run_id,
        )
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))

    logger.info(
        f"Объединение {patient_id}: донор {request.donor_session_id} -> "
        f"основная {request.primary_session_id} (run_id={run_id})"
    )
    return MergeSessionsResponse(**result)

@app.get("/api/pipeline-runs/{run_id}/losses", response_model=PipelineLossesResponse)
async def get_pipeline_losses(
    run_id: str,
    db: Session = Depends(get_db)
):
    """Агрегированный отчёт о пациентах, потерянных на любом этапе пайплайна (KI-054)"""
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")

    losses = pipeline_manager.get_pipeline_losses(run.output_path)
    return PipelineLossesResponse(total=len(losses), losses=losses)

@app.get("/api/lesion-stats/{run_id}", response_model=LesionStatsListResponse)
async def get_lesion_stats(
    run_id: str,
    db: Session = Depends(get_db)
):
    """Статистика очагов МС (количество, объёмы) для run_id"""
    logger.info(f"Запрос lesion stats для run_id: {run_id}")
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    if run.current_stage < 7:
        raise HTTPException(status_code=400, detail="Lobar localization not yet completed")

    reports = pipeline_manager.get_lesion_stats_reports(run.output_path)
    if not reports:
        raise HTTPException(status_code=404, detail="Lesion stats not found (MS only)")

    return LesionStatsListResponse(
        total=len(reports),
        reports=[LesionStatsReport(**r) for r in reports]
    )


@app.get("/api/run/{run_id}/patient-map")
async def get_run_patient_map(run_id: str, db: Session = Depends(get_db)):
    """BIDS subject → original patient id for a run (clinical UI only).

    Lets the clinical report show the real patient behind "sub-001". Sourced
    from Stage 01's dataset_mapping.json, so it works without Kappa. The expert
    flow in Kappa stays anonymous and does not use this.
    """
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    return {"run_id": run_id, "patient_map": pipeline_manager.get_patient_map(run.output_path)}


def _resolve_longitudinal_records(
    patient_id: str, lesion_type: str, run_id: Optional[str], db: Session
) -> List[Dict[str, Any]]:
    """Every registry record for a patient, scoped to one Kappa account when
    `run_id` gives us one.

    A BIDS subject like "sub-001" is only unique WITHIN a dataset now (see
    docs/superpowers/specs/2026-09-21-bids-numbering-per-dataset-design.md),
    so without a dataset to search inside first, "sub-001" could resolve to
    the wrong person entirely. With no run_id (old links, or a caller with no
    run context) this keeps the previous unscoped behaviour.
    """
    # find_by_patient_id / find_by_bids_id / find_by_bids_subject are the
    # module-level names imported at the top of this file (not re-imported
    # here) — tests patch "app.find_by_patient_id" etc., which only takes
    # effect on names resolved from this module's globals at call time.
    from kappa_dataset_mapping import datasets_of_user, owner_of_dataset

    dataset_ids = None
    if run_id:
        run = get_pipeline_run(db, run_id)
        if run and run.kappa_dataset_id:
            owner = owner_of_dataset(run.kappa_dataset_id)
            dataset_ids = datasets_of_user(owner) if owner else {run.kappa_dataset_id}

    # The frontend passes the BIDS subject ("sub-001"). The registry stores
    # original_patient_id ("P000915") and a per-session bids_id ("sub-001_ses-002").
    # Resolve in order: original_patient_id → exact bids_id → bids subject prefix
    # (the last one is what actually matches "sub-001" → its ses-* records).
    all_records = find_by_patient_id(patient_id)
    if not all_records:
        all_records = find_by_bids_id(patient_id, dataset_ids)
    if not all_records:
        all_records = find_by_bids_subject(patient_id, dataset_ids)

    if dataset_ids is not None and all_records:
        # Found the real person within the given dataset(s) — now widen to
        # every session of theirs across the whole account (this is what
        # keeps a timeline whole when `current` moves, e.g. 158 -> 338), while
        # still excluding any other account's records even if a DICOM
        # PatientID happened to collide across accounts.
        original = all_records[0].get("original_patient_id")
        if original:
            widened = find_by_patient_id(original)
            all_records = [
                r for r in widened
                if r.get("kappa_dataset_id") in dataset_ids
                or r.get("kappa_dataset_id") is None
            ]

    return [r for r in all_records if r.get("lesion_type") == lesion_type]


def _sessions_with_runs(records, db):
    """Одна запись реестра на сессию — та, за которой есть локальные файлы.

    Реестр хранит ОДНУ СТРОКУ НА (исследование, датасет Kappa) — это KI-084, а
    не дубликаты. Один человек, обработанный в июле в датасет 158 и сегодня в
    338, имеет две строки на каждую сессию, и у пришедшей из Kappa
    `pipeline_run_id` пустой: локального прогона за ней нет, а значит нет и
    выходных файлов, по которым считается динамика.

    Прежняя дедупликация оставляла ПЕРВУЮ запись на `bids_id`, и ею
    оказывалась как раз безпрогонная: прогон не находился, сессия
    выбрасывалась. У пациента с тремя сессиями вкладка траекторий отвечала
    «нет масок», а попарная молча отдавала пустой список пар.

    Правило: на сессию берём запись, чей `pipeline_run_id` РАЗРЕШАЕТСЯ в
    существующий прогон; при нескольких таких — самую свежую (сессию могли
    пересчитать). Если ни одна не разрешается, возвращаем первую: решение
    «пропустить» принимает вызывающий, которому нужно знать о сессии, чтобы
    сказать «нет масок», а не делать вид, что сессии не было.

    Возвращает записи в порядке `scan_date`.
    """
    by_session = {}
    for record in records:
        bids_id = record.get("bids_id") or ""
        if not bids_id:
            continue
        by_session.setdefault(bids_id, []).append(record)

    chosen = []
    for bids_id, candidates in by_session.items():
        with_run = [
            r for r in candidates
            if r.get("pipeline_run_id")
            and get_pipeline_run(db, r.get("pipeline_run_id")) is not None
        ]
        if with_run:
            with_run.sort(key=lambda r: str(r.get("created_at") or ""))
            chosen.append(with_run[-1])
        else:
            chosen.append(candidates[0])

    chosen.sort(key=lambda r: (str(r.get("scan_date") or ""), r.get("bids_id") or ""))
    return chosen


# Clinical classes of a glioblastoma volume report (stage 06), in the order
# an operator reads them. `tumor_core` is CE+ plus CE−; edema is outside it.
_GBM_VOLUME_CLASSES = (
    ("tumor_core", "Суммарная опухоль (CE+ + CE−)"),
    ("ce_positive", "Контраст-позитивная (CE+)"),
    ("ce_negative", "Контраст-негативная (CE−)"),
    ("edema", "Перитуморальный отёк"),
)


def _gbm_volumes(report_data: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Volumes in cm³ per clinical class from one stage-06 volume report."""
    clinical = (report_data or {}).get("clinical") or {}
    volumes: Dict[str, float] = {}
    for key, _ in _GBM_VOLUME_CLASSES:
        block = clinical.get(key)
        if isinstance(block, dict) and block.get("volume_cm3") is not None:
            volumes[key] = float(block["volume_cm3"])
    if "tumor_core" not in volumes:
        # Reports written before the clinical block existed carry only this.
        total = (report_data or {}).get("total_tumor") or {}
        if total.get("volume_cm3") is not None:
            volumes["tumor_core"] = float(total["volume_cm3"])
    return volumes


def _longitudinal_points(
    patient_id: str, lesion_type: str, run_id: Optional[str], db: Session
) -> List[LongitudinalPoint]:
    """Сессии пациента как ряд точек, от ранней к поздней.

    Общий сбор для обоих эндпоинтов динамики. У РС мерой служит число и
    объём очагов из `*_lesion_stats_report.json`, у ГБМ — объёмы
    клинических классов из `*_volume_report.json`: очаг один, считать его
    штуками нечего. Матчинг в обоих случаях один и тот же — по ключу сессии.
    """
    records = _resolve_longitudinal_records(patient_id, lesion_type, run_id, db)

    if not records:
        raise HTTPException(status_code=404, detail="No sessions found for this patient/lesion_type")

    is_gbm = lesion_type == "glioblastoma"
    reports_of_run = (pipeline_manager.get_volume_reports if is_gbm
                      else pipeline_manager.get_lesion_stats_reports)

    # Each registry record is one session. A single run can hold several
    # sessions, so iterate every record (not unique run_ids) and cache each
    # run's stats to avoid re-reading. Match a stats entry to a record by the
    # full session key: stats files store patient_id="sub-001" + session_id
    # ="ses-002", whereas the registry bids_id is the combined "sub-001_ses-002".
    run_stats_cache: dict = {}
    all_stats = []
    for record in records:
        # Not `run_id`: that is the caller's dataset-scoping argument, and
        # overwriting it here would clobber it for the rest of the call.
        record_run_id = record.get("pipeline_run_id")
        if not record_run_id:
            continue
        if record_run_id not in run_stats_cache:
            run = get_pipeline_run(db, record_run_id)
            run_stats_cache[record_run_id] = (
                reports_of_run(run.output_path) or []
                if run and run.output_path else []
            )
        bids_id = record.get("bids_id", "")
        for s in run_stats_cache[record_run_id]:
            session_key = f"{s.get('patient_id')}_{s.get('session_id')}"
            if session_key == bids_id:
                all_stats.append({**s, "_scan_date": record.get("scan_date")})

    # Deduplicate by session_id, sort by scan_date
    seen_sessions: set = set()
    points = []
    for s in sorted(all_stats, key=lambda x: x.get("_scan_date") or ""):
        sid = s.get("session_id", "")
        if sid in seen_sessions:
            continue
        seen_sessions.add(sid)
        scan_date = str(s["_scan_date"]) if s.get("_scan_date") else None
        if is_gbm:
            volumes = _gbm_volumes(s.get("report_data"))
            points.append(LongitudinalPoint(
                session_id=sid,
                scan_date=scan_date,
                # Основная линия графика одна и та же для обоих типов.
                total_volume_cm3=volumes.get("tumor_core", 0.0),
                tumor_core_cm3=volumes.get("tumor_core"),
                ce_positive_cm3=volumes.get("ce_positive"),
                ce_negative_cm3=volumes.get("ce_negative"),
                edema_cm3=volumes.get("edema"),
            ))
        else:
            points.append(LongitudinalPoint(
                session_id=sid,
                scan_date=scan_date,
                total_volume_cm3=s.get("total_volume_cm3", 0.0),
                lesion_count=s.get("lesion_count"),
            ))

    if len(points) < 2:
        raise HTTPException(
            status_code=404,
            detail="Not enough sessions for longitudinal analysis (need >= 2)"
        )

    return points


@app.get("/api/longitudinal/{patient_id}", response_model=LongitudinalResponse)
async def get_longitudinal(
    patient_id: str,
    lesion_type: str = "multiple_sclerosis",
    run_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Лонгитюдный анализ: все сессии пациента по данному lesion_type.

    patient_id — original_patient_id (напр. "P000915").
    Матчинг: bids_id в registry == patient_id в stats файле (оба "sub-P000915").
    run_id (опционально) — даёт датасет запуска, чтобы "sub-001" резолвился
    внутри правильного аккаунта, а не по всей базе.
    """
    return LongitudinalResponse(
        patient_id=patient_id,
        lesion_type=lesion_type,
        points=_longitudinal_points(patient_id, lesion_type, run_id, db),
    )


@app.get("/api/longitudinal/{patient_id}/volume-diff",
         response_model=VolumeDiffResponse)
async def get_longitudinal_volume_diff(
    patient_id: str,
    lesion_type: str = "glioblastoma",
    run_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Количественная оценка динамики объёма поражения между сессиями.

    ПМИ, таблица 13. Для ГБМ очаг один, и изменение измеряется объёмом по
    клиническим классам, а не сопоставлением отдельных очагов, как у РС
    (тот путь — `/diff`). Направление задаётся знаком разницы: категории
    ответа на лечение требуют врачебных порогов, которых у нас нет.
    """
    points = _longitudinal_points(patient_id, lesion_type, run_id, db)

    pairs = []
    for earlier, later in zip(points, points[1:]):
        classes = []
        for key, name_ru in _GBM_VOLUME_CLASSES:
            before = getattr(earlier, f"{key}_cm3", None)
            after = getattr(later, f"{key}_cm3", None)
            if before is None and after is None:
                continue
            classes.append(_volume_delta(key, name_ru, before, after))

        if not classes:
            # Не ГБМ: классов в точках нет. Отдаём суммарный объём, чтобы
            # пара несла число, а не пустой список.
            classes.append(_volume_delta(
                "total", "Суммарный объём",
                earlier.total_volume_cm3, later.total_volume_cm3))

        pairs.append(VolumeDiffPair(
            from_session_id=earlier.session_id,
            to_session_id=later.session_id,
            from_scan_date=earlier.scan_date,
            to_scan_date=later.scan_date,
            classes=classes,
        ))

    return VolumeDiffResponse(
        patient_id=patient_id,
        lesion_type=lesion_type,
        pairs=pairs,
    )


def _volume_delta(key: str, name_ru: str,
                  before: Optional[float], after: Optional[float]) -> VolumeDeltaEntry:
    """One class's change between two sessions. A missing side counts as 0."""
    before = float(before or 0.0)
    after = float(after or 0.0)
    delta = round(after - before, 3)
    return VolumeDeltaEntry(
        name=key,
        name_ru=name_ru,
        from_cm3=before,
        to_cm3=after,
        delta_cm3=delta,
        # Нулевой исходный объём: процент не определён, но абсолютная
        # разница осмысленна и остаётся.
        delta_percent=round(delta / before * 100, 1) if before else None,
        direction=("growth" if delta > 0 else "reduction" if delta < 0 else "stable"),
    )


def _split_bids_id(bids_id: str) -> tuple:
    """'sub-001_ses-002' -> ('sub-001', 'ses-002')"""
    idx = bids_id.find("_ses-")
    if idx == -1:
        return bids_id, ""
    return bids_id[:idx], bids_id[idx + 1:]


@app.get("/api/longitudinal/{patient_id}/diff", response_model=LongitudinalDiffResponse)
async def get_longitudinal_diff(
    patient_id: str,
    lesion_type: str = "multiple_sclerosis",
    run_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Детекция новых/растущих/разрешившихся очагов между каждой парой соседних
    по времени сессий пациента (МС). Не использует ту же фильтрацию по
    pipeline_run_id, что get_longitudinal — резолвит output_path на лету.
    run_id (опционально) — см. _resolve_longitudinal_records().
    """
    records = _resolve_longitudinal_records(patient_id, lesion_type, run_id, db)
    if not records:
        raise HTTPException(status_code=404, detail="No sessions found for this patient/lesion_type")

    # Одна запись на сессию — та, за которой есть локальные файлы.
    # Прежняя дедупликация брала первую по bids_id, и у пациента, уже
    # заведённого в реестре из Kappa, ею оказывалась строка без прогона: пары
    # молча не считались вовсе (см. _sessions_with_runs).
    ordered = _sessions_with_runs(records, db)

    if len(ordered) < 2:
        raise HTTPException(status_code=404, detail="Not enough sessions for diff analysis (need >= 2)")

    import yaml
    config_path = Path(__file__).parent.parent / "configs" / "ms_longitudinal_config.yaml"
    with open(config_path, "r") as f:
        diff_config = yaml.safe_load(f)

    pairs = []
    for prev_record, curr_record in zip(ordered[:-1], ordered[1:]):
        prev_run = get_pipeline_run(db, prev_record.get("pipeline_run_id"))
        curr_run = get_pipeline_run(db, curr_record.get("pipeline_run_id"))
        if not prev_run or not curr_run:
            continue

        prev_subject, prev_session = _split_bids_id(prev_record.get("bids_id", ""))
        curr_subject, curr_session = _split_bids_id(curr_record.get("bids_id", ""))

        prev_label_path = pipeline_manager.get_segmask_label_path(prev_run.output_path, prev_subject, prev_session)
        curr_label_path = pipeline_manager.get_segmask_label_path(curr_run.output_path, curr_subject, curr_session)
        if not prev_label_path or not curr_label_path:
            logger.warning(
                f"Skipping diff {prev_session}->{curr_session} for {patient_id}: "
                f"missing labeled mask (prev={prev_label_path}, curr={curr_label_path})"
            )
            continue

        # Guardrail: the lesion diff is only meaningful if the two sessions are
        # co-registered. Assess brain overlap; if the sessions are misaligned
        # (e.g. partial-coverage scan or failed registration), the diff would be
        # noise, so flag the pair unreliable and skip the expensive computation.
        prev_ref = pipeline_manager.get_preprocessed_reference_path(prev_run.output_path, prev_subject, prev_session)
        curr_ref = pipeline_manager.get_preprocessed_reference_path(curr_run.output_path, curr_subject, curr_session)
        coreg = coregistration_dice(prev_ref, curr_ref) if (prev_ref and curr_ref) else None

        if coreg is not None and coreg < COREG_DICE_THRESHOLD:
            logger.warning(
                f"Diff {prev_session}->{curr_session} for {patient_id} flagged "
                f"unreliable: brain co-registration Dice={coreg:.3f} "
                f"< {COREG_DICE_THRESHOLD}"
            )
            pairs.append(LongitudinalDiffPair(
                from_session_id=prev_session, to_session_id=curr_session,
                new_count=0, growing_count=0, stable_count=0, resolved_count=0,
                lesions=[], reliable=False, coregistration_dice=round(coreg, 3),
            ))
            continue

        try:
            # Offload the CPU-bound mask comparison to a worker thread so it does
            # not block the event loop (loading full-res masks + numpy passes runs
            # for seconds), and cache the deterministic result so repeat report
            # opens are instant instead of recomputing every session pair.
            result = await asyncio.to_thread(
                cached_compare_labeled_masks,
                prev_label_path, curr_label_path, DIFF_CACHE_DIR,
                growth_threshold_relative=diff_config.get("growth_threshold_relative", 0.20),
                growth_threshold_absolute_cm3=diff_config.get("growth_threshold_absolute_cm3", 0.03),
                dilation_voxels=diff_config.get("dilation_voxels", 1),
            )
        except ValueError as e:
            logger.warning(f"Skipping diff {prev_session}->{curr_session} for {patient_id}: {e}")
            continue

        pairs.append(LongitudinalDiffPair(
            from_session_id=prev_session,
            to_session_id=curr_session,
            new_count=result["new_count"],
            growing_count=result["growing_count"],
            stable_count=result["stable_count"],
            resolved_count=result["resolved_count"],
            borderline_count=result.get("borderline_count", 0),
            lesions=[LesionDiffEntry(**l) for l in result["lesions"]],
            reliable=True,
            coregistration_dice=round(coreg, 3) if coreg is not None else None,
        ))

    return LongitudinalDiffResponse(patient_id=patient_id, pairs=pairs)


def load_tracking_config() -> dict:
    """Конфиг трекинга, читаемый НА КАЖДЫЙ ЗАПРОС.

    Не кэшируется намеренно: `enabled` — это откат, а `comparison_mode`
    закрывается решением врача, и оба должны срабатывать без перезапуска
    сервиса. `configs/` смонтирован в контейнер, поэтому правка файла
    действует сразу. Тот же приём, что у `configs/roles.yaml`.

    Нечитаемый или битый файл означает «функциональности нет»: вкладка
    исчезает, существующая попарная динамика продолжает работать.
    """
    import yaml

    path = Path(__file__).parent.parent / "configs" / "ms_tracking_config.yaml"
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        logger.warning(f"Конфиг трекинга недоступен ({exc}) — вкладка выключена")
        return {"enabled": False}
    return config if isinstance(config, dict) else {"enabled": False}


@app.get("/api/ms-tracking-config")
async def get_ms_tracking_config():
    """
    Состояние вкладки траекторий: сколько вкладок показывать.

    Интерфейс обязан знать это ДО запроса траекторий. Иначе
    `comparison_mode: false` не схлопывал вкладки, а лишь убирал подпись под
    таблицей — то есть оставлял врачу два расходящихся вывода БЕЗ объяснения,
    ровно ту анти-цель, ради которой режим и вводился. А `enabled: false`
    оставлял вкладку на месте с сообщением «нужно не меньше двух сессий»,
    которое про данные пациента неправда.

    Три состояния, каждое осмысленно:
        enabled=false                        — только «Между сессиями» (откат)
        enabled, comparison_mode=false       — только «Траектории очагов»
        enabled, comparison_mode=true        — обе вкладки и подпись
    """
    config = load_tracking_config()
    enabled = bool(config.get("enabled"))
    return {
        "enabled": enabled,
        "comparison_mode": enabled and bool(config.get("comparison_mode")),
    }


@app.get("/api/longitudinal/{patient_id}/tracks",
         response_model=LongitudinalTracksResponse)
async def get_longitudinal_tracks(
    patient_id: str,
    lesion_type: str = "multiple_sclerosis",
    run_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Сквозные траектории очагов РС по всей истории сессий пациента.

    Второй метод динамики рядом с `/diff`, который НЕ ЗАМЕНЯЕТСЯ и продолжает
    работать: алгоритм заимствован целиком (см. `lesion_tracks`). Два метода
    дают разные вердикты на одних снимках, и при `comparison_mode` расхождение
    считается и возвращается здесь же.

    run_id (опционально) — см. `_resolve_longitudinal_records()`.
    """
    from vendor.ms_lesion_tracking.lesion_tracking import MatchConfig

    config = load_tracking_config()
    if not config.get("enabled"):
        raise HTTPException(status_code=404, detail="Lesion tracking is disabled")

    records = _resolve_longitudinal_records(patient_id, lesion_type, run_id, db)
    if not records:
        raise HTTPException(
            status_code=404, detail="No sessions found for this patient/lesion_type")

    ordered = _sessions_with_runs(records, db)

    if len(ordered) < 2:
        raise HTTPException(
            status_code=404,
            detail="Not enough sessions for lesion tracking (need >= 2)")

    # Сессии с путями к картам меток Этапа 08.
    sessions = []
    for record in ordered:
        run = get_pipeline_run(db, record.get("pipeline_run_id"))
        if not run:
            continue
        subject, session = _split_bids_id(record.get("bids_id", ""))
        label_path = pipeline_manager.get_segmask_label_path(
            run.output_path, subject, session)
        if not label_path:
            logger.warning(
                f"Трекинг {patient_id}: у {session} нет размеченной маски — "
                f"сессия пропущена")
            continue
        sessions.append((session, label_path, run.output_path, subject))

    if len(sessions) < 2:
        raise HTTPException(
            status_code=404,
            detail="Not enough labeled masks for lesion tracking (need >= 2)")

    # Защита по со-регистрации, та же, что у попарного дифа. Продублирована
    # намеренно: без неё новая вкладка показывала бы цифры там, где старая
    # показывает предупреждение, то есть выдавала бы рассогласование сессий за
    # активность очагов.
    #
    # Забракованная пара РАЗРЕЗАЕТ историю, а не просто помечается: трек
    # утверждает тождество очага, и перешагнув такую пару, он утверждал бы его
    # через границу, где снимки заведомо не совмещены.
    unreliable_pairs = []
    segments = [[]]
    for index, (session, label_path, output_path, subject) in enumerate(sessions):
        if index > 0:
            prev_session, _, prev_output, prev_subject = sessions[index - 1]
            prev_ref = pipeline_manager.get_preprocessed_reference_path(
                prev_output, prev_subject, prev_session)
            curr_ref = pipeline_manager.get_preprocessed_reference_path(
                output_path, subject, session)
            coreg = (coregistration_dice(prev_ref, curr_ref)
                     if (prev_ref and curr_ref) else None)
            # None означает «оценить нечем» (нет файла), а не «плохо»: приняв
            # это за брак, мы разорвали бы историю всем, у кого нет
            # предобработанной опорной серии.
            if coreg is not None and coreg < COREG_DICE_THRESHOLD:
                logger.warning(
                    f"Трекинг {patient_id}: пара {prev_session}→{session} "
                    f"забракована, Dice={coreg:.3f} < {COREG_DICE_THRESHOLD}")
                unreliable_pairs.append(f"{prev_session}→{session}")
                segments.append([])
        segments[-1].append((session, label_path))

    # Разбор порогов — под тем же фейл-сейфом, что и чтение файла: опечатка в
    # ключе под `match:` или `min_lesion_volume_mm3: null` иначе вылетали
    # пятисоткой вместо обещанного «вкладки нет». Попарная динамика при этом
    # продолжает работать, а правка конфига подхватится без перезапуска.
    try:
        match_config = MatchConfig(**(config.get("match") or {}))
        min_volume = float(config.get("min_lesion_volume_mm3", 5.0))
    except (TypeError, ValueError) as exc:
        logger.warning(f"Конфиг трекинга не разбирается ({exc}) — вкладка выключена")
        raise HTTPException(
            status_code=404, detail="Lesion tracking config is invalid") from exc

    # Расчёт упирается в CPU (полноразмерные маски плюс попарные расстояния по
    # поверхностям), поэтому уводится в поток, чтобы не блокировать цикл
    # событий, и кэшируется — иначе каждое открытие отчёта считало бы заново.
    tracks = await asyncio.to_thread(
        cached_build_tracks, patient_id, segments, TRACKS_CACHE_DIR,
        config=match_config, min_lesion_volume_mm3=min_volume,
    )

    divergence = []
    if config.get("comparison_mode"):
        divergence = await asyncio.to_thread(
            _tracks_divergence, patient_id, sessions, unreliable_pairs, tracks,
            min_volume)

    return LongitudinalTracksResponse(
        patient_id=patient_id,
        sessions=tracks.get("sessions", []),
        tracks=[LesionTrack(
            track_id=track["track_id"],
            points=[LesionTrackPoint(**point) for point in track["points"]],
            needs_visual_check=track.get("needs_visual_check", False),
            overall_trend=track.get("overall_trend", "stable"),
        ) for track in tracks.get("tracks", [])],
        comparison_mode=bool(config.get("comparison_mode")),
        divergence=divergence,
        unreliable_pairs=unreliable_pairs,
    )


def _tracks_divergence(patient_id, sessions, unreliable_pairs, tracks,
                       min_lesion_volume_mm3=5.0):
    """Расхождение двух методов по каждой доверенной паре соседних сессий.

    Забракованные пары пропускаются: там попарный диф сам не считает, и
    сравнивать было бы не с чем.

    Порог очага передаётся в диф явно: иначе он брал бы зашитые 5.0, пока
    трекинг берёт значение из конфига, и счётчик расхождений сравнивал бы
    РАЗНЫЕ наборы очагов. Спецификация прямо допускает прогон с нулевым
    порогом «как в апстриме» — там расхождение раздулось бы на ровном месте.
    """
    diff_config_path = (Path(__file__).parent.parent / "configs"
                        / "ms_longitudinal_config.yaml")
    import yaml
    with open(diff_config_path, "r") as handle:
        diff_config = yaml.safe_load(handle)

    result = []
    for (prev_session, prev_path, _, _), (curr_session, curr_path, _, _) in zip(
            sessions[:-1], sessions[1:]):
        if f"{prev_session}→{curr_session}" in unreliable_pairs:
            continue
        try:
            diff = cached_compare_labeled_masks(
                prev_path, curr_path, DIFF_CACHE_DIR,
                growth_threshold_relative=diff_config.get(
                    "growth_threshold_relative", 0.20),
                growth_threshold_absolute_cm3=diff_config.get(
                    "growth_threshold_absolute_cm3", 0.03),
                dilation_voxels=diff_config.get("dilation_voxels", 1),
                min_lesion_volume_mm3=min_lesion_volume_mm3,
            )
        except ValueError as exc:
            logger.warning(
                f"Сравнение методов {prev_session}→{curr_session} для "
                f"{patient_id} пропущено: {exc}")
            continue

        compared = compare_verdicts(diff, tracks, prev_session, curr_session)
        result.append(MethodDivergence(
            from_session_id=prev_session,
            to_session_id=curr_session,
            conflict_count=compared["conflict_count"],
            new_category_count=compared["new_category_count"],
            conflicts=[MethodDivergenceEntry(**e) for e in compared["conflicts"]],
            new_categories=[MethodDivergenceEntry(**e)
                            for e in compared["new_categories"]],
        ))
    return result


def _lobar_config():
    """Конфиг лобарного атласа и путь к файлу соответствия.

    Неприятности конфига — это 404, а не 500: соседняя строка уже так и
    отвечает на отсутствующий файл соответствия, и расходиться им незачем.
    Конфиг лежит в гите и смонтирован, так что случай редкий, но ответ
    «сломался сервер» на «нет настройки» вводит в заблуждение.
    """
    root = settings.pipeline_root
    try:
        with (root / "configs/lobar_atlas_config.yaml").open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        mapping = root / config["mapping_file"]
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        logger.warning("Конфиг лобарного атласа недоступен: %s", exc)
        raise HTTPException(
            status_code=404, detail="Lobar atlas config is missing or invalid") from exc
    if not mapping.is_file():
        raise HTTPException(status_code=404, detail="Lobar mapping file not found")
    return config, mapping


def _lobar_atlas_paths(run):
    root = settings.pipeline_root
    config, mapping = _lobar_config()
    # Historical runs should use the template pinned when they were processed.
    preprocessing_id = getattr(run, "preprocessing_id", None)
    prep = get_version_config(preprocessing_id)
    if prep is None and preprocessing_id and getattr(run, "run_id", None):
        snapshot = preprocessing_snapshot_path(run.run_id)
        try:
            # A stop-time snapshot is useful only if it matches the run's start-time pin.
            if snapshot.is_file() and compute_preprocessing_id(snapshot) == preprocessing_id:
                prep = load_config_snapshot(str(snapshot))
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            logger.warning("Cannot verify preprocessing snapshot for run %s: %s", run.run_id, exc)
    template = (prep or {}).get("atlas", {}).get("name")
    if not template:
        raise HTTPException(
            status_code=404, detail="Не удалось подтвердить, какой шаблон использовался в этом запуске",
        )
    entry = config["templates"].get(template)
    if not entry:
        raise HTTPException(status_code=404, detail=f"No lobar atlas for template {template}")
    path = root / entry["file"]
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Lobar atlas file not found")
    return path, mapping


def _lobar_hover_report(run, mask_path, report):
    if report.get("atlas_grid_checked") is not True:
        try:
            atlas_path, _ = _lobar_atlas_paths(run)
            if not legacy_report_grid_is_compatible(atlas_path, mask_path):
                return None
        except Exception as exc:
            # A report compatibility check must never hide the scan or mask itself.
            logger.warning("Cannot verify lobar report grid for %s: %s", mask_path.name, exc)
            return None
    result = {"lobes": report["lobes"]}
    if report.get("lesion_basis") == "tumor_core":
        result["lesion_basis"] = "tumor_core"
    return result


def _lobar_run(db, run_id):
    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    return run


def _preprocessed_reference(run, filename=None, prefix=""):
    candidates = sorted((Path(run.output_path) / "preprocessed").rglob("*.nii.gz"))
    for path in candidates:
        if path.name.startswith(prefix) and (filename is None or path.name == filename):
            return path
    raise HTTPException(status_code=404, detail="No matching preprocessed files found")


def _lobar_nifti_response(labels, reference, filename):
    return Response(
        content=nifti_bytes(labels, reference.affine),
        media_type="application/gzip",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.get("/api/lobar-atlas/palette")
def get_lobar_palette():
    _, mapping = _lobar_config()
    return load_lobe_mapping(mapping)["palette"]


@app.get("/api/lobar-atlas/{run_id}")
def get_lobar_atlas(
    run_id: str,
    style: Literal["outline", "fill"] = "outline",
    filename: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Lobe labels on the requested atlas-space image grid."""
    import nibabel as nib

    run = _lobar_run(db, run_id)
    reference = nib.load(_preprocessed_reference(run, filename))
    atlas, mapping = _lobar_atlas_paths(run)
    labels = atlas_on_grid(atlas, mapping, reference, style)
    return _lobar_nifti_response(labels, reference, f"lobar_atlas_{style}.nii.gz")


@app.get("/api/lesion-by-lobe/{run_id}")
def get_lesion_by_lobe(
    run_id: str,
    subject_id: str,
    session_id: str,
    mask_filename: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Relabel the atlas-space mask, keeping lesions outside mapped regions."""
    import nibabel as nib
    import numpy as np

    run = _lobar_run(db, run_id)
    prefix = f"{subject_id}_{session_id}_"
    _preprocessed_reference(run, prefix=prefix)
    masks = (Path(run.output_path) / "segmentation").rglob("*_segmask.nii.gz")
    mask_path = next((
        path for path in sorted(masks) if path.name.startswith(prefix)
        and (mask_filename is None or mask_filename == path.name)
    ), None)
    if mask_path is None:
        raise HTTPException(status_code=404, detail="No atlas-space segmentation mask for this session")
    mask = nib.load(mask_path)
    atlas, mapping = _lobar_atlas_paths(run)
    lobes = atlas_on_grid(atlas, mapping, mask, "fill")
    labels = np.where(np.asarray(mask.dataobj) > 0,
                      np.where(lobes > 0, lobes, OUTSIDE_ATLAS_INDEX), 0).astype(np.uint8)
    return _lobar_nifti_response(labels, mask, "lesion_by_lobe.nii.gz")

# ============================================
# KAPPA CONFIG ENDPOINTS
# ============================================

from kappa_dataset_mapping import get_lesion_types
from kappa_auth import get_session


@app.get("/api/kappa/lesion-types")
async def get_lesion_types_endpoint(kappa_session_id: Optional[str] = None):
    """Типы поражений с dataset_id, привязанными к текущему пользователю Каппы."""
    user_id = None
    if kappa_session_id:
        session = get_session(kappa_session_id)
        if session:
            user_id = session["user_id"]
    return get_lesion_types(user_id)


@app.get("/api/segmentation/active-model")
async def get_active_segmentation_model(lesion_type: str = "glioblastoma"):
    """
    Какая модель сейчас активна в сегментационном сервисе и что означают
    её классы. Нужен визуализатору: подписи легенды зависят от модели
    (например, region-модель не разделяет некроз и неусиливающуюся часть,
    и обе попадают в один класс).

    Не влияет на пайплайн — только на отображение. Если сервис недоступен,
    возвращаем пустое описание, и фронт использует подписи по умолчанию.
    """
    import httpx
    import yaml as _yaml

    registry_path = Path(__file__).parent.parent / "configs" / "services.yaml"
    try:
        with open(registry_path, encoding="utf-8") as f:
            registry = (_yaml.safe_load(f) or {}).get("services", {})
        service = registry.get(lesion_type) or {}
        url = service.get("url")
        if not url:
            return {"available": False, "reason": f"no service for {lesion_type}"}

        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{url}/health")
        if not response.is_success:
            return {"available": False, "reason": f"service returned {response.status_code}"}

        health = response.json()
        return {
            "available": True,
            "service_id": health.get("service_id"),
            "status": health.get("status"),
            "active_model": health.get("active_model") or {},
        }
    except Exception as e:
        logger.warning("Не удалось получить активную модель для %s: %s", lesion_type, e)
        return {"available": False, "reason": str(e)}

# ============================================
# VALIDATION ENDPOINTS
# ============================================

from pydantic import BaseModel as PydanticBaseModel
from fastapi.responses import FileResponse
import tempfile
import zipfile


@app.get("/api/validation/download-package/{run_id}")
async def download_slicer_package(run_id: str, session_id: str):
    """
    Скачать zip-пакет для редактирования в 3D Slicer.
    Содержит: 4 preprocessed NIfTI + 4 native NIfTI + 1 маска + README.
    """
    from kappa_auth import get_session
    from patient_registry import find_by_run_id

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия не найдена")

    # Находим output_path через pipeline_runs
    from database import SessionLocal, get_pipeline_run
    db = SessionLocal()
    try:
        run = get_pipeline_run(db, run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Запуск не найден")
        output_path = Path(run.output_path)
    finally:
        db.close()

    # Находим entity info из реестра
    records = find_by_run_id(run_id)
    if not records:
        raise HTTPException(status_code=404, detail="Нет связанных сущностей")

    record = records[0]
    bids_id = record.get("bids_id", "unknown")
    sub, ses = bids_id.split("_", 1) if "_" in bids_id else (bids_id, "ses-001")

    # Собираем файлы
    preprocessed_dir = output_path / "preprocessed" / sub / ses / "anat"
    nifti_dir = output_path / "nifti" / sub / ses / "anat"
    segmentation_dir = output_path / "segmentation" / sub / ses / "anat"

    files_to_pack = []

    # Preprocessed NIfTI
    if preprocessed_dir.exists():
        for f in sorted(preprocessed_dir.glob("*.nii.gz")):
            files_to_pack.append(("preprocessed", f))

    # Native NIfTI
    if nifti_dir.exists():
        for f in sorted(nifti_dir.glob("*.nii.gz")):
            files_to_pack.append(("native", f))

    # Маска сегментации (основная, без native)
    if segmentation_dir.exists():
        for f in sorted(segmentation_dir.glob("*_segmask.nii.gz")):
            if "_native_" not in f.name:
                files_to_pack.append(("segmentation", f))

    if not files_to_pack:
        raise HTTPException(status_code=404, detail="Файлы не найдены")

    # README
    readme_text = f"""# Пакет для редактирования сегментации в 3D Slicer
# Пациент: {bids_id}
# Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Содержимое
- preprocessed/ — предобработанные NIfTI (4 модальности в пространстве атласа)
- native/ — оригинальные NIfTI (4 модальности в нативном пространстве)
- segmentation/ — маска сегментации от ИИ

## Инструкция по редактированию в 3D Slicer

1. Откройте 3D Slicer
2. File → Add Data → выберите ВСЕ файлы из этого архива
3. В выпадающем меню Volume выберите preprocessed модальность (например T1)
4. Перейдите в модуль Segment Editor (в верхнем меню или через поиск модулей)
5. Нажмите кнопку с иконкой стрелки вниз (Import Labelmap) рядом с "Add"
6. Выберите файл маски (*_segmask.nii.gz)
7. Маска загрузится с 4 сегментами:
   - Сегмент 1 (красный): NCR — Некротическое ядро
   - Сегмент 2 (зелёный): ED — Отёк
   - Сегмент 3 (жёлтый): NET — Неусиливающаяся опухоль
   - Сегмент 4 (синий): ET — Усиливающаяся опухоль

## Инструменты редактирования
- Paint (Кисть): рисовать области выбранного класса
- Erase (Ластик): стирать области
- Scissors (Ножницы): вырезать/оставить область
- Threshold: выделение по интенсивности
- Grow from Seeds: полуавтоматическая сегментация

## Сохранение результата
1. В Segment Editor нажмите кнопку экспорта (Export Labelmap)
2. File → Save → выберите формат NIfTI (.nii.gz)
3. Сохраните файл маски
4. Загрузите отредактированную маску через интерфейс сервиса
   (кнопка "Загрузить маску" в окне визуализации)
"""

    # Создаём zip
    tmp_dir = tempfile.mkdtemp()
    zip_name = f"slicer_package_{bids_id}.zip"
    zip_path = Path(tmp_dir) / zip_name

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", readme_text)
        for folder, fpath in files_to_pack:
            arcname = f"{folder}/{fpath.name}"
            zf.write(fpath, arcname)

    logger.info(
        "Slicer package created: %s (%d files, %.1f MB)",
        zip_name, len(files_to_pack), zip_path.stat().st_size / 1024 / 1024,
    )

    return FileResponse(
        path=str(zip_path),
        filename=zip_name,
        media_type="application/zip",
    )


# ============================================
# ЗАГРУЗКА ОТРЕДАКТИРОВАННОЙ МАСКИ
# ============================================

from fastapi import UploadFile, File, Form

@app.post("/api/validation/upload-mask")
async def upload_edited_mask(
    entity_id: str = Form(...),
    dataset_id: int = Form(...),
    session_id: str = Form(...),
    run_id: str = Form(""),
    file: UploadFile = File(...),
):
    """
    Загрузить отредактированную маску от эксперта.
    
    Шаги:
    1. Валидация сессии и файла
    2. Сохранение файла локально (в директорию ИИ-маски пациента)
    3. Загрузка в Каппу (получение kappa_file_id)
    4. Регистрация новой версии в mask_versions
    5. Возврат информации о новой версии
    """
    # ПМИ, таблица 18: ручное редактирование — право роли «врач-эксперт».
    require_expert(session_id)

    import shutil
    from kappa_auth import get_session
    from kappa_client import append_entity_file
    from mask_service import register_expert_mask, get_next_version, get_ai_mask_dir

    # 1. Валидация сессии
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    # Валидация файла
    if not file.filename or not file.filename.endswith((".nii.gz", ".nii")):
        raise HTTPException(
            status_code=400,
            detail="Файл должен быть в формате NIfTI (.nii.gz или .nii)",
        )

    # 2. Определяем путь для сохранения
    from slicer_workspace import entity_cache_dir

    cache_dir = entity_cache_dir(settings.slicer_cache_dir, entity_id)
    if cache_dir.is_dir():
        segmentation_dir = cache_dir
    else:
        ai_mask_dir = get_ai_mask_dir(entity_id)
        if not ai_mask_dir:
            # Fallback: берём из текущего run (для первого запуска)
            from database import SessionLocal as DBSessionLocal, get_pipeline_run
            from patient_registry import find_by_run_id
            db = DBSessionLocal()
            try:
                run = get_pipeline_run(db, run_id)
                if not run:
                    raise HTTPException(status_code=404, detail="Запуск не найден")
                output_path = Path(run.output_path)
            finally:
                db.close()

            records = find_by_run_id(run_id)
            if not records:
                raise HTTPException(status_code=404, detail="Нет связанных сущностей")
            record = records[0]
            bids_id = record.get("bids_id", "unknown")
            sub, ses = bids_id.split("_", 1) if "_" in bids_id else (bids_id, "ses-001")
            segmentation_dir = output_path / "segmentation" / sub / ses / "anat"
        else:
            segmentation_dir = Path(ai_mask_dir)

    segmentation_dir.mkdir(parents=True, exist_ok=True)

    # Определяем номер версии — БД, но не ниже чем уже лежащие *_segmask_vN в папке
    next_version = get_next_version(entity_id)
    import re as _re
    disk_next = 1
    for existing in segmentation_dir.glob("*_segmask_v*.nii.gz"):
        m = _re.search(r"_segmask_v(\d+)\.nii\.gz$", existing.name)
        if m:
            disk_next = max(disk_next, int(m.group(1)) + 1)
    next_version = max(next_version, disk_next)

    # Имя файла: берём базу из ИИ-маски или versioned cache files
    original_masks = list(segmentation_dir.glob("*_segmask.nii.gz"))
    if original_masks:
        base_name = original_masks[0].name.replace(".nii.gz", "")
    else:
        versioned = list(segmentation_dir.glob("*_segmask_v*.nii.gz"))
        if versioned:
            base_name = _re.sub(r"_v\d+\.nii\.gz$", "", versioned[0].name)
        else:
            from patient_registry import find_by_run_id
            records = find_by_run_id(run_id) if run_id else []
            if records:
                bids_id = records[0].get("bids_id", "unknown")
                sub, ses = bids_id.split("_", 1) if "_" in bids_id else (bids_id, "ses-001")
            base_name = f"{sub}_{ses}_segmask" if 'sub' in dir() else "segmask"

    versioned_name = f"{base_name}_v{next_version}.nii.gz"
    save_path = segmentation_dir / versioned_name

    # Сохраняем файл
    try:
        with open(save_path, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info("Expert mask saved: %s (%.1f MB)", save_path, len(content) / 1024 / 1024)
    except Exception as e:
        logger.error("Failed to save expert mask: %s", e)
        raise HTTPException(status_code=500, detail=f"Ошибка сохранения файла: {e}")

    # 3. Заливаем в Каппу (получаем kappa_file_id)
    kappa_file_id = None
    try:
        kappa_file_id = await append_entity_file(
            token=session["kappa_token"],
            user_id=session["user_id"],
            user_type_id=session["user_type_id"],
            dataset_id=dataset_id,
            entity_id=entity_id,
            file_path=save_path,
        )
    except Exception as kappa_err:
        logger.error("Kappa upload exception (non-fatal): %s", kappa_err)

    kappa_ok = kappa_file_id is not None and kappa_file_id != "uploaded_no_file_id"

    if not kappa_ok:
        logger.warning(
            "Mask saved locally but Kappa upload issue: entity=%s, file_id=%s",
            entity_id, kappa_file_id,
        )

    # 4. Регистрируем в mask_versions (с kappa_file_id)
    user_name = ""
    first_name = session.get("first_name") or ""
    last_name = session.get("last_name") or ""
    if first_name or last_name:
        user_name = f"{first_name} {last_name}".strip()

    mask_info = register_expert_mask(
        entity_id=entity_id,
        dataset_id=dataset_id,
        file_path=str(save_path),
        user_id=session["user_id"],
        user_name=user_name,
        kappa_file_id=kappa_file_id if kappa_ok else None,
    )

    # 5. Ответ
    return {
        "success": True,
        "mask_version": mask_info,
        "kappa_uploaded": kappa_ok,
        "file_name": versioned_name,
        "message": (
            f"Маска v{mask_info['version']} сохранена"
            + (" и загружена в Каппу" if kappa_ok else ", но загрузка в Каппу не удалась")
        ),
    }


# ============================================
# ПОЛУЧЕНИЕ ИСТОРИИ ВЕРСИЙ МАСОК
# ============================================

@app.get("/api/validation/mask-versions/{entity_id}")
async def get_mask_versions(entity_id: str, session_id: str):
    """Получить историю версий масок для сущности."""
    from kappa_auth import get_session
    from mask_service import get_mask_history, get_current_mask

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    history = get_mask_history(entity_id)
    current = get_current_mask(entity_id)

    # Файл маски отдаётся из Каппы, а локальный путь — лишь подстраховка
    # (см. serve_mask_version). Поэтому доступность спрашиваем у Каппы, а не
    # у диска: у ИИ-масок kappa_file_id исторически не записывался, и когда
    # папка прогона убиралась, версия помечалась «недоступна», хотя в Каппе
    # лежала. Сущность 4d72111f, 05.10 — ровно этот случай.
    #
    # Если Каппа не ответила, остаёмся на том, что знали: это улучшение, а не
    # зависимость, и модалка должна открываться при недоступной Каппе.
    kappa_by_name = {}
    if history:
        try:
            from kappa_client import get_entity_details
            details = await get_entity_details(
                token=session["kappa_token"],
                user_id=session["user_id"],
                user_type_id=session["user_type_id"],
                dataset_id=history[0].get("dataset_id"),
                entity_id=entity_id,
            )
            kappa_by_name = {
                f["fileName"]: f["fileId"]
                for f in (details or {}).get("files", [])
                if f.get("fileName") and f.get("fileId")
            }
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Не удалось получить файлы сущности %s из Каппы: %s",
                entity_id, e,
            )

    for v in history:
        stored_id = v.get("kappa_file_id")
        has_kappa = bool(stored_id) and stored_id != "uploaded_no_file_id"

        # Запись старше, чем привычка писать fileId — лечим на месте, чтобы
        # следующий просмотр шёл в Каппу напрямую.
        if not has_kappa:
            resolved = kappa_by_name.get(v.get("file_name"))
            if resolved:
                from mask_service import set_kappa_file_id
                set_kappa_file_id(entity_id, v["version"], resolved)
                v["kappa_file_id"] = resolved
                has_kappa = True

        local_path = Path(v.get("file_path", "")) if v.get("file_path") else None
        has_local = local_path.exists() if local_path else False
        v["available"] = has_kappa or has_local
        v["file_size"] = local_path.stat().st_size if has_local else None

    return {
        "entity_id": entity_id,
        "versions": history,
        "current_version": current["version"] if current else None,
        "total": len(history),
    }


@app.post("/api/validation/sync-masks/{entity_id}")
async def sync_masks_with_kappa(entity_id: str, session_id: str):
    """
    Синхронизировать mask_versions БД с Каппой.
    Удаляет записи, для которых нет ни kappa_file_id, ни локального файла.
    Для записей с kappa_file_id проверяет наличие файла в Каппе.
    """
    # ПМИ, таблица 18: ручное редактирование — право роли «врач-эксперт».
    require_expert(session_id)
    from kappa_auth import get_session
    from kappa_client import get_entity_details
    from mask_service import get_mask_history, delete_mask_version

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    history = get_mask_history(entity_id)
    if not history:
        return {"entity_id": entity_id, "removed": 0, "remaining": 0}

    # Получаем список файлов в Каппе
    dataset_id = history[0].get("dataset_id")
    kappa_files = set()
    try:
        details = await get_entity_details(
            token=session["kappa_token"],
            user_id=session["user_id"],
            user_type_id=session["user_type_id"],
            dataset_id=dataset_id,
            entity_id=entity_id,
        )
        if details and "files" in details:
            kappa_files = {f["fileId"] for f in details["files"] if f.get("fileId")}
            # Также собираем имена файлов для сопоставления
            kappa_filenames = {f["fileName"] for f in details["files"] if f.get("fileName")}
    except Exception as e:
        logger.warning("Failed to fetch entity details from Kappa: %s", e)
        kappa_filenames = set()

    removed = 0
    for v in history:
        has_local = Path(v.get("file_path", "")).exists() if v.get("file_path") else False
        has_kappa_id = v.get("kappa_file_id") and v["kappa_file_id"] in kappa_files
        has_kappa_name = v.get("file_name") in kappa_filenames if kappa_filenames else False

        if not has_local and not has_kappa_id and not has_kappa_name:
            delete_mask_version(entity_id, v["version"])
            removed += 1
            logger.info("Removed orphan mask version: entity=%s, v=%d, file=%s",
                       entity_id, v["version"], v.get("file_name"))

    remaining = len(history) - removed
    return {
        "entity_id": entity_id,
        "removed": removed,
        "remaining": remaining,
    }


@app.get("/api/validation/mask-file/{entity_id}/{version}")
async def serve_mask_version(entity_id: str, version: int, session_id: str):
    """
    Отдать файл маски конкретной версии.
    Если есть kappa_file_id — проксирует из Каппы.
    Иначе — отдаёт локальный файл (fallback).
    """
    from kappa_auth import get_session
    from kappa_client import download_entity_file
    from mask_service import get_mask_by_version

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    mask = get_mask_by_version(entity_id, version)
    if not mask:
        raise HTTPException(status_code=404, detail="Версия маски не найдена")

    # Если есть kappa_file_id — загружаем из Каппы
    if mask.get("kappa_file_id") and mask["kappa_file_id"] != "uploaded_no_file_id":
        content = await download_entity_file(
            token=session["kappa_token"],
            user_id=session["user_id"],
            user_type_id=session["user_type_id"],
            dataset_id=mask["dataset_id"],
            file_id=mask["kappa_file_id"],
        )
        if content:
            return Response(
                content=content,
                media_type="application/gzip",
                headers={"Content-Disposition": f'inline; filename="{mask["file_name"]}"'},
            )
        logger.warning("Kappa download failed for mask v%d, trying local fallback", version)

    # Fallback: локальный файл
    file_path = Path(mask["file_path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Файл маски не найден")

    return FileResponse(
        path=str(file_path),
        media_type="application/gzip",
        filename=file_path.name,
    )


@app.get("/api/validation/entity-run-info/{entity_id}")
async def get_entity_run_info(entity_id: str):
    """
    Получить run_id и другие данные пайплайна по entity_id из Каппы.
    Нужен для вкладки Валидации, где данные приходят из Каппы
    и run_id изначально неизвестен.
    """
    from patient_registry import find_by_kappa_entity

    record = find_by_kappa_entity(entity_id)
    if not record:
        raise HTTPException(status_code=404, detail="Сущность не найдена в реестре")

    return {
        "entity_id": entity_id,
        "run_id": record.get("pipeline_run_id"),
        "bids_id": record.get("bids_id"),
        "dataset_id": record.get("kappa_dataset_id"),
    }


# ============================================
# ИНТЕГРАЦИЯ С 3D SLICER (ЧЕРЕЗ АГЕНТА)
# ============================================

SLICER_AGENT_URL = "http://host.docker.internal:8001"


@app.get("/api/slicer/status")
async def slicer_agent_status():
    """Проверить доступность Slicer Agent."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{SLICER_AGENT_URL}/health")
        if response.is_success:
            return response.json()
        return {"status": "error", "slicer_found": False}
    except Exception:
        return {"status": "unavailable", "slicer_found": False}


@app.post("/api/slicer/open-from-kappa/{entity_id}")
async def open_in_slicer_from_kappa(
    entity_id: str,
    dataset_id: int,
    session_id: Optional[str] = None,
    mask_version: Optional[int] = None,
):
    """Open Slicer from Kappa files (validation tab / expert host). No local run required."""
    # ПМИ, таблица 18: ручное редактирование — право роли «врач-эксперт».
    require_expert(session_id)
    from kappa_auth import get_session
    from slicer_workspace import MaskMissingError, materialize_from_kappa
    import httpx

    session = get_session(session_id) if session_id else None
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    try:
        workspace = await materialize_from_kappa(
            session,
            dataset_id=dataset_id,
            entity_id=entity_id,
            cache_root=settings.slicer_cache_dir,
            requested_version=mask_version,
        )
    except MaskMissingError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    payload = {
        "image_paths": workspace.image_paths,
        "mask_path": workspace.mask_path,
        "ai_masks": [],
        "expert_masks": [],
        "patient_id": workspace.patient_id,
        "session_id": workspace.session_id,
        "entity_id": entity_id,
        "dataset_id": dataset_id,
        "run_id": "",
        "segmentation_dir": workspace.cache_dir,
        "kappa_session_id": session_id or "",
        "lesion_type": workspace.lesion_type,
    }
    logger.info(
        "Slicer open-from-kappa: entity=%s mask=%s version=%s volumes=%d cache=%s",
        entity_id, Path(workspace.mask_path).name, mask_version,
        len(workspace.image_paths), workspace.cache_dir,
    )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(f"{SLICER_AGENT_URL}/open", json=payload)
        if response.is_success:
            return response.json()
        detail = response.json().get("detail", "Ошибка агента")
        raise HTTPException(status_code=response.status_code, detail=detail)
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Slicer Agent недоступен. Убедитесь, что slicer_agent.py запущен.",
        )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Slicer Agent не ответил вовремя")


@app.post("/api/slicer/open/{run_id}")
async def open_in_slicer(
    run_id: str,
    session_id: Optional[str] = None,
    selected_mask_version: Optional[int] = None,
    entity_id: Optional[str] = None,
):
    """
    Открыть данные пациента в 3D Slicer через агента.
    Собирает пути к файлам из результатов пайплайна и отправляет агенту.

    entity_id — обязательный для multi-patient/multi-session runs:
        идентифицирует конкретную сущность (пациент+сессия) в пределах run'а.
        Если не передан и в run'е больше одной записи — 400.
    selected_mask_version — если указана, эта версия маски будет default в Slicer.
    """
    # ПМИ, таблица 18: ручное редактирование — право роли «врач-эксперт».
    require_expert(session_id)
    from patient_registry import find_by_run_id
    from database import SessionLocal as DBSessionLocal
    import httpx

    db = DBSessionLocal()
    try:
        run = get_pipeline_run(db, run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Запуск не найден")
        output_path = Path(run.output_path)
        # Capture lesion_type while the session is open (avoid DetachedInstance).
        slicer_lesion_type = getattr(run, "lesion_type", None) or "glioblastoma"
    finally:
        db.close()

    # Находим данные пациента
    records = find_by_run_id(run_id)
    if not records:
        raise HTTPException(status_code=404, detail="Нет данных пациента")

    # Выбираем нужную запись по entity_id.
    # Если запись одна — допускаем отсутствие entity_id (single-session run).
    # Иначе entity_id обязателен, чтобы корректно различать пациентов/сессии.
    if entity_id:
        record = next(
            (r for r in records if r.get("kappa_entity_id") == entity_id),
            None,
        )
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Запись с entity_id={entity_id} не найдена в run {run_id}",
            )
    elif len(records) == 1:
        record = records[0]
    else:
        raise HTTPException(
            status_code=400,
            detail=(
                f"В run {run_id} {len(records)} записей; "
                "необходимо передать entity_id для выбора конкретной"
            ),
        )

    bids_id = record.get("bids_id", "unknown")
    sub, ses = bids_id.split("_", 1) if "_" in bids_id else (bids_id, "ses-001")

    # Собираем пути к файлам
    preprocessed_dir = output_path / "preprocessed" / sub / ses / "anat"
    segmentation_dir = output_path / "segmentation" / sub / ses / "anat"

    # Preprocessed изображения (атласное пространство)
    image_paths = sorted([str(p) for p in preprocessed_dir.glob("*.nii.gz")]) if preprocessed_dir.exists() else []

    # Маски из БД (mask_versions) — единственный источник правды
    from mask_service import get_mask_history
    entity_id = record.get("kappa_entity_id", "")
    mask_history = get_mask_history(entity_id) if entity_id else []

    ai_masks = []
    expert_masks = []
    for mv in mask_history:
        fp = mv.get("file_path", "")
        if not fp or not Path(fp).exists():
            continue
        if mv["source"] == "ai":
            ai_masks.append(fp)
        else:
            expert_masks.append(fp)

    # Маска по умолчанию: выбранная в UI, или последняя экспертная, или ИИ
    default_mask = ""
    if selected_mask_version:
        # Ищем конкретную версию в mask_history
        for mv in mask_history:
            fp = mv.get("file_path", "")
            if mv["version"] == selected_mask_version and fp and Path(fp).exists():
                default_mask = fp
                break

    if not default_mask:
        if expert_masks:
            default_mask = expert_masks[-1]
        elif ai_masks:
            default_mask = ai_masks[-1]

    logger.info(
        "Slicer open: patient=%s, default_mask=%s, ai=%d, expert=%d",
        sub, Path(default_mask).name if default_mask else "none",
        len(ai_masks), len(expert_masks),
    )

    if not image_paths and not default_mask:
        raise HTTPException(status_code=404, detail="Файлы результатов не найдены")

    # Отправляем запрос агенту
    payload = {
        "image_paths": image_paths,
        "mask_path": default_mask,
        "ai_masks": ai_masks,
        "expert_masks": expert_masks,
        "patient_id": sub,
        "session_id": ses,
        # Контекст для обратной отправки маски
        "entity_id": entity_id,
        "dataset_id": record.get("kappa_dataset_id", 0),
        "run_id": run_id,
        "segmentation_dir": str(segmentation_dir),
        "kappa_session_id": session_id or "",
        "lesion_type": slicer_lesion_type,
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(f"{SLICER_AGENT_URL}/open", json=payload)

        if response.is_success:
            result = response.json()
            logger.info("Slicer opened for %s: %s", bids_id, result)
            return result
        else:
            detail = response.json().get("detail", "Ошибка агента")
            raise HTTPException(status_code=response.status_code, detail=detail)
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Slicer Agent недоступен. Убедитесь, что slicer_agent.py запущен.",
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Slicer Agent не ответил вовремя",
        )


class ValidationActionRequest(PydanticBaseModel):
    entity_id: str
    dataset_id: int
    session_id: str
    action: str  # 'confirm' / 'reject' / 'revoke'
    comment: Optional[str] = None


@app.post("/api/validation/action")
async def validation_action(request: ValidationActionRequest):
    """Записать действие валидации (confirm/reject/revoke) и обновить статус в Каппе."""
    # ПМИ, таблица 18: ручное редактирование — право роли «врач-эксперт».
    require_expert(request.session_id)
    from kappa_auth import get_session
    from kappa_client import set_entity_status
    from validation_service import record_action, get_current_votes

    session = get_session(request.session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    if request.action not in ("confirm", "reject", "revoke"):
        raise HTTPException(status_code=400, detail="Недопустимое действие")

    # Записываем действие в локальную БД
    user_name = None
    first_name = session.get("first_name") or ""
    last_name = session.get("last_name") or ""
    if first_name or last_name:
        user_name = f"{first_name} {last_name}".strip()

    record_action(
        entity_id=request.entity_id,
        dataset_id=request.dataset_id,
        user_id=session["user_id"],
        user_name=user_name,
        action=request.action,
        comment=request.comment,
    )

    # Обновляем статус в Каппе на основе новых голосов
    votes = get_current_votes(request.entity_id)
    new_status = _compute_entity_status(votes)

    # KI-075: Kappa can refuse a status (since October 2026 it refuses 3 and
    # 5 without labels and an output mask). The result used to be ignored,
    # and the doctor saw the vote accepted while Kappa kept the old status.
    kappa_ok, kappa_message = await set_entity_status(
        token=session["kappa_token"],
        user_id=session["user_id"],
        user_type_id=session["user_type_id"],
        dataset_id=request.dataset_id,
        entity_id=request.entity_id,
        status=new_status,
        remark=f"validation: {request.action}",
    )

    return {
        "success": True,
        "votes": votes,
        "kappa_status": new_status,
        "kappa_status_updated": kappa_ok,
        "kappa_message": kappa_message,
    }


def _compute_entity_status(votes: Dict[str, Any]) -> int:
    """
    Вычислить статус Каппы на основе голосов.
    3 = Labeled (нет голосов)
    4 = Under Verification (1+ голос, но меньше 2 confirms)
    5 = Verified (2+ подтверждения)
    """
    confirms = votes.get("confirms_count", 0)
    total = votes.get("total_votes", 0)

    if confirms >= 2:
        return 5  # Verified
    if total >= 1:
        return 4  # Under Verification
    return 3  # Labeled


@app.get("/api/validation/entity/{entity_id}")
async def get_entity_validation(entity_id: str, session_id: str):
    """Получить текущее состояние валидации сущности."""
    from kappa_auth import get_session
    from validation_service import get_current_votes, get_user_current_vote, get_entity_history

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    votes = get_current_votes(entity_id)
    my_vote = get_user_current_vote(entity_id, session["user_id"])
    history = get_entity_history(entity_id)

    return {
        "votes": votes,
        "my_vote": my_vote,
        "history": history,
    }


@app.get("/api/validation/entities-for-run/{run_id}")
async def get_entities_for_run(run_id: str):
    """
    Получить список сущностей Каппы, связанных с запуском пайплайна.
    Нужен для отображения кнопок валидации в ProgressMonitor и PipelineHistory.
    """
    from patient_registry import find_by_run_id

    records = find_by_run_id(run_id)
    entities = [
        {
            "entity_id": r["kappa_entity_id"],
            "dataset_id": r["kappa_dataset_id"],
            "bids_id": r["bids_id"],
            "study_hash": r["study_hash"],
        }
        for r in records
        if r.get("kappa_entity_id") and r.get("kappa_dataset_id")
    ]

    return {"entities": entities, "total": len(entities)}
        
# ============================================
# KAPPA AUTH ENDPOINTS
# ============================================

from kappa_auth import kappa_login, get_session, delete_session
from pydantic import BaseModel as PydanticBaseModel


class KappaLoginRequest(PydanticBaseModel):
    login_id: str
    passwd: str


@app.post("/api/kappa/login")
async def kappa_login_endpoint(request: KappaLoginRequest):
    """Авторизация в Kappa"""
    from kappa_auth import KappaSessionQuota, KappaUnreachable

    try:
        result = await kappa_login(request.login_id, request.passwd)
    except KappaSessionQuota as exc:
        # Пароль НЕ запоминаем: Kappa его не проверяла, а придержанный
        # непроверенный пароль фоновый воркер повторял бы до суток — это путь
        # к блокировке учётной записи, от которого kappa_pending_login и
        # защищает. Офлайн-режим при этом работает: обработку запускать можно,
        # результаты уйдут после ручного входа.
        raise HTTPException(
            status_code=503,
            detail=(
                "Kappa не выдаёт новую сессию: слишком много активных "
                "устройств у этой учётной записи. Выйдите из лишних сеансов в "
                "интерфейсе Kappa либо подождите, пока они истекут. Обработку "
                "можно запускать прямо сейчас — результаты уйдут, когда "
                "получится войти."
            ),
        )
    except KappaUnreachable as exc:
        # Держим введённое в памяти и войдём сами, как только Kappa ответит
        # (backend/kappa_pending_login.py). Пароль не попадает ни в базу, ни
        # в логи, ни в этот ответ.
        import kappa_pending_login
        kappa_pending_login.remember(request.login_id, request.passwd)

        # 503, а не 500: сервис не сломан, недоступен внешний. Ответ обязан
        # быть JSON с внятным текстом — тело 500 от Uvicorn это простая
        # строка, и фронт падал на ней в JSON.parse.
        raise HTTPException(
            status_code=503,
            detail=(
                "Kappa сейчас недоступна. Вход выполнится автоматически, как "
                "только связь восстановится — обработку можно запускать "
                "прямо сейчас, результаты уйдут следом."
            ),
        )
    if not result:
        raise HTTPException(status_code=401, detail="Неверный логин или пароль Kappa")

    # A successful login answers two questions at once: whose the runs started
    # offline are, and that Kappa is reachable again. Both mean waiting
    # deliveries should go now rather than sit out an exponential backoff.
    try:
        from kappa_delivery_worker import adopt_orphan_runs, resume_all_pending
        adopted = adopt_orphan_runs(result.get("user_id"))
        resumed = resume_all_pending("оператор вошёл в Kappa")
        if adopted or resumed:
            result = {**result, "resumed_uploads": max(adopted, resumed)}
    except Exception as e:  # noqa: BLE001 — login must never fail over this
        logger.error("Не удалось возобновить отложенные выгрузки: %s", e)

    # Роль сразу в ответе входа: иначе интерфейс узнал бы её только после
    # перезагрузки страницы, когда сработает /api/kappa/me.
    role = role_for_login(result.get("user_name"))
    return {**result, "role": role, "role_ru": ROLE_NAMES_RU[role]}


@app.get("/api/kappa/health")
async def kappa_health():
    """Отвечает ли Kappa прямо сейчас.

    Нужен фронту, чтобы отличить «оператор просто не вошёл» от «войти
    невозможно». В первом случае показываем форму входа, во втором —
    интерфейс с предупреждением, иначе недоступность Kappa запирает работу.

    Обычный TCP-коннект: ни токена, ни обращения к API.
    """
    import kappa_pending_login
    from kappa_delivery_worker import kappa_reachable, try_deferred_login

    reachable = await asyncio.to_thread(kappa_reachable)

    # Доигрываем отложенный вход прямо здесь. Иначе его делал только фоновый
    # воркер раз в 60 секунд, а этот запрос ходит раз в 15 — и оператор видел
    # зелёную плашку «Kappa снова доступна» за минуту до того, как узнавал,
    # что пароль не подошёл. Теперь оба факта приходят одним ответом.
    # Повторов это не плодит: успех и отказ одинаково стирают учётные данные,
    # а одновременные попытки разведены замком в kappa_pending_login.
    if reachable and kappa_pending_login.held_login():
        try:
            await try_deferred_login()
        except Exception as e:  # noqa: BLE001 — проверка связи важнее
            logger.error("Отложенный вход из /health не удался: %s", e)

    return {
        "reachable": reachable,
        # Логин, под которым войдём сами, когда связь появится. Без пароля.
        "pending_login": kappa_pending_login.held_login(),
        # Чем закончился автоматический вход. При успехе здесь лежит
        # session_id созданной сессии: браузер её не создавал и иначе
        # никогда бы о ней не узнал.
        "auto_login": kappa_pending_login.outcome(),
    }


@app.get("/api/kappa/me")
async def kappa_me(session_id: str):
    """Проверка текущей сессии Kappa"""
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия не найдена или истекла")
    # Роль нужна интерфейсу, чтобы не показывать экспертные инструменты
    # рентгенологу. Решение всё равно принимает сервер — см. require_expert.
    role = role_for_login(session["user_name"])
    return {
        "user_name": session["user_name"],
        "first_name": session["first_name"],
        "last_name": session["last_name"],
        "token_expiry": session["token_expiry"],
        "role": role,
        "role_ru": ROLE_NAMES_RU[role],
    }


@app.post("/api/kappa/logout")
async def kappa_logout(session_id: str):
    """Выход из интерфейса Kappa.

    Выход закрывает сеанс в браузере, но НЕ обрывает отложенную выгрузку:
    токен остаётся в базе до своего естественного истечения, чтобы уже
    посчитанные результаты дошли до Kappa сами. Иначе выход из аккаунта
    молча останавливал бы досылку, и данные ждали бы следующего входа —
    именно это поведение и сбивало с толку при тестировании.

    Токен доступен только самому бэкенду; session_id из localStorage
    браузера при выходе стирается, так что интерфейс сеанс не переживает.
    """
    # Выход работает и с истёкшей сессией: отложенный вход надо забыть всё равно.
    session = get_session(session_id, include_expired=True)
    if not session:
        raise HTTPException(status_code=404, detail="Сессия не найдена")

    # Выход отменяет и отложенный вход: оператор явно сказал «не я».
    import kappa_pending_login
    kappa_pending_login.forget("оператор вышел из аккаунта")
    kappa_pending_login.clear_outcome()

    db = SessionLocal()
    try:
        pending = db.query(PipelineRun).filter(
            PipelineRun.status == "completed",
            PipelineRun.kappa_upload_status == "pending",
        ).count()
    finally:
        db.close()

    # Если досылать нечего — выходим по-настоящему: гасим сессию в Kappa и
    # убираем запись. Иначе слот устройства держится около недели, а
    # инструмента «выйти везде» в их API нет, так что убрать за собой можем
    # только мы (KI-083).
    #
    # Условие строгое — ГЛОБАЛЬНЫЙ ноль ожидающих, а не ноль у этого
    # пользователя: так проще рассуждать, и мы никогда не гасим токен, пока
    # хоть что-то ждёт отправки. Цена — при долго висящей выгрузке слот не
    # освободится до истечения токена.
    #
    # Запись удаляется вместе с сессией намеренно: оставить её значило бы
    # отдавать `find_live_session_for_user` токен, который Kappa уже
    # аннулировала, и досылка падала бы на 401 вместо честного «сессии нет».
    released = False
    if pending == 0:
        from kappa_auth import release_kappa_session
        released = await release_kappa_session(session.get("kappa_token"))
        delete_session(session_id)

    return {
        "status": "ok",
        "pending_uploads": pending,
        "kappa_session_released": released,
    }

@app.post("/api/kappa/retry-upload/{run_id}")
async def retry_kappa_upload(run_id: str, session_id: str):
    """
    Повторить загрузку результатов запуска в Kappa вручную.
    Нужен для случаев, когда автоматический аплоад после завершения
    пайплайна упал (например, временный 502/503/504 от Kappa) —
    без повторного прогона всего пайплайна.
    """
    from database import SessionLocal as DBSessionLocal
    from pipeline_monitor import pipeline_monitor

    db = DBSessionLocal()
    try:
        run = get_pipeline_run(db, run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Запуск не найден")
        if run.status != "completed":
            raise HTTPException(
                status_code=400,
                detail=f"Запуск ещё не завершён (status={run.status})",
            )
        output_path = run.output_path
        lesion_type = getattr(run, "lesion_type", None) or "glioblastoma"
    finally:
        db.close()

    uploader = pipeline_monitor._create_kappa_uploader(
        run_id, output_path, session_id, lesion_type
    )
    if uploader is None:
        raise HTTPException(
            status_code=401,
            detail="Сессия Kappa не найдена/истекла, или не найден конфиг препроцессинга. Войдите в Kappa заново.",
        )

    pipeline_monitor._seed_delivery_progress(run_id)
    # Исход записываем в любом случае. Раньше исключение уходило наружу
    # мимо _record_delivery, и в колонке навсегда оставалось «загружается»
    # от _seed_delivery_progress — оператор видел ошибку и одновременно
    # бодрый статус, который ей противоречил.
    try:
        results = await uploader.upload_results()
    except Exception as exc:  # noqa: BLE001 — записываем и отвечаем внятно
        logger.exception("Kappa retry-upload failed for %s", run_id)
        pipeline_monitor._record_delivery(run_id, None, exc, source="вручную")
        raise HTTPException(
            status_code=502,
            detail=f"Не удалось выгрузить в Kappa: {type(exc).__name__}. "
                   f"Подробности — в logs/kappa.log этого запуска.",
        )

    logger.info("Kappa retry-upload results for %s: %s", run_id, results)

    # Same policy as the post-run upload and the background worker — three
    # callers, one decision about what the run's delivery state now is.
    verdict = pipeline_monitor._record_delivery(
        run_id, results, None, source="вручную"
    )
    return {**results, "delivery": verdict}


@app.post(
    "/api/kappa/replace-entity/{run_id}/{patient_id}/{session_id}",
    response_model=ReplaceEntityResponse,
)
async def replace_kappa_entity(
    run_id: str,
    patient_id: str,
    session_id: str,
    kappa_session_id: str,
    db: Session = Depends(get_db),
):
    """Заменить содержимое сущности пациента в Kappa результатами переобработки.

    Параметр сессии Kappa называется kappa_session_id, а не session_id:
    session_id в пути — это BIDS-сессия, и два параметра с одним именем
    FastAPI связать не может.
    """
    import kappa_entity_files
    import kappa_run_log
    from database import superseding_sessions
    from kappa_uploader import session_file_paths

    run = get_pipeline_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Запуск не найден")

    session_key = f"{patient_id}_{session_id}"
    # Эндпоинт перезаписывает данные в чужой системе. Он должен работать
    # только для сессии, которую переобработали, а не для любой, чей адрес
    # удалось угадать.
    # KI-035: the uploader also blocks a rerun that would complete an
    # incomplete entity carrying an expert mask. It records that verdict
    # itself (supersedes_kappa in the run's delivery state), so that list is
    # as trustworthy as reprocessed_sessions.
    from database import get_kappa_delivery as _delivery
    blocked_by_uploader = {
        b.get("session") for b in (_delivery(run).get("blocked") or [])
        if b.get("reason") == "supersedes_kappa"
    }
    if (session_key not in superseding_sessions(run)
            and session_key not in blocked_by_uploader):
        raise HTTPException(
            status_code=400,
            detail=f"Сессия {session_key} не помечена как вытесняющая — "
                   f"заменять нечего",
        )

    # Тот же путь, которым пользуется retry-upload: разрешает сессию Kappa,
    # проверяет конфиг предобработки и знает раскладку файлов прогона.
    uploader = pipeline_monitor._create_kappa_uploader(
        run_id, run.output_path, kappa_session_id,
        getattr(run, "lesion_type", None) or "glioblastoma",
    )
    if uploader is None:
        raise HTTPException(
            status_code=401,
            detail="Сессия Kappa не найдена/истекла, или не найден конфиг "
                   "препроцессинга. Войдите в Kappa заново.",
        )

    records = find_by_bids_id(session_key, {run.kappa_dataset_id}) or []
    entity_id = next((r.get("kappa_entity_id") for r in records
                      if r.get("kappa_entity_id")), None)
    if not entity_id:
        raise HTTPException(
            status_code=404,
            detail=f"В Kappa нет записи для {session_key} — заменять нечего",
        )

    session_data = uploader._discover_sessions().get(session_key)
    files = session_file_paths(session_data) if session_data else []
    if not files:
        raise HTTPException(
            status_code=404,
            detail=f"На диске нет файлов {session_key} — нечем заменять",
        )

    result = await kappa_entity_files.replace_entity_contents(
        token=uploader.token,
        user_id=uploader.user_id,
        user_type_id=uploader.user_type_id,
        dataset_id=run.kappa_dataset_id,
        entity_id=entity_id,
        files=files,
    )

    kappa_run_log.append(
        run.output_path,
        f"Замена в Kappa для {session_key}: заменено {result['patched']}, "
        f"добавлено {result['added']}, удалено {result['deleted']}"
        + (f", не удалось: {', '.join(result['failed'])}"
           if result["failed"] else ""),
    )
    logger.info("Kappa entity replaced for %s: %s", session_key, result)

    # Сессия доехала — надо снять с прогона именно эту блокировку. Без этого
    # оператор нажимает кнопку, замена проходит, а экран показывает прежнее
    # «требует внимания, N из M» — что внешне не отличить от недоступной
    # Kappa. Ровно так это и было воспринято при проверке 05.10.
    #
    # Частичную замену не считаем доставкой: пациент в Kappa стал смесью
    # старого и нового, и это состояние хуже исходного — скрывать его нельзя.
    if not result["failed"]:
        from database import get_kappa_delivery, set_kappa_delivery
        from kappa_delivery import mark_session_delivered

        verdict = mark_session_delivered(
            get_kappa_delivery(run), session_key,
            datetime.now(timezone.utc),
        )
        set_kappa_delivery(
            db, run_id, verdict["status"],
            verdict["next_attempt"], verdict["detail"],
        )
        kappa_run_log.append(
            run.output_path,
            f"  Итог после замены: "
            f"{verdict['detail'].get('delivered')} из "
            f"{verdict['detail'].get('total')}",
        )

    return ReplaceEntityResponse(**result)


@app.get("/api/kappa/delivery/summary")
async def kappa_delivery_summary(db: Session = Depends(get_db)):
    """Сколько прогонов ещё не доехали до Kappa. Для предупреждения в истории.

    Считает ровно то, с чем воркер может что-то сделать — только завершённые
    прогоны. Любой другой предикат даёт оператору число, которое он не может
    убрать никаким действием: воркер такие строки не трогает.
    """
    rows = (
        db.query(PipelineRun.kappa_upload_status, func.count(PipelineRun.run_id))
        .filter(
            PipelineRun.status == "completed",
            PipelineRun.kappa_upload_status.in_(["pending", "needs_attention"]),
        )
        .group_by(PipelineRun.kappa_upload_status)
        .all()
    )
    counts = {status: count for status, count in rows}
    return {
        "pending": counts.get("pending", 0),
        "needs_attention": counts.get("needs_attention", 0),
    }


@app.get("/api/kappa/entities/{dataset_id}")
async def get_kappa_entities(dataset_id: int, session_id: str):
    """Список сущностей датасета Kappa"""
    from kappa_auth import get_session
    from kappa_client import get_dataset_entities

    session = get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=401,
            detail="Сессия Kappa не найдена или истекла — войдите заново",
        )

    entities = await get_dataset_entities(
        token=session["kappa_token"],
        user_id=session["user_id"],
        user_type_id=session["user_type_id"],
        dataset_id=dataset_id,
    )

    if entities is None:
        return {"entities": [], "total": 0}

    return {"entities": entities, "total": len(entities)}


@app.get("/api/kappa/entity/{dataset_id}/{entity_id}")
async def get_kappa_entity_details(dataset_id: int, entity_id: str, session_id: str):
    """Детали одной сущности (с информацией о файлах)"""
    from kappa_auth import get_session
    from kappa_client import get_entity_details

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    details = await get_entity_details(
        token=session["kappa_token"],
        user_id=session["user_id"],
        user_type_id=session["user_type_id"],
        dataset_id=dataset_id,
        entity_id=entity_id,
    )

    if details is None:
        raise HTTPException(status_code=404, detail="Сущность не найдена")

    return details

from fastapi.responses import Response


@app.get("/api/kappa/file/{dataset_id}/{file_id}")
async def get_kappa_file(dataset_id: int, file_id: str, session_id: str):
    """Скачать файл сущности из Kappa"""
    from kappa_auth import get_session
    from kappa_client import download_entity_file

    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=401, detail="Сессия Kappa не найдена")

    content = await download_entity_file(
        token=session["kappa_token"],
        user_id=session["user_id"],
        user_type_id=session["user_type_id"],
        dataset_id=dataset_id,
        file_id=file_id,
    )

    if content is None:
        raise HTTPException(status_code=404, detail="Файл не найден")

    return Response(content=content, media_type="application/gzip")

@app.get("/api/sigma/period-stats")
def sigma_period_stats(start: Optional[str] = None, end: Optional[str] = None):
    """Свод исследований за период. В СИГМУ отсюда ничего не уходит."""
    from sigma_period_stats import PeriodBoundsError, build_period_stats, parse_period

    try:
        start_dt, end_dt = parse_period(start, end)
    except PeriodBoundsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    db = SessionLocal()
    try:
        # Документ на каждую модальность: МРТ и рентген в одном своде не
        # уживаются. Завёрнуто в объект, а не отдано голым списком, чтобы
        # ответ можно было расширить, не ломая клиентов.
        return {"documents": build_period_stats(db, start_dt, end_dt)}
    finally:
        db.close()


# ============================================
# СТАТИКА ФРОНТЕНДА (React production build)
# ============================================

from fastapi.staticfiles import StaticFiles

# Путь к собранному фронтенду
frontend_dist_path = Path(__file__).parent.parent / "frontend" / "dist"

if frontend_dist_path.exists():
    # Монтируем React статику на корень
    # ВАЖНО: это должно быть ПОСЛЕДНИМ, чтобы не перекрывать API роуты
    app.mount("/", StaticFiles(directory=str(frontend_dist_path), html=True), name="frontend")
    logger.info(f"Фронтенд смонтирован из: {frontend_dist_path}")
else:
    logger.warning(f"Директория фронтенда не найдена: {frontend_dist_path}")

# ============================================
# ЗАПУСК СЕРВЕРА
# ============================================

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )