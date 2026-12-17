"""
Модуль для управления запуском и мониторингом pipeline
"""

import os
import re
import subprocess
import time
import yaml
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List, Union
from datetime import datetime
import logging
import json

from config import settings

import sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# scripts/metadata_extractor.py does `from performance_monitor import ...` (bare,
# not `scripts.performance_monitor`) — it only resolves when 01_reorganize_folders.py
# runs as a direct script (Python auto-adds the running script's own directory to
# sys.path). Importing it as a module from here needs scripts/ on sys.path too.
_SCRIPTS_DIR = _PROJECT_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from utils.dicom_file_ops import find_dicom_files, copy_and_anonymize_series, MODALITY_BIDS_SUFFIX

#: Файл базы сервиса, выведенный из настроек. Оркестратор получает его в
#: runtime-конфиге и сам путь нигде не угадывает: запуск с другой базой
#: (тесты, разработка) не должен попадать в рабочую.
DATABASE_FILE = settings.database_url.split("sqlite:///", 1)[-1] or ""

from utils.config_loader import load_lesion_type_config
from utils.lesion_type_registry import pipeline_stages
from utils.mgmt_report import (
    MASK_SUFFIX, REPORT_SUFFIX, STAGE_KEY as MGMT_STAGE_KEY, MgmtReport, brain_mask_path, input_fingerprint,
    write_json_atomic,
)
from utils.stage_reports import STAGE_REPORT_FILES
from scripts.metadata_extractor import MetadataExtractor

logger = logging.getLogger(__name__)

# Script number in configs/lesion_types.yaml `pipeline_stages` -> the key
# under `stages` in pipeline_config.yaml. Stage 02 is absent from every
# disease's list on purpose (it re-reads tags stage 01 has already stripped).
_STAGE_KEY_BY_SCRIPT = {
    1: "stage_01_reorganize",
    2: "stage_02_metadata",
    3: "stage_03_convert",
    4: "stage_04_quality",
    5: "stage_05_preprocessing",
    6: "stage_06_segmentation",
    7: "stage_07_inverse_transform",
    8: "stage_08_anatomical_analysis",
    9: MGMT_STAGE_KEY,
}


def _apply_lesion_stage_set(config: dict, lesion_type: str) -> None:
    """Force `stages.*.enabled` from the disease's pipeline_stages list.

    pipeline_config.yaml is per-machine and uncommitted, so it cannot be the
    switch that turns preprocessing off for a chest radiograph. The same list
    is applied on resume: a stopped run's snapshot must not bring back a
    stage this disease does not have. MGMT is optional even for glioblastoma:
    preserve the explicit opt-in from the template (or the stopped snapshot).
    """
    enabled = {
        _STAGE_KEY_BY_SCRIPT[int(number)]
        for number in pipeline_stages(lesion_type)
    }
    for name, stage in (config.get("stages") or {}).items():
        if isinstance(stage, dict):
            stage["enabled"] = name in enabled and (
                name != MGMT_STAGE_KEY or stage.get("enabled") is True
            )

# run_id -> Popen of the orchestrator driving that run.
#
# Module-level, not per-instance: app.py builds its own PipelineManager per
# request path, and the stop endpoint has to see what the start path
# registered. In-memory is sufficient because the pipeline is a child of the
# backend process inside the same container — a backend restart kills the
# run too, so no run ever outlives this dict.
_RUNNING_PROCESSES: Dict[str, subprocess.Popen] = {}

# BIDS ID format enforced by IDMapper/bids_allocator (scripts/01_reorganize_folders.py) —
# relabel_series() uses patient_id/session_id (API path parameters, not sanitized by
# FastAPI beyond excluding '/') to build filesystem paths and a shutil.move target, so
# they're validated against this pattern before any path construction happens, rather
# than relying on the dict lookup that follows to implicitly reject anything else.
_BIDS_PATIENT_ID_PATTERN = re.compile(r'^sub-\d+$')
_BIDS_SESSION_ID_PATTERN = re.compile(r'^ses-\d+$')

# Per-stage "who got lost and why" reports — already written by stages
# 01/03/04/05/06 into their own output directories, but never read by
# anything (KI-054 in KNOWN_ISSUES.md). Stages 07/08 don't write this
# report yet — not covered here.
# Пути к отчётам этапов живут в utils/stage_reports.py: их читает не только
# бэкенд, но и оркестратор — он по ним решает, есть ли смысл идти дальше.
# Две копии разъехались бы в день, когда этап сменит каталог вывода.
_LOSS_REPORT_FILES = STAGE_REPORT_FILES


# Номер этапа в интерфейсе для каждого отчёта о потерях. Маппинг тот же, что
# в parse_log_for_progress: оркестратор пишет stage_01/03/04/05/06 (02
# отключён), интерфейс показывает 1-5. Этапы 07 и 08 своих отчётов не пишут —
# известный пробел, и отсутствие строки честнее нуля.
_STAGE_REPORT_TO_DISPLAY = {
    "01_reorganize": 1,
    "03_convert": 2,
    "04_quality": 3,
    "05_preprocessing": 4,
    "06_segmentation": 5,
}


# Что считать признаком того, что сессия прошла этап, и сколько таких
# артефактов должно быть. None в третьем поле — «по одному на обязательную
# модальность», число — фиксированное количество на сессию.
#
# Правило неизбежно разное: этап 03 делает по тому на модальность, а этап
# 06 из четырёх входов делает одну маску. Единой формулы здесь нет, и
# выдумывать её значило бы врать в одну или другую сторону.
_STAGE_LIVE_ARTIFACTS = {
    1: ("bids_organized", "*/", None),
    2: ("nifti", "*.nii.gz", None),
    3: ("quality_reports", "*.json", None),
    4: ("preprocessed", "*.nii.gz", None),
    5: ("segmentation", "*_segmask.nii.gz", 1),
    6: ("segmentation", "*_segmask_native*.nii.gz", 1),
    7: ("segmentation", "*_report.json", 1),
}


# ---------------------------------------------------------------------------
# Stall timeout (KI-052)
#
# The backend kills a run for being stuck, not for being long. A duration
# limit sized from the input folder count killed a healthy 3-patient /
# 11-session MS run mid-stage 05 on 2026-09-28: it counted folders, not
# sessions, and a SibBMS session costs minutes, not 90 s. A healthy run keeps
# writing files under its output_path; a hung one does not.
#
# The whole tree is watched, not only logs/: in parallel mode worker logs do
# not reach the stage log file (KI-032), but every stage writes per-session
# outputs.
# ---------------------------------------------------------------------------

@dataclass
class PipelineWaitResult:
    returncode: Optional[int]
    stdout: str
    stderr: str
    stalled: bool = False
    idle_seconds: float = 0.0


def newest_mtime(root: Union[str, Path]) -> Optional[float]:
    """Latest modification time of anything under `root` (files and dirs),
    or None if `root` does not exist."""
    root = str(root)
    if not os.path.isdir(root):
        return None
    newest = os.stat(root).st_mtime
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue  # removed mid-walk (temp files) — skip
                    if st.st_mtime > newest:
                        newest = st.st_mtime
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
        except OSError:
            continue
    return newest


def wait_for_pipeline(
    process,
    output_path: Union[str, Path],
    stall_seconds: float,
    poll_seconds: float = 60,
    clock: Callable[[], float] = time.time,
) -> PipelineWaitResult:
    """Wait for the orchestrator; give up only when output_path goes quiet.

    communicate() is retried after each TimeoutExpired — documented to lose
    no output — so the stdout/stderr pipes keep draining the whole time.
    The run's start counts as activity, so a reused output folder with old
    files does not look stalled at once. The caller does the kill.
    """
    last_activity = clock()
    while True:
        try:
            stdout, stderr = process.communicate(timeout=poll_seconds)
            return PipelineWaitResult(process.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            pass
        latest = newest_mtime(output_path)
        if latest is not None and latest > last_activity:
            last_activity = latest
        idle = clock() - last_activity
        if idle >= stall_seconds:
            return PipelineWaitResult(None, "", "", stalled=True, idle_seconds=idle)


def append_master_log_note(output_path: Union[str, Path], message: str) -> None:
    """Add an ERROR line to the run's pipeline_master.log, in its format.

    Used before the backend kills a run: a SIGKILL leaves the orchestrator no
    chance to log anything, and without this the run just stops mid-line.
    """
    log_path = Path(output_path) / "logs" / "pipeline_master.log"
    if not log_path.parent.is_dir():
        return
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{stamp} | ERROR   | {message}\n")
    except OSError as e:
        logger.warning("Could not write to %s: %s", log_path, e)


class PipelineManager:
    """Менеджер для запуска и управления pipeline"""
    
    def __init__(self):
        self.pipeline_root = settings.pipeline_root
        self.config_template = self.pipeline_root / settings.pipeline_config_template
        self.orchestrator_script = self.pipeline_root / "orchestrator.py"

    def register_process(self, run_id: str, process: subprocess.Popen) -> None:
        """Record a started run so a stop request can find it."""
        _RUNNING_PROCESSES[run_id] = process
        logger.info("Registered process for run %s (pid=%s)", run_id, process.pid)

    def get_process(self, run_id: str) -> Optional[subprocess.Popen]:
        """The running process for `run_id`, or None if it is not running."""
        return _RUNNING_PROCESSES.get(run_id)

    def unregister_process(self, run_id: str) -> None:
        """Forget a run. Safe to call for a run that was never registered."""
        if _RUNNING_PROCESSES.pop(run_id, None) is not None:
            logger.info("Unregistered process for run %s", run_id)

    def create_runtime_config(
        self,
        run_id: str,
        input_path: str,
        output_path: str,
        lesion_type: str = "glioblastoma",
        numbering_scope: Optional[str] = None,
        kappa_user_name: Optional[str] = None,
    ) -> Path:
        """
        Создаёт runtime конфигурацию для запуска pipeline
        
        Args:
            run_id: ID запуска
            input_path: Путь к входным данным
            output_path: Путь для сохранения результатов
            numbering_scope: BIDS numbering space Stage 01 allocates within
                (backend/numbering.py resolves it at run start); None for a
                run with no Kappa session, which falls back to lesion_type-
                scoped numbering
            kappa_user_name: логин Kappa, от имени которого стартовал прогон.
                По нему событие СИГМА выбирает организацию. None — прогон
                без учётки, организацию не выдумываем.
            
        Returns:
            Путь к созданному конфиг-файлу
        """
        # Проверяем существование базового конфига
        if not self.config_template.exists():
            raise FileNotFoundError(
                f"Базовый конфиг не найден: {self.config_template}"
            )
        
        # Загружаем базовый конфиг
        with open(self.config_template, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Перезаписываем пути
        config['general']['root_input_dir'] = input_path
        config['general']['root_output_dir'] = output_path
        
        # Пробрасываем lesion_type — для stages 06/07/08 (диспетчеризация сервиса +
        # подпапка выхода). Дефолт — glioblastoma для обратной совместимости.
        config['general']['lesion_type'] = lesion_type
        _apply_lesion_stage_set(config, lesion_type)

        # Numbering space for Stage 01 (utils.bids_allocator) — the Kappa
        # dataset this run uploads to, fixed once here so numbering and
        # upload cannot target different datasets.
        config['general']['numbering_scope'] = numbering_scope
        config['general']['kappa_user_name'] = kappa_user_name
        # База сервиса называется явно, а не ищется оркестратором по
        # соглашению о путях: при поиске от корня проекта тесты находили
        # рабочую базу и писали в неё журнал событий.
        config['general']['database_path'] = str(DATABASE_FILE)
        
        # ВАЖНО: Преобразуем относительные пути к скриптам в абсолютные
        # Иначе они будут искаться относительно runtime_configs директории
        for stage_name, stage_config in config.get('stages', {}).items():
            if 'script' in stage_config:
                script_path = stage_config['script']
                # Если путь относительный, делаем его абсолютным
                if not Path(script_path).is_absolute():
                    absolute_script_path = self.pipeline_root / script_path
                    stage_config['script'] = str(absolute_script_path)
                    logger.debug(f"Преобразован путь скрипта {stage_name}: {script_path} -> {absolute_script_path}")
        
        # Создаём директорию для runtime конфигов
        runtime_configs_dir = self.pipeline_root / "runtime_configs"
        runtime_configs_dir.mkdir(exist_ok=True)
        
        # Сохраняем runtime конфиг
        runtime_config_path = runtime_configs_dir / f"config_{run_id}.yaml"
        with open(runtime_config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
        
        logger.info(f"Runtime конфиг создан: {runtime_config_path}")
        
        return runtime_config_path

    @staticmethod
    def _points_at_live_preprocessing(value: Any) -> bool:
        """True when a stage arg still names the live preprocessing YAML."""
        if value is None:
            return False
        name = Path(str(value)).name
        return name == "preprocessing_config.yaml"

    def create_runtime_config_from_snapshot(
        self,
        run_id: str,
        input_path: str,
        output_path: str,
        snapshot_config_path: Path,
        lesion_type: str = "glioblastoma",
        preprocessing_snapshot: Optional[Path] = None,
        numbering_scope: Optional[str] = None,
        kappa_user_name: Optional[str] = None,
    ) -> Path:
        """
        Build a new run's runtime YAML from a stopped run's retained config.

        Paths and lesion_type are overwritten for the requeue. Stage
        enablement is taken from the disease's pipeline_stages list, not
        from the snapshot: a stopped run must not resurrect a stage this
        disease does not run. Other settings stay as they were.
        When a preprocessing snapshot exists, stage args that still name
        configs/preprocessing_config.yaml are rewritten to that absolute path
        so stages 05/07/08 use the saved steps — the live file is left alone.
        """
        snapshot_config_path = Path(snapshot_config_path)
        if not snapshot_config_path.is_file():
            raise FileNotFoundError(
                f"Retained runtime config not found: {snapshot_config_path}"
            )

        with open(snapshot_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        if "general" not in config or not isinstance(config["general"], dict):
            config["general"] = {}

        config["general"]["root_input_dir"] = input_path
        config["general"]["root_output_dir"] = output_path
        config["general"]["lesion_type"] = lesion_type
        _apply_lesion_stage_set(config, lesion_type)
        # Overwritten even if the snapshot already had one — resume inherits
        # the PARENT run's dataset (backend/numbering.scope_from_dataset_id),
        # not whatever this stopped run itself last numbered into.
        config["general"]["numbering_scope"] = numbering_scope
        # This run's starter, not whoever started the stopped run. A resume
        # without a session must not keep the previous login.
        config["general"]["kappa_user_name"] = kappa_user_name
        # База сервиса называется явно, а не ищется оркестратором по
        # соглашению о путях: при поиске от корня проекта тесты находили
        # рабочую базу и писали в неё журнал событий.
        config["general"]['database_path'] = str(DATABASE_FILE)

        for stage_name, stage_config in config.get("stages", {}).items():
            if not isinstance(stage_config, dict):
                continue
            if "script" in stage_config:
                script_path = stage_config["script"]
                if not Path(script_path).is_absolute():
                    absolute_script_path = self.pipeline_root / script_path
                    stage_config["script"] = str(absolute_script_path)
                    logger.debug(
                        "Преобразован путь скрипта %s: %s -> %s",
                        stage_name, script_path, absolute_script_path,
                    )

        pre_path = Path(preprocessing_snapshot) if preprocessing_snapshot else None
        pre_usable = pre_path is not None and pre_path.is_file()
        if pre_usable:
            snap_abs = str(pre_path.resolve())
            for stage_config in (config.get("stages") or {}).values():
                if not isinstance(stage_config, dict):
                    continue
                args = stage_config.get("args")
                if not isinstance(args, dict):
                    continue
                for key in ("config", "preprocessing-config"):
                    if self._points_at_live_preprocessing(args.get(key)):
                        args[key] = snap_abs

        # Fail closed: never leave stages pointed at the live preprocessing
        # file while resuming from a stop-time pipeline snapshot.
        for stage_name, stage_config in (config.get("stages") or {}).items():
            if not isinstance(stage_config, dict):
                continue
            args = stage_config.get("args")
            if not isinstance(args, dict):
                continue
            for key in ("config", "preprocessing-config"):
                if self._points_at_live_preprocessing(args.get(key)):
                    raise ValueError(
                        f"Cannot resume from snapshot: stage {stage_name} still "
                        f"names live preprocessing via {key!r}, but no usable "
                        f"preprocessing snapshot was provided"
                    )

        runtime_configs_dir = self.pipeline_root / "runtime_configs"
        runtime_configs_dir.mkdir(exist_ok=True)

        runtime_config_path = runtime_configs_dir / f"config_{run_id}.yaml"
        with open(runtime_config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

        logger.info(
            "Runtime конфиг из snapshot создан: %s (from %s)",
            runtime_config_path, snapshot_config_path,
        )
        return runtime_config_path
    
    def validate_input_path(self, input_path: str) -> bool:
        """
        Проверяет существование и валидность входной директории
        
        Args:
            input_path: Путь к директории с DICOM данными
            
        Returns:
            True если путь валиден, иначе False
        """
        path = Path(input_path)
        
        if not path.exists():
            logger.error(f"Входная директория не существует: {input_path}")
            return False
        
        if not path.is_dir():
            logger.error(f"Путь не является директорией: {input_path}")
            return False
        
        # Проверяем наличие хотя бы одного файла
        if not any(path.iterdir()):
            logger.error(f"Входная директория пуста: {input_path}")
            return False
        
        return True
    
    def prepare_output_path(self, output_path: str) -> bool:
        """
        Подготавливает выходную директорию
        
        Args:
            output_path: Путь для сохранения результатов
            
        Returns:
            True если директория готова, иначе False
        """
        path = Path(output_path)
        
        try:
            path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Выходная директория готова: {output_path}")
            return True
        except Exception as e:
            logger.error(f"Ошибка создания выходной директории {output_path}: {e}")
            return False
    

    def start_pipeline(
        self,
        run_id: str,
        input_path: str,
        output_path: str,
        lesion_type: str = "glioblastoma",
        snapshot_runtime_config: Optional[Path] = None,
        preprocessing_snapshot: Optional[Path] = None,
        numbering_scope: Optional[str] = None,
        kappa_user_name: Optional[str] = None,
    ) -> Optional[subprocess.Popen]:
        """
        Запускает pipeline как subprocess
        
        Args:
            run_id: ID запуска
            input_path: Путь к входным данным
            output_path: Путь для результатов
            snapshot_runtime_config: retained runtime YAML from a stopped run;
                when present and readable, resume from that snapshot instead of
                rebuilding from the live pipeline_config.yaml template
            preprocessing_snapshot: retained preprocessing YAML to point stages
                05/07/08 at when resuming with snapshot_runtime_config
            
        Returns:
            subprocess.Popen объект или None при ошибке
        """
        # Валидация входного пути
        if not self.validate_input_path(input_path):
            logger.error(f"Валидация входного пути не прошла: {input_path}")
            return None
        
        # Подготовка выходного пути
        if not self.prepare_output_path(output_path):
            logger.error(f"Не удалось подготовить выходную директорию: {output_path}")
            return None
        
        try:
            snap = Path(snapshot_runtime_config) if snapshot_runtime_config else None
            if snap is not None:
                # Fail closed: a missing retained file must not rebuild from
                # today's live pipeline_config.yaml.
                if not snap.is_file():
                    logger.error(
                        "Retained runtime config is missing, not falling back "
                        "to the live template: %s", snap,
                    )
                    return None
                if preprocessing_snapshot is not None:
                    pre = Path(preprocessing_snapshot)
                    if not pre.is_file():
                        logger.error(
                            "Preprocessing snapshot is missing, not starting: %s",
                            pre,
                        )
                        return None
                config_path = self.create_runtime_config_from_snapshot(
                    run_id,
                    input_path,
                    output_path,
                    snapshot_config_path=snap,
                    lesion_type=lesion_type,
                    preprocessing_snapshot=preprocessing_snapshot,
                    numbering_scope=numbering_scope,
                    kappa_user_name=kappa_user_name,
                )
            else:
                # Создаём runtime конфиг from the live template
                config_path = self.create_runtime_config(
                    run_id, input_path, output_path, lesion_type=lesion_type,
                    numbering_scope=numbering_scope,
                    kappa_user_name=kappa_user_name,
                )
            
            if lesion_type == "glioblastoma":
                self.pin_mgmt_layout(output_path, run_id, config_path)

            # Формируем команду запуска
            cmd = [
                "python",
                str(self.orchestrator_script),
                "--config",
                str(config_path)
            ]
            
            logger.info(f"Запуск pipeline с командой: {' '.join(cmd)}")
            
            # Запускаем процесс
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(self.pipeline_root),
                start_new_session=True,  # own process group — see KI-052 / _kill_process_tree in app.py
            )
            
            logger.info(f"Pipeline запущен, PID: {process.pid}")
            self.register_process(run_id, process)
            
            return process
            
        except Exception as e:
            logger.error(f"Ошибка запуска pipeline: {e}")
            return None
    
    def get_log_file(self, output_path: str) -> Optional[Path]:
        """
        Получает путь к master лог-файлу pipeline
        
        Args:
            output_path: Выходная директория pipeline
            
        Returns:
            Path к лог-файлу или None
        """
        log_path = Path(output_path) / "logs" / "pipeline_master.log"
        if log_path.exists():
            return log_path
        return None
    
    def parse_log_for_progress(self, log_path: Path) -> Dict[str, Any]:
        """
        Парсит лог-файл для определения прогресса.
        
        Маппинг: оркестратор пишет stage_01/03/04/05/06 (02 отключён),
        фронтенд показывает этапы 1-5.
        """
        # Маппинг: номер в логе -> номер на фронте
        LOG_TO_DISPLAY = {1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}
        TOTAL_STAGES = 7
        
        stages_status = {
            i: {"status": "pending", "progress": 0.0}
            for i in range(1, TOTAL_STAGES + 1)
        }
        
        if not log_path.exists():
            return {
                'current_stage': 0,
                'overall_progress': 0.0,
                'stages': stages_status
            }
        
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            mgmt_running = False
            for line in lines:
                if f"[{MGMT_STAGE_KEY}] STARTED" in line:
                    mgmt_running = True
                elif f"[{MGMT_STAGE_KEY}] SUCCESS" in line or f"[{MGMT_STAGE_KEY}] FAILED" in line:
                    mgmt_running = False
                if "[stage_" in line and "STARTED" in line:
                    try:
                        stage_part = line.split("[stage_")[1].split("]")[0]
                        stage_num_str = stage_part.split("_")[0]
                        log_num = int(stage_num_str)
                        display_num = LOG_TO_DISPLAY.get(log_num)
                        if display_num:
                            stages_status[display_num] = {"status": "running", "progress": 50.0}
                    except (ValueError, IndexError):
                        logger.warning(f"Не удалось распарсить номер этапа: {line.strip()}")
                
                elif "[stage_" in line and "SUCCESS" in line:
                    try:
                        stage_part = line.split("[stage_")[1].split("]")[0]
                        stage_num_str = stage_part.split("_")[0]
                        log_num = int(stage_num_str)
                        display_num = LOG_TO_DISPLAY.get(log_num)
                        if display_num:
                            stages_status[display_num] = {"status": "completed", "progress": 100.0}
                    except (ValueError, IndexError):
                        logger.warning(f"Не удалось распарсить номер этапа: {line.strip()}")
                
                elif "[stage_" in line and "FAILED" in line:
                    try:
                        stage_part = line.split("[stage_")[1].split("]")[0]
                        stage_num_str = stage_part.split("_")[0]
                        log_num = int(stage_num_str)
                        display_num = LOG_TO_DISPLAY.get(log_num)
                        if display_num:
                            stages_status[display_num] = {"status": "failed", "progress": 0.0}
                    except (ValueError, IndexError):
                        logger.warning(f"Не удалось распарсить номер этапа: {line.strip()}")
            
            total_progress = sum(stage["progress"] for stage in stages_status.values())
            overall_progress = round(total_progress / TOTAL_STAGES, 2)
            if mgmt_running:
                # The seven persisted clinical stage rows do not include optional MGMT.
                overall_progress = min(overall_progress, 99.0)
            
            current_stage = 0
            for stage_num in range(1, TOTAL_STAGES + 1):
                if stages_status[stage_num]["status"] == "running":
                    current_stage = stage_num
                    break
            
            if current_stage == 0:
                for stage_num in range(TOTAL_STAGES, 0, -1):
                    if stages_status[stage_num]["status"] == "completed":
                        current_stage = stage_num
                        break
        
        except Exception as e:
            logger.error(f"Ошибка парсинга лог-файла: {e}")
        
        return {
            'current_stage': current_stage,
            'overall_progress': overall_progress,
            'stages': stages_status
        }
    
    def get_quality_report(self, output_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        Получить все отчёты о качестве из quality_reports/
        
        Структура: quality_reports/sub-XXX/ses-XXX/anat/*_quality.json
        
        Returns:
            Список словарей с отчётами для каждого файла
        """
        quality_dir = Path(output_path) / "quality_reports"
        
        if not quality_dir.exists():
            logger.warning(f"Директория качества не найдена: {quality_dir}")
            return None
        
        # Рекурсивно ищем JSON файлы с отчётами
        quality_files = list(quality_dir.rglob("*_quality.json"))
        
        if not quality_files:
            logger.warning(f"Файлы отчётов не найдены в {quality_dir}")
            return None
        
        logger.info(f"Найдено {len(quality_files)} файлов отчётов")
        
        reports = []
        
        for quality_file in quality_files:
            try:
                with open(quality_file, 'r') as f:
                    report_data = json.load(f)
                
                # Добавляем русский перевод категории качества
                if 'quality_category' in report_data:
                    report_data['quality_category_ru'] = settings.get_quality_category_ru(
                        report_data['quality_category']
                    )
                
                reports.append(report_data)
                logger.info(f"Отчёт загружен: {quality_file.name}, quality_score={report_data.get('quality_score')}")
            
            except Exception as e:
                logger.error(f"Ошибка чтения отчёта {quality_file}: {e}")
                continue
        
        if not reports:
            logger.warning("Не удалось загрузить ни одного отчёта")
            return None
        
        logger.info(f"Успешно загружено {len(reports)} отчётов")
        return reports

    def get_volume_reports(self, output_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        Получить все отчёты об объёмах из segmentation/
        
        Ищет JSON-версии (*_volume_report.json), с fallback на txt.
        
        Returns:
            Список словарей с отчётами
        """
        seg_dir = Path(output_path) / "segmentation"
        
        if not seg_dir.exists():
            logger.warning(f"Директория сегментации не найдена: {seg_dir}")
            return None
        
        # Сначала ищем JSON
        report_files = list(seg_dir.rglob("*_volume_report.json"))
        use_json = True
        
        if not report_files:
            # Fallback на txt
            report_files = list(seg_dir.rglob("*_volume_report.txt"))
            use_json = False
        
        if not report_files:
            logger.warning(f"Отчёты об объёмах не найдены в {seg_dir}")
            return None
        
        logger.info(f"Найдено {len(report_files)} отчётов об объёмах (format={'json' if use_json else 'txt'})")
        
        reports = []
        
        for report_file in report_files:
            try:
                name_base = report_file.name.replace("_volume_report.json", "").replace("_volume_report.txt", "")
                parts = name_base.split("_")
                patient_id = parts[0] if len(parts) > 0 else "unknown"
                session_id = parts[1] if len(parts) > 1 else "ses-001"
                mask_file = name_base + "_segmask.nii.gz"
                
                if use_json:
                    with open(report_file, 'r', encoding='utf-8') as f:
                        report_data = json.load(f)
                    # Читаем txt тоже для фронтенда
                    txt_path = report_file.with_suffix(".txt")
                    report_text = txt_path.read_text(encoding='utf-8') if txt_path.exists() else ""
                    reports.append({
                        "mask_file": mask_file,
                        "patient_id": patient_id,
                        "session_id": session_id,
                        "report_data": report_data,
                        "report_text": report_text,
                    })
                else:
                    report_text = report_file.read_text(encoding='utf-8')
                    reports.append({
                        "mask_file": mask_file,
                        "patient_id": patient_id,
                        "session_id": session_id,
                        "report_data": None,
                        "report_text": report_text,
                    })
                
                logger.info(f"Отчёт загружен: {report_file.name}")
            
            except Exception as e:
                logger.error(f"Ошибка чтения отчёта {report_file}: {e}")
                continue
        
        if not reports:
            logger.warning("Не удалось загрузить ни одного отчёта об объёмах")
            return None
        
        logger.info(f"Успешно загружено {len(reports)} отчётов об объёмах")
        return reports

    def get_lobar_reports(self, output_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        Получить все отчёты о лобарной локализации из segmentation/
        
        Структура: segmentation/sub-XXX/ses-XXX/anat/*_lobar_report.json
        
        Returns:
            Список словарей с отчётами
        """
        seg_dir = Path(output_path) / "segmentation"
        
        if not seg_dir.exists():
            logger.warning(f"Директория сегментации не найдена: {seg_dir}")
            return None
        
        report_files = list(seg_dir.rglob("*_lobar_report.json"))
        
        if not report_files:
            logger.warning(f"Лобарные отчёты не найдены в {seg_dir}")
            return None
        
        logger.info(f"Найдено {len(report_files)} лобарных отчётов")
        
        reports = []
        
        for report_file in report_files:
            try:
                with open(report_file, 'r', encoding='utf-8') as f:
                    report_data = json.load(f)
                
                reports.append(report_data)
                
                affected = len(report_data.get("lobes", {}))
                logger.info(f"Отчёт загружен: {report_file.name}, поражённых долей: {affected}")
            
            except Exception as e:
                logger.error(f"Ошибка чтения отчёта {report_file}: {e}")
                continue
        
        if not reports:
            logger.warning("Не удалось загрузить ни одного лобарного отчёта")
            return None
        
        logger.info(f"Успешно загружено {len(reports)} лобарных отчётов")
        return reports

    @staticmethod
    def pin_mgmt_layout(output_path: str, run_id: str, config_path: Path) -> None:
        """Keep only MGMT's layout after the general runtime YAML is cleaned up."""
        try:
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            if not ((config.get("stages") or {}).get(MGMT_STAGE_KEY) or {}).get("enabled"):
                return
            structure = config.get("output_structure") or {}
            layout = {"stage_05_data": structure.get("stage_05_data", "preprocessed"),
                      "stage_06": structure.get("stage_06", "segmentation")}
            path = Path(output_path) / ".mgmt" / f"{run_id}.json"
            path.parent.mkdir(exist_ok=True)
            write_json_atomic(path, json.dumps(layout))
        except (OSError, ValueError, yaml.YAMLError):
            logger.warning("Cannot record MGMT output layout for run %s", run_id)

    @staticmethod
    def get_mgmt_layout(output_path: str, run_id: str) -> dict:
        try:
            path = Path(output_path) / ".mgmt" / f"{run_id}.json"
            layout = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(layout, dict) and all(isinstance(layout.get(key), str)
                                                for key in ("stage_05_data", "stage_06")):
                return layout
        except (OSError, ValueError):
            pass
        return {}

    def get_mgmt_reports(self, output_path: str, layout: dict) -> list[MgmtReport]:
        """Only return complete, session-matched MGMT reports; prefer the current layout."""
        root = Path(output_path) / layout.get("stage_06", "segmentation")
        input_dir = Path(output_path) / layout.get("stage_05_data", "preprocessed")
        modalities = load_lesion_type_config("glioblastoma")["required_modalities"]
        reports = {}
        for pattern in (
            f"sub-*/ses-*/anat/glioblastoma/*{REPORT_SUFFIX}",
            f"sub-*/ses-*/anat/*{REPORT_SUFFIX}",
        ):
            for path in sorted(root.glob(pattern)):
                patient, session, *_ = path.relative_to(root).parts
                if (patient, session) in reports:
                    continue
                try:
                    report = MgmtReport.model_validate_json(path.read_text(encoding="utf-8"))
                    if (report.patient_id, report.session_id) != (patient, session):
                        raise ValueError("Report identifiers do not match its directory")
                    case = f"{patient}_{session}"
                    anat = input_dir / patient / session / "anat"
                    mask = path.with_name(path.name.removesuffix(REPORT_SUFFIX) + MASK_SUFFIX)
                    if path.parent.name == "anat" and (path.parent / "glioblastoma" / mask.name).is_file():
                        continue  # The legacy mask is no longer the active mask.
                    brain_mask = brain_mask_path(input_dir, anat, case)
                    if report.input_fingerprint != input_fingerprint(anat, case, modalities, mask, brain_mask):
                        raise ValueError("Report inputs changed since inference")
                    reports[patient, session] = report
                except (OSError, ValueError):
                    logger.warning("Skipping invalid MGMT report: %s", path.name)
        return [reports[key] for key in sorted(reports)]

    def get_mcdonald_reports(self, output_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        Получить все отчёты о McDonald-классификации очагов МС из segmentation/

        Структура: segmentation/sub-XXX/ses-XXX/anat/multiple_sclerosis/*_mcdonald_report.json

        Returns:
            Список словарей с отчётами
        """
        seg_dir = Path(output_path) / "segmentation"

        if not seg_dir.exists():
            logger.warning(f"Директория сегментации не найдена: {seg_dir}")
            return None

        report_files = list(seg_dir.rglob("*_mcdonald_report.json"))

        if not report_files:
            logger.warning(f"McDonald-отчёты не найдены в {seg_dir}")
            return None

        logger.info(f"Найдено {len(report_files)} McDonald-отчётов")

        reports = []
        for report_file in report_files:
            try:
                with open(report_file, 'r', encoding='utf-8') as f:
                    report_data = json.load(f)
                reports.append(report_data)
                logger.info(f"McDonald-отчёт загружен: {report_file.name}, очагов: {report_data.get('total_lesion_count')}")
            except Exception as e:
                logger.error(f"Ошибка чтения McDonald-отчёта {report_file}: {e}")
                continue

        if not reports:
            logger.warning("Не удалось загрузить ни одного McDonald-отчёта")
            return None

        logger.info(f"Успешно загружено {len(reports)} McDonald-отчётов")
        return reports

    def _dataset_mapping_path(self, output_path: str) -> Path:
        return Path(output_path) / "bids_organized" / "dataset_mapping.json"

    def get_validation_errors(self, output_path: str) -> Optional[Dict[str, Any]]:
        """Отчёт этапа 01 об отклонённых входных файлах.

        None — отчёта нет: либо этап 01 ещё не завершён, либо прогон старше
        самой проверки. Это не то же самое, что «отклонённых файлов нет»:
        при пройденной проверке отчёт существует и содержит нулевой счётчик.
        """
        report_path = (Path(output_path) / "bids_organized"
                       / "01_validation_errors.json")
        if not report_path.is_file():
            logger.info(f"Отчёт о проверке входных данных не найден: {report_path}")
            return None
        try:
            with open(report_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error(f"Отчёт о проверке входных данных не читается: {exc}")
            return None

    def _build_metadata_extractor(self) -> Optional['MetadataExtractor']:
        """
        Same anonymization config stage 01 uses (configs/dicom_tags.yaml, see
        pipeline_config.yaml's stage_01_reorganize.args.config) — relabel_series()
        must anonymize exactly like the original reorganize pass, not skip it,
        since this is still the first time these bytes are written into the
        (supposedly anonymized) BIDS tree.
        """
        tags_config_path = _PROJECT_ROOT / "configs" / "dicom_tags.yaml"
        if not tags_config_path.exists():
            logger.error(f"Tags config not found: {tags_config_path} — cannot anonymize relabeled series")
            return None
        with open(tags_config_path, 'r', encoding='utf-8') as f:
            tags_config = yaml.safe_load(f)
        return MetadataExtractor(tags_config, logger)

    def get_incomplete_patients(
        self, output_path: str, lesion_type: str = 'glioblastoma',
        current_run_id: Optional[str] = None,
        scope: str = 'review',
    ) -> List[Dict[str, Any]]:
        """
        Read dataset_mapping.json and return the doctor-review queue for a
        run: every incomplete session, every complete session that still has
        excluded_series (e.g. a dedup loser that lost to the winner but is
        still a plausible alternative), every discarded session (a
        permanent audit-trail record — discarding is a deliberate decision
        the doctor shouldn't have to remember making), and any complete,
        fully-resolved session that was just manually touched (relabeled) —
        but only ONCE. manually_reviewed is a one-shot confirmation flag: the
        moment it's the sole reason a resolved session gets included, it's
        cleared, so the doctor sees "стала полной" exactly once (right after
        acting) and it stops cluttering the queue on the next check. A
        session nobody has ever needed to look at (always complete, no
        alternatives, never touched) is excluded from the start.
        """
        mapping_file = self._dataset_mapping_path(output_path)
        if not mapping_file.exists():
            return []

        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)

        try:
            required = set(load_lesion_type_config(lesion_type)['required_modalities'])
        except KeyError:
            required = {'t1', 't1c', 't2', 't2fl'}

        results: List[Dict[str, Any]] = []
        mapping_changed = False
        for patient_id, patient_data in mapping_data.get('patients', {}).items():
            for session_id, session_data in patient_data.get('sessions', {}).items():
                status = session_data.get('status')
                has_alternatives = bool(session_data.get('excluded_series'))
                manually_reviewed = session_data.get('manually_reviewed', False)
                # A merged donor is visible only from the SAME run_id it was
                # merged under (or when current_run_id isn't given at all,
                # preserving old callers' behavior) — see KI-055 in
                # KNOWN_ISSUES.md. Once a real requeue produces a NEW
                # run_id and stage 1 has re-run, the merge has already
                # served its "confirm this happened" purpose and shouldn't
                # keep cluttering the queue.
                is_visible_merge = status == 'merged' and (
                    current_run_id is None
                    or session_data.get('merged_at_run_id') == current_run_id
                )
                # Одна причина на сессию, в порядке убывания срочности: по ней
                # интерфейс раскладывает сессии на группы, и правило должно
                # жить здесь, а не повторяться на фронте. Терминальные статусы
                # старше неполноты: решение по ним уже принято, внимания они
                # не требуют.
                if status == 'discarded':
                    review_reason = 'discarded'
                elif is_visible_merge:
                    review_reason = 'merged'
                elif status == 'incomplete':
                    review_reason = 'incomplete'
                elif status == 'complete' and has_alternatives:
                    review_reason = 'alternatives'
                elif manually_reviewed:
                    review_reason = 'reviewed'
                else:
                    review_reason = None

                # scope='all' отдаёт все сессии прогона: ПМИ требует видеть
                # присвоенную модальность по каждой серии, а не только у
                # проблемных пациентов (таблица 4, шаг 3).
                if scope != 'all' and review_reason is None:
                    continue

                # manually_reviewed is the ONLY reason this session is
                # included when it's fully resolved (complete, nothing left
                # to reconsider) — a one-shot confirmation, not a permanent
                # audit-trail entry like "discarded". Clear it now so the
                # NEXT fetch (doctor reopens the queue later) excludes it.
                if (scope == 'review' and manually_reviewed
                        and status == 'complete' and not has_alternatives):
                    # Просмотр всех сессий не должен тратить подтверждение:
                    # врач, пролиставший список, потерял бы «стала полной».
                    session_data['manually_reviewed'] = False
                    mapping_changed = True

                available = sorted(session_data.get('series', {}).keys())
                series = session_data.get('series', {}) or {}
                # What the algorithm actually picked, with the protocol name
                # already stored alongside it. Without this the doctor can
                # only act on an empty slot — a modality picked WRONGLY is
                # invisible, and so cannot be argued with.
                selected = [
                    {
                        "modality": modality,
                        "series_description": (series[modality] or {}).get(
                            'series_description', ''),
                        "original_path": (series[modality] or {}).get(
                            'original_path', ''),
                        "slice_count": (series[modality] or {}).get(
                            'slice_count', 0),
                    }
                    for modality in sorted(required)
                    if modality in series
                ]
                # Таблица сопоставления строится по этому полю: selected
                # перечисляет только обязательные модальности, и серия,
                # присвоенная необязательной (t1c в исследовании РС), была бы
                # не видна вовсе.
                all_series = sorted(
                    (
                        {
                            "modality": modality,
                            "series_description": (info or {}).get(
                                'series_description', ''),
                            "original_path": (info or {}).get('original_path', ''),
                            "slice_count": (info or {}).get('slice_count', 0),
                            "required": modality in required,
                        }
                        for modality, info in series.items()
                    ),
                    key=lambda item: (not item["required"], item["modality"]),
                )
                results.append({
                    "review_reason": review_reason,
                    "all_series": all_series,
                    "patient_id": patient_id,
                    "original_id": patient_data.get('original_id', ''),
                    "session_id": session_id,
                    "date": session_data.get('original_date', ''),
                    "status": status,
                    "available": available,
                    "missing": sorted(required - set(available)),
                    "selected": selected,
                    # Lesion-type-aware, so the frontend can stop hardcoding
                    # glioblastoma's four modalities and offering t1c to MS.
                    "required": sorted(required),
                    "excluded_series": session_data.get('excluded_series', []),
                    "merged_into_session_id": session_data.get('merged_into_session_id'),
                })

        if mapping_changed:
            with open(mapping_file, 'w', encoding='utf-8') as f:
                json.dump(mapping_data, f, indent=2, ensure_ascii=False)

        return results

    def get_stage_statistics(self, output_path: str) -> Dict[int, Dict[str, Any]]:
        """Сколько сессий вошло в этап и сколько вышло полными.

        Ничего не считает заново: каждый этап уже прогоняет
        InputOutputValidator и кладёт итог в свой *_incomplete_data.json —
        те же файлы, что читает get_pipeline_losses. Здесь они только
        раскладываются по номерам этапов, как их показывает интерфейс.

        Этап, у которого отчёта нет (07, 08 или ещё не дошла очередь), в
        ответе отсутствует. Ноль прочитался бы как «всё потеряно».
        """
        stats: Dict[int, Dict[str, Any]] = {}
        base = Path(output_path)

        for stage_label, relative_path in _LOSS_REPORT_FILES:
            display = _STAGE_REPORT_TO_DISPLAY.get(stage_label)
            if display is None:
                continue
            report_file = base / relative_path
            if not report_file.exists():
                continue
            try:
                with open(report_file, 'r', encoding='utf-8') as f:
                    report = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                # Один нечитаемый отчёт не должен прятать остальные.
                logger.warning(f"Отчёт этапа не читается ({report_file}): {exc}")
                continue

            block = report.get('statistics')
            if not isinstance(block, dict) or 'total_sessions' not in block:
                logger.warning(f"В отчёте {report_file} нет статистики")
                continue

            complete = int(block.get('complete_sessions') or 0)
            total = int(block.get('total_sessions') or 0)
            stats[display] = {
                "stage": stage_label,
                "complete_sessions": complete,
                "total_sessions": total,
                "lost_sessions": max(total - complete, 0),
                "complete_patients": block.get('complete_patients'),
                "total_patients": block.get('total_patients'),
                "success_rate_percent": block.get('success_rate_percent'),
            }
        return stats

    def count_live_sessions(
        self, output_path: str, display_stage: int,
        required_modalities: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Сколько сессий уже прошло этап, по артефактам на диске.

        Нужно, пока этап идёт: отчёт валидатора появляется только в конце.
        Правило то же, что у валидатора, поэтому к концу этапа число
        сходится с тем, что он напишет — измерено на прогоне в 500
        пациентов, 0,02 с на этап.

        Этап, для которого правила нет, возвращает None: показать ноль
        там, где считать нечем, хуже, чем промолчать.
        """
        rule = _STAGE_LIVE_ARTIFACTS.get(display_stage)
        if rule is None:
            return None
        subdir, pattern, fixed_count = rule
        required = list(required_modalities or ['t1', 't1c', 't2', 't2fl'])
        expected_per_session = fixed_count if fixed_count else len(required)

        root = Path(output_path) / subdir
        if not root.is_dir():
            return {"complete_sessions": 0, "seen_sessions": 0,
                    "expected_per_session": expected_per_session}

        per_session: Dict[tuple, int] = {}
        # Этап 01 кладёт DICOM — их сотни тысяч, обходить файлами нельзя.
        # Там считаются каталоги модальностей, их единицы на сессию.
        entries = (p for p in root.rglob("*") if p.is_dir()) \
            if display_stage == 1 else root.rglob(pattern)
        for item in entries:
            parts = item.parts
            sub = next((x for x in parts if x.startswith("sub-")), None)
            ses = next((x for x in parts if x.startswith("ses-")), None)
            if not sub or not ses:
                continue
            if display_stage == 1 and item.name not in required:
                continue
            per_session[(sub, ses)] = per_session.get((sub, ses), 0) + 1

        complete = sum(1 for n in per_session.values() if n >= expected_per_session)
        return {
            "complete_sessions": complete,
            "seen_sessions": len(per_session),
            "expected_per_session": expected_per_session,
        }

    def get_pipeline_losses(self, output_path: str) -> List[Dict[str, Any]]:
        """
        Aggregate the per-stage {stage}_incomplete_data.json reports that
        stages 01/03/04/05/06 already write into their own output
        directories, into one flat "who got lost, at which stage, and why"
        list for the doctor (KI-054 in KNOWN_ISSUES.md). Stages 07/08
        don't write this report yet — a known gap, not covered here.

        Each stage's report uses a different shape (patient_id sometimes
        BIDS-style "sub-XXX", sometimes the bare original id; the "why" is
        sometimes an explicit reason string, sometimes only missing/
        available modality lists) — this reports each entry exactly as
        that stage describes it, without cross-referencing identities
        across stages.
        """
        losses: List[Dict[str, Any]] = []
        base = Path(output_path)

        for stage_label, relative_path in _LOSS_REPORT_FILES:
            report_file = base / relative_path
            if not report_file.exists():
                continue
            try:
                with open(report_file, 'r', encoding='utf-8') as f:
                    report = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue

            for patient_entry in report.get('incomplete_data', []):
                patient_id = patient_entry.get('patient_id', '')
                for session_entry in patient_entry.get('incomplete_sessions', []):
                    losses.append({
                        "stage": stage_label,
                        "patient_id": patient_id,
                        "session_id": session_entry.get('session_id', ''),
                        "reason": self._describe_loss_reason(session_entry),
                    })

        return losses

    @staticmethod
    def _describe_loss_reason(session_entry: Dict[str, Any]) -> str:
        """Build a human-readable reason string from whichever fields a
        given stage's incomplete_data.json entry happens to carry."""
        reason = session_entry.get('reason')
        missing = session_entry.get('missing_in_output') or session_entry.get('missing')
        if reason and missing:
            return f"{reason} (нет: {', '.join(missing)})"
        if reason:
            return reason
        if missing:
            return f"не хватает модальностей: {', '.join(missing)}"
        return "причина не указана в отчёте этапа"

    def discard_session(self, output_path: str, patient_id: str, session_id: str) -> None:
        """Mark a session as intentionally skipped by the doctor. Still
        returned by get_incomplete_patients() (with status "discarded") as
        an audit-trail record that it was reviewed and rejected — no data
        is deleted."""
        # Same validation as relabel_series — patient_id/session_id are API path
        # parameters (not sanitized by FastAPI beyond excluding '/'). This method
        # only does a dict lookup (no path construction), so the risk is lower,
        # but validating consistently keeps the invariant obvious at every call site.
        if not _BIDS_PATIENT_ID_PATTERN.match(patient_id):
            raise ValueError(f"Invalid patient_id: {patient_id!r}")
        if not _BIDS_SESSION_ID_PATTERN.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")

        mapping_file = self._dataset_mapping_path(output_path)
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)

        session_data = mapping_data['patients'][patient_id]['sessions'][session_id]
        session_data['status'] = 'discarded'
        session_data['manually_reviewed'] = True

        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, indent=2, ensure_ascii=False)

    def merge_sessions(
        self, output_path: str, patient_id: str,
        primary_session_id: str, donor_session_id: str,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Pull a donor session's series (both currently-assigned and its own
        leftover excluded_series) into the primary session's excluded_series
        pool as candidates, tagged reason="from_other_session". The doctor
        then assigns them through the existing relabel_series flow — this
        method does no file copying or anonymization itself, since every
        series already carries its original_path back to the raw DICOM
        source, which relabel_series already knows how to re-copy+anonymize.

        The donor session becomes a permanent 'merged' audit-trail entry
        (like 'discarded', but semantically distinct — merged means
        consolidated into another session, not skipped) pointing at
        primary_session_id via merged_into_session_id. No physical files
        are touched or deleted.

        Returns:
            Dict with status, primary_session_id, donor_session_id, and
            pulled_series (how many new candidates were added — 0 if
            merging again after everything was already pulled).

        Raises:
            ValueError if patient_id/primary_session_id/donor_session_id
            are malformed, or primary and donor are the same session.
        """
        if not _BIDS_PATIENT_ID_PATTERN.match(patient_id):
            raise ValueError(f"Invalid patient_id: {patient_id!r}")
        if not _BIDS_SESSION_ID_PATTERN.match(primary_session_id):
            raise ValueError(f"Invalid primary_session_id: {primary_session_id!r}")
        if not _BIDS_SESSION_ID_PATTERN.match(donor_session_id):
            raise ValueError(f"Invalid donor_session_id: {donor_session_id!r}")
        if primary_session_id == donor_session_id:
            raise ValueError("primary_session_id and donor_session_id must be different")

        mapping_file = self._dataset_mapping_path(output_path)
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)

        sessions = mapping_data['patients'][patient_id]['sessions']
        primary_session_data = sessions[primary_session_id]
        donor_session_data = sessions[donor_session_id]

        primary_session_data.setdefault('excluded_series', [])
        existing_paths = {u['original_path'] for u in primary_session_data['excluded_series']}

        pulled = 0
        for modality, series_info in donor_session_data.get('series', {}).items():
            if series_info['original_path'] in existing_paths:
                continue
            primary_session_data['excluded_series'].append({
                'original_path': series_info['original_path'],
                'series_description': series_info['series_description'],
                'slice_count': series_info['slice_count'],
                'detected_modality': modality,
                'reason': 'from_other_session',
            })
            existing_paths.add(series_info['original_path'])
            pulled += 1

        for entry in donor_session_data.get('excluded_series', []):
            if entry['original_path'] in existing_paths:
                continue
            primary_session_data['excluded_series'].append({
                'original_path': entry['original_path'],
                'series_description': entry['series_description'],
                'slice_count': entry['slice_count'],
                'detected_modality': entry.get('detected_modality'),
                'reason': 'from_other_session',
            })
            existing_paths.add(entry['original_path'])
            pulled += 1

        donor_session_data['status'] = 'merged'
        donor_session_data['merged_into_session_id'] = primary_session_id
        donor_session_data['merged_at_run_id'] = run_id

        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, indent=2, ensure_ascii=False)

        return {
            'status': 'merged',
            'primary_session_id': primary_session_id,
            'donor_session_id': donor_session_id,
            'pulled_series': pulled,
        }

    def relabel_series(
        self,
        output_path: str,
        patient_id: str,
        session_id: str,
        original_path: str,
        modality: str,
        lesion_type: str = 'glioblastoma',
    ) -> Dict[str, Any]:
        """
        Manually assign a modality to a series the automatic detector
        couldn't classify (piece B's excluded_series). Copies it into
        the correct BIDS location, updates dataset_mapping.json, and moves
        the whole session out of _incomplete/ into the main tree if this
        was the last missing modality. If the target modality slot is
        already occupied, this replaces it — the previous occupant is
        preserved in excluded_series rather than discarded.

        Returns:
            Dict with the updated session's "status" and "available" modalities.

        Raises:
            ValueError if patient_id/session_id/modality are malformed, or if the
            patient/session/series isn't found in dataset_mapping.json.
        """
        # Validate BEFORE any path construction — patient_id/session_id come from
        # the API path and are not sanitized beyond FastAPI excluding '/'; a bare
        # ".." segment would otherwise reach the shutil.move()/Path() calls below.
        if not _BIDS_PATIENT_ID_PATTERN.match(patient_id):
            raise ValueError(f"Invalid patient_id: {patient_id!r}")
        if not _BIDS_SESSION_ID_PATTERN.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        if modality not in MODALITY_BIDS_SUFFIX:
            raise ValueError(
                f"Invalid modality: {modality!r} (must be one of {sorted(MODALITY_BIDS_SUFFIX)})"
            )

        mapping_file = self._dataset_mapping_path(output_path)
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)

        session_data = mapping_data['patients'][patient_id]['sessions'][session_id]

        excluded = session_data.get('excluded_series', [])
        matches = [u for u in excluded if u['original_path'] == original_path]
        if not matches:
            raise ValueError(
                f"No excluded series with original_path={original_path!r} "
                f"in {patient_id}/{session_id}"
            )
        series_entry = matches[0]

        bids_dir = Path(output_path) / "bids_organized"
        was_incomplete = session_data.get('status') == 'incomplete'
        current_root = (bids_dir / "_incomplete") if was_incomplete else bids_dir
        target_dir = current_root / patient_id / session_id / "anat" / modality
        target_dir.mkdir(parents=True, exist_ok=True)

        # Replacing an already-filled slot: target_dir holds the previous
        # occupant's files under the same deterministic naming scheme
        # (..._0001.dcm, _0002.dcm, ...) that copy_and_anonymize_series is
        # about to reuse. Without clearing first, a replacement with FEWER
        # files than the previous occupant only overwrites the first N —
        # the old occupant's tail files survive, so the modality directory
        # ends up holding a silent mix of two different series while
        # dataset_mapping.json reports it as a single, complete one. Clear
        # unconditionally (a no-op for the fill case, where target_dir is
        # freshly created and already empty).
        for stale_file in target_dir.iterdir():
            if stale_file.is_file():
                stale_file.unlink()

        metadata_extractor = self._build_metadata_extractor()
        if metadata_extractor is None:
            raise ValueError(
                "Anonymization config (configs/dicom_tags.yaml) not found — "
                "refusing to copy patient DICOM data without anonymizing it"
            )

        source_files = find_dicom_files(Path(original_path))
        copied = copy_and_anonymize_series(
            source_files, target_dir, patient_id, session_id, modality,
            metadata_extractor=metadata_extractor, logger=logger,
        )
        if copied != len(source_files):
            # Partial/failed copy — do NOT touch session_data, recompute status,
            # move the session directory, or write the mapping file back. Silently
            # accepting this would let a session with fewer files than expected
            # flow downstream to segmentation as "complete" (the exact failure
            # mode this incomplete-patient feature exists to prevent).
            raise ValueError(
                f"Copy failed: only {copied}/{len(source_files)} files copied for "
                f"{patient_id}/{session_id}/{modality} (source: {original_path})"
            )

        # Remove the newly-chosen series from the excluded pool.
        remaining_excluded = [u for u in excluded if u['original_path'] != original_path]

        # If modality was already occupied, its previous occupant is not
        # discarded — bumped back into excluded_series so the doctor can
        # switch back later. This is what makes relabel a genuine replace,
        # not just a fill-the-empty-slot operation.
        previous = session_data['series'].get(modality)
        if previous is not None:
            remaining_excluded.append({
                'original_path': previous['original_path'],
                'series_description': previous['series_description'],
                'slice_count': previous['slice_count'],
                'detected_modality': modality,
                'reason': 'replaced_by_manual_relabel',
            })

        session_data['excluded_series'] = remaining_excluded
        session_data['series'][modality] = {
            'original_path': original_path,
            'slice_count': len(source_files),
            'series_description': series_entry['series_description'],
        }

        # Recompute completeness — same lesion-type-aware required set as
        # CompletenessChecker.check_session() in 01_reorganize_folders.py
        # (piece B), not a hardcoded glioblastoma-only set — MS requires
        # t1/t2/t2fl, no t1c.
        try:
            required = set(load_lesion_type_config(lesion_type)['required_modalities'])
        except KeyError:
            required = {'t1', 't1c', 't2', 't2fl'}
        is_complete = required.issubset(session_data['series'].keys())
        session_data['status'] = 'complete' if is_complete else 'incomplete'
        session_data['manually_reviewed'] = True

        # If now complete and it was previously under _incomplete/, move the whole session
        if is_complete and was_incomplete:
            source_session_dir = bids_dir / "_incomplete" / patient_id / session_id
            target_session_dir = bids_dir / patient_id / session_id
            target_session_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source_session_dir), str(target_session_dir))
            # Clean up now-empty _incomplete/<patient_id> if this was its only session
            parent_dir = bids_dir / "_incomplete" / patient_id
            if parent_dir.exists() and not any(parent_dir.iterdir()):
                parent_dir.rmdir()

        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, indent=2, ensure_ascii=False)

        return {
            'status': session_data['status'],
            'available': sorted(session_data['series'].keys()),
        }

    def apply_assignment(
        self,
        output_path: str,
        patient_id: str,
        session_id: str,
        assignments: Dict[str, str],
        lesion_type: str = 'glioblastoma',
    ) -> Dict[str, Any]:
        """Apply a desired modality set to a session, all at once.

        Takes the FINAL set the doctor wants, not a list of operations, so
        the whole thing can be checked before a single file is written and
        the order edits were made in cannot change the outcome.

        dataset_mapping.json is written exactly once, at the end. If any copy
        fails it is not written at all, so the file every stage reads either
        describes the new set completely or is untouched.
        """
        from session_assignment import plan_changes, validate

        if not _BIDS_PATIENT_ID_PATTERN.match(patient_id):
            raise ValueError(f"Invalid patient_id: {patient_id!r}")
        if not _BIDS_SESSION_ID_PATTERN.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")

        mapping_file = self._dataset_mapping_path(output_path)
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)

        try:
            session_data = mapping_data['patients'][patient_id]['sessions'][session_id]
        except KeyError:
            raise ValueError(f"No such session: {patient_id}/{session_id}")

        try:
            required = list(load_lesion_type_config(lesion_type)['required_modalities'])
        except KeyError:
            required = ['t1', 't1c', 't2', 't2fl']

        # Everything that can be judged without touching the disk, judged now.
        validate(session_data, assignments, required)
        changes = plan_changes(session_data, assignments)

        bids_dir = Path(output_path) / "bids_organized"
        was_incomplete = session_data.get('status') == 'incomplete'
        current_root = (bids_dir / "_incomplete") if was_incomplete else bids_dir

        series = session_data.setdefault('series', {})
        excluded = list(session_data.get('excluded_series', []))

        def _to_excluded(modality: str, entry: Dict[str, Any], reason: str):
            excluded.append({
                'original_path': (entry or {}).get('original_path', ''),
                'series_description': (entry or {}).get('series_description', ''),
                'slice_count': (entry or {}).get('slice_count', 0),
                'detected_modality': modality,
                'reason': reason,
            })

        for modality in changes.clear:
            _to_excluded(modality, series.pop(modality), 'cleared_by_doctor')
            stale_dir = current_root / patient_id / session_id / "anat" / modality
            if stale_dir.is_dir():
                shutil.rmtree(stale_dir)

        for modality, original_path in changes.assign.items():
            source_entry = next(
                (e for e in excluded if e['original_path'] == original_path), None
            )
            target_dir = current_root / patient_id / session_id / "anat" / modality
            target_dir.mkdir(parents=True, exist_ok=True)
            # Clear first: a replacement with FEWER files than the previous
            # occupant would otherwise overwrite only the first N and leave
            # the old tail behind, so the directory would silently hold a mix
            # of two series while the mapping calls it one.
            for stale_file in target_dir.iterdir():
                if stale_file.is_file():
                    stale_file.unlink()

            metadata_extractor = self._build_metadata_extractor()
            if metadata_extractor is None:
                raise ValueError(
                    "Anonymization config (configs/dicom_tags.yaml) not found — "
                    "refusing to copy patient DICOM data without anonymizing it"
                )
            source_files = find_dicom_files(Path(original_path))
            copied = copy_and_anonymize_series(
                source_files, target_dir, patient_id, session_id, modality,
                metadata_extractor=metadata_extractor, logger=logger,
            )
            if copied != len(source_files):
                raise ValueError(
                    f"Copy failed: only {copied}/{len(source_files)} files copied "
                    f"for {patient_id}/{session_id}/{modality} (source: {original_path})"
                )

            previous = series.get(modality)
            if previous is not None:
                _to_excluded(modality, previous, 'replaced_by_manual_relabel')
            excluded = [e for e in excluded if e['original_path'] != original_path]
            series[modality] = {
                'original_path': original_path,
                'slice_count': len(source_files),
                'series_description': (source_entry or {}).get(
                    'series_description', ''),
            }

        session_data['excluded_series'] = excluded
        is_complete = set(required).issubset(series.keys())
        session_data['status'] = 'complete' if is_complete else 'incomplete'
        session_data['manually_reviewed'] = True
        if not changes.is_empty():
            session_data['needs_reprocess'] = True

        # Move the session between _incomplete/ and the main tree if its
        # completeness flipped. Only the incomplete -> complete direction
        # existed before; clearing a modality needs the other one.
        session_src = current_root / patient_id / session_id
        target_root = bids_dir if is_complete else (bids_dir / "_incomplete")
        session_dst = target_root / patient_id / session_id
        if session_src != session_dst and session_src.is_dir():
            session_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(session_src), str(session_dst))
            leftover = current_root / patient_id
            if leftover.is_dir() and not any(leftover.iterdir()):
                leftover.rmdir()

        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, indent=2, ensure_ascii=False)

        return {
            'status': session_data['status'],
            'selected': [
                {
                    'modality': m,
                    'series_description': (series[m] or {}).get('series_description', ''),
                    'original_path': (series[m] or {}).get('original_path', ''),
                    'slice_count': (series[m] or {}).get('slice_count', 0),
                }
                for m in sorted(required) if m in series
            ],
            'excluded_series': excluded,
            'needs_reprocess': bool(session_data.get('needs_reprocess')),
        }

    def get_segmask_label_path(self, output_path: str, subject_id: str, session_id: str) -> Optional[Path]:
        """
        Locate the per-lesion labeled mask (*_segmask_labels.nii.gz) Stage 08
        writes for a specific MS session — used for cross-session lesion diffing.

        Args:
            output_path: pipeline run's output directory.
            subject_id: BIDS subject, e.g. "sub-001".
            session_id: BIDS session, e.g. "ses-001".
        """
        seg_dir = Path(output_path) / "segmentation" / subject_id / session_id / "anat" / "multiple_sclerosis"
        if not seg_dir.exists():
            return None
        matches = list(seg_dir.glob("*_segmask_labels.nii.gz"))
        return matches[0] if matches else None

    def get_preprocessed_reference_path(
        self, output_path: str, subject_id: str, session_id: str, modality: str = "t1"
    ) -> Optional[Path]:
        """Locate a session's preprocessed (atlas-space, skull-stripped) reference
        image — used to assess inter-session co-registration for the diff guardrail.

        Path: preprocessed/sub-XXX/ses-XXX/anat/sub-XXX_ses-XXX_<modality>.nii.gz
        """
        prep_path = (
            Path(output_path) / "preprocessed" / subject_id / session_id / "anat"
            / f"{subject_id}_{session_id}_{modality}.nii.gz"
        )
        return prep_path if prep_path.exists() else None

    def get_lesion_stats_reports(self, output_path: str) -> Optional[List[Dict[str, Any]]]:
        """
        Read lesion_stats_report.json files produced by Stage 08 for MS cases.
        Pattern: segmentation/**/*_lesion_stats_report.json
        """
        seg_dir = Path(output_path) / "segmentation"
        if not seg_dir.exists():
            return None

        report_files = list(seg_dir.rglob("*_lesion_stats_report.json"))
        if not report_files:
            return None

        reports = []
        for report_file in report_files:
            try:
                with open(report_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                reports.append(data)
                logger.info(f"Lesion stats loaded: {report_file.name}")
            except Exception as e:
                logger.error(f"Failed to read {report_file}: {e}")

        return reports or None

    def get_patient_map(self, output_path: str) -> Dict[str, str]:
        """
        Read Stage 01's mapping of BIDS subject → original patient id.

        Source: bids_organized/dataset_mapping.json, always written by Stage 01
        regardless of Kappa (so this works in the pure clinical flow). Used by the
        clinical UI to show the real patient behind "sub-001"; deliberately NOT
        sent to Kappa, where the expert flow stays anonymous.

        Returns:
            {"sub-001": "P000915", ...}; empty dict if the mapping is absent.
        """
        mapping_file = Path(output_path) / "bids_organized" / "dataset_mapping.json"
        if not mapping_file.exists():
            return {}
        try:
            with open(mapping_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read patient map {mapping_file}: {e}")
            return {}

        patients = data.get("patients", {})
        # Stage 01 stores {"sub-001": {"original_id": "P000915", ...}}.
        return {
            bids_id: info.get("original_id", "")
            for bids_id, info in patients.items()
            if isinstance(info, dict)
        }

    def runtime_config_path(self, run_id: str) -> Path:
        """Where this run's runtime config lives."""
        return self.pipeline_root / "runtime_configs" / f"config_{run_id}.yaml"

    def cleanup_runtime_config(self, run_id: str, keep_for_debug: bool = False,
                               keep_as_snapshot: bool = False):
        """
        Remove a run's runtime config.

        keep_as_snapshot: retain it because the run was stopped and may be
        resumed — resume compares these settings against the current ones to
        catch a configuration change between the two halves of the work.
        """
        if keep_for_debug or keep_as_snapshot:
            return

        config_path = self.runtime_config_path(run_id)
        if config_path.exists():
            try:
                config_path.unlink()
                logger.info(f"Runtime конфиг удалён: {config_path}")
            except Exception as e:
                logger.warning(f"Не удалось удалить runtime конфиг: {e}")
