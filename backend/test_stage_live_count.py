"""Живой счёт сессий по артефактам на диске.

Отчёт валидатора появляется в конце этапа, а счётчик должен расти, пока
этап идёт. Поэтому для идущего этапа сессии считаются прямо по файлам в
его каталоге — тем же правилом «сессия прошла, если есть все ожидаемые
артефакты».

Замер на прогоне в 500 пациентов: 0,02 с на этап, и числа совпадают с
теми, что потом напишет валидатор. Это то же измерение, взятое раньше, а
не второй источник правды.

Этапы 07 и 08 своих отчётов не пишут вовсе — для них живой счёт
единственный способ что-то показать.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pipeline_manager import PipelineManager

GBM = ["t1", "t1c", "t2", "t2fl"]


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _nifti_session(root: Path, sub: str, ses: str, modalities):
    for modality in modalities:
        _touch(root / "nifti" / sub / ses / "anat" / f"{sub}_{ses}_{modality}.nii.gz")


def _segmentation_session(root: Path, sub: str, ses: str, native=False, report=False):
    base = root / "segmentation" / sub / ses / "anat" / "glioblastoma"
    _touch(base / f"{sub}_{ses}_t1_segmask.nii.gz")
    if native:
        _touch(base / f"{sub}_{ses}_t1_segmask_native_t1.nii.gz")
    if report:
        _touch(base / f"{sub}_{ses}_t1_lobar_report.json")


def test_a_session_with_every_modality_counts_as_complete(tmp_path):
    _nifti_session(tmp_path, "sub-001", "ses-001", GBM)
    _nifti_session(tmp_path, "sub-002", "ses-001", GBM)
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 2, required_modalities=GBM)

    assert live["complete_sessions"] == 2
    assert live["seen_sessions"] == 2


def test_a_session_missing_a_modality_is_not_complete(tmp_path):
    """Каталог сессии есть, а томов три из четырёх — это потеря."""
    _nifti_session(tmp_path, "sub-001", "ses-001", GBM)
    _nifti_session(tmp_path, "sub-002", "ses-001", ["t1", "t2", "t2fl"])
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 2, required_modalities=GBM)

    assert live["complete_sessions"] == 1
    assert live["seen_sessions"] == 2


def test_the_required_set_follows_the_lesion_type(tmp_path):
    """У РС четвёртой модальности нет — три тома это полный набор."""
    _nifti_session(tmp_path, "sub-001", "ses-001", ["t1", "t2", "t2fl"])
    pm = PipelineManager()

    live = pm.count_live_sessions(
        str(tmp_path), 2, required_modalities=["t1", "t2", "t2fl"])

    assert live["complete_sessions"] == 1


def test_segmentation_counts_one_mask_per_session(tmp_path):
    """Здесь правило другое: четыре входа дают одну маску."""
    _segmentation_session(tmp_path, "sub-001", "ses-001")
    _segmentation_session(tmp_path, "sub-002", "ses-001")
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 5, required_modalities=GBM)

    assert live["complete_sessions"] == 2


def test_stage_seven_counts_native_masks(tmp_path):
    """У 07 и 08 отчётов валидатора нет — живой счёт единственный источник."""
    _segmentation_session(tmp_path, "sub-001", "ses-001", native=True)
    _segmentation_session(tmp_path, "sub-002", "ses-001", native=False)
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 6, required_modalities=GBM)

    assert live["complete_sessions"] == 1


def test_stage_eight_counts_reports(tmp_path):
    _segmentation_session(tmp_path, "sub-001", "ses-001", report=True)
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 7, required_modalities=GBM)

    assert live["complete_sessions"] == 1


def test_an_absent_directory_is_zero_not_an_error(tmp_path):
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 2, required_modalities=GBM)

    assert live["complete_sessions"] == 0
    assert live["seen_sessions"] == 0


def test_a_stage_without_a_rule_returns_nothing(tmp_path):
    """Лучше промолчать, чем показать ноль там, где считать нечем."""
    pm = PipelineManager()

    assert pm.count_live_sessions(str(tmp_path), 99, required_modalities=GBM) is None


def test_files_outside_a_session_are_ignored(tmp_path):
    """Отчёты этапов и прочее лежат рядом и сессиями не являются."""
    _nifti_session(tmp_path, "sub-001", "ses-001", GBM)
    _touch(tmp_path / "nifti" / "incomplete_data" / "03_convert_to_nifti_incomplete_data.json")
    pm = PipelineManager()

    live = pm.count_live_sessions(str(tmp_path), 2, required_modalities=GBM)

    assert live["seen_sessions"] == 1
