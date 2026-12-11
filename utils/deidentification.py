"""Independent de-identification check of a formed BIDS study.

Acceptance protocol, table 3, step 3: "проверить наличие персональных
данных в метаданных исследования, сформированных ПК".

The watch list here is deliberately NOT read from configs/dicom_tags.yaml.
A tag missing from that config is invisible to the anonymiser, and if the
checker read the same list it would be invisible to the check too — the
check would confirm itself. This list comes from DICOM PS3.15 E.1 (Basic
Application Level Confidentiality Profile), narrowed to the attributes that
actually occur in MR studies.

Reads headers only (`stop_before_pixels`), so scanning a whole patient is
a matter of seconds and can be triggered live in front of a reviewer.
"""
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pydicom

logger = logging.getLogger(__name__)

# (group, element, name, is_pseudonym_target)
#
# A pseudonym target is a tag the pipeline fills with "sub-XXX" instead of
# deleting: a value there is expected, and only a value that is NOT a
# pseudonym counts as a violation.
IDENTIFYING_TAGS: List[Tuple[int, int, str, bool]] = [
    (0x0010, 0x0010, "PatientName", True),
    (0x0010, 0x0020, "PatientID", True),
    (0x0010, 0x0021, "IssuerOfPatientID", False),
    (0x0010, 0x0030, "PatientBirthDate", False),
    (0x0010, 0x0032, "PatientBirthTime", False),
    (0x0010, 0x0040, "PatientSex", False),
    (0x0010, 0x1000, "OtherPatientIDs", False),
    (0x0010, 0x1001, "OtherPatientNames", False),
    (0x0010, 0x1010, "PatientAge", False),
    (0x0010, 0x1040, "PatientAddress", False),
    (0x0010, 0x2154, "PatientTelephoneNumbers", False),
    (0x0010, 0x21B0, "AdditionalPatientHistory", False),
    (0x0010, 0x4000, "PatientComments", False),
    (0x0008, 0x0050, "AccessionNumber", False),
    (0x0008, 0x0080, "InstitutionName", False),
    (0x0008, 0x0081, "InstitutionAddress", False),
    (0x0008, 0x0090, "ReferringPhysicianName", False),
    (0x0008, 0x1048, "PhysiciansOfRecord", False),
    (0x0008, 0x1050, "PerformingPhysicianName", False),
    (0x0008, 0x1070, "OperatorsName", False),
    (0x0018, 0x1000, "DeviceSerialNumber", False),
    (0x0032, 0x1032, "RequestingPhysician", False),
    (0x0032, 0x1060, "RequestedProcedureDescription", False),
    (0x0038, 0x0010, "AdmissionID", False),
    (0x0038, 0x0300, "CurrentPatientLocation", False),
    (0x0038, 0x0500, "PatientState", False),
]

# Деперсонализированный идентификатор, который пайплайн пишет вместо ФИО
# и больничного номера.
PSEUDONYM_PATTERN = r"^sub-[A-Za-z0-9.-]+$"


def _files_to_scan(root: Path, limit_per_dir: Optional[int]):
    """Every .dcm under `root`, or the first few of each directory.

    A whole 500-patient run is ~440k files; re-reading all of them on every
    pipeline run would cost minutes for no extra certainty, since every file
    of a series goes through the same de-identification call. Sampling is
    for the report the stage writes; the on-demand check scans everything.
    """
    if not root.is_dir():
        return
    if limit_per_dir is None:
        yield from sorted(root.rglob("*.dcm"))
        return
    for directory in sorted({p.parent for p in root.rglob("*.dcm")}):
        yield from sorted(directory.glob("*.dcm"))[:limit_per_dir]


def scan_tree(root: Union[str, Path],
              pseudonym_pattern: str = PSEUDONYM_PATTERN,
              limit_per_dir: Optional[int] = None) -> Dict[str, Any]:
    """Scan a formed BIDS tree, where every copy is named `*.dcm`."""
    root = Path(root)
    return scan_files(_files_to_scan(root, limit_per_dir), root=root,
                      pseudonym_pattern=pseudonym_pattern,
                      limit_per_dir=limit_per_dir)


def scan_files(files, root: Optional[Path] = None,
               pseudonym_pattern: str = PSEUDONYM_PATTERN,
               limit_per_dir: Optional[int] = None) -> Dict[str, Any]:
    """Count, per identifying tag, how many files still carry a value.

    Takes a file list rather than a directory, because the SOURCE side has
    DICOM without a `.dcm` extension (KI-029) and is discovered by
    `utils.dicom_file_ops.find_dicom_files`, not by globbing.

    Returns a report with `violations_total` == 0 when the files are clean.
    `checked` is False when there was nothing to scan — zero files is "no
    data to check", which must never read as "the check passed".
    """
    pseudonym = re.compile(pseudonym_pattern)

    counters = {name: {"present": 0, "with_value": 0, "violations": 0}
                for _, _, name, _ in IDENTIFYING_TAGS}
    files_checked = 0
    files_unreadable = 0
    examples: Dict[str, str] = {}

    for path in files:
        path = Path(path)
        try:
            dataset = pydicom.dcmread(str(path), stop_before_pixels=True,
                                      force=False)
        except Exception:  # noqa: BLE001 — pydicom raises various on garbage
            files_unreadable += 1
            continue
        files_checked += 1

        for group, element, name, is_pseudonym_target in IDENTIFYING_TAGS:
            if (group, element) not in dataset:
                continue
            counters[name]["present"] += 1
            value = str(dataset[(group, element)].value or "").strip()
            if not value:
                continue
            counters[name]["with_value"] += 1
            if is_pseudonym_target and pseudonym.match(value):
                continue
            counters[name]["violations"] += 1
            # Один пример на тег, чтобы оператор знал, где смотреть. Само
            # значение не сохраняется: это и есть персональные данные.
            try:
                shown = str(path.relative_to(root)) if root else path.name
            except ValueError:
                shown = path.name
            examples.setdefault(name, shown)

    tags = [
        {
            "tag": f"({group:04X},{element:04X})",
            "name": name,
            "pseudonym_target": is_pseudonym_target,
            "example_file": examples.get(name),
            **counters[name],
        }
        for group, element, name, is_pseudonym_target in IDENTIFYING_TAGS
    ]
    return {
        "checked": files_checked > 0,
        # Выборочный отчёт обязан себя называть: иначе «проверено 12 файлов»
        # прочитается как «проверены все».
        "sampled": limit_per_dir is not None,
        "files_per_directory": limit_per_dir,
        "files_checked": files_checked,
        "files_unreadable": files_unreadable,
        "violations_total": sum(t["violations"] for t in tags),
        "pseudonym_pattern": pseudonym_pattern,
        "tags": tags,
    }


def summarize(report: Dict[str, Any]) -> str:
    """One line for a stage log."""
    if not report.get("checked"):
        return "Деперсонализация: проверять нечего, файлов не найдено"
    violations = report["violations_total"]
    if violations == 0:
        return (f"Деперсонализация: проверено файлов {report['files_checked']}, "
                f"персональных данных не найдено")
    offenders = ", ".join(t["name"] for t in report["tags"] if t["violations"])
    return (f"Деперсонализация: проверено файлов {report['files_checked']}, "
            f"НАЙДЕНЫ персональные данные в тегах: {offenders}")


def sample_per_directory(files, limit: int = 1) -> List[Path]:
    """First `limit` files of each directory, order stable.

    Used for the SOURCE side of the before/after table: one file per series
    is plenty for contrast, and the source of a 500-patient run holds
    hundreds of thousands of files.
    """
    taken: Dict[str, int] = {}
    chosen: List[Path] = []
    for path in sorted(Path(f) for f in files):
        parent = str(path.parent)
        if taken.get(parent, 0) >= limit:
            continue
        taken[parent] = taken.get(parent, 0) + 1
        chosen.append(path)
    return chosen
