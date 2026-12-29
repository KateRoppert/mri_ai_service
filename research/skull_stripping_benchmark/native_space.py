#!/usr/bin/env python3
"""Rebuild the native volume stage 05 hands its stripper.

Since 2026-10-14 the pipeline's default is `skull_stripping.position:
before_registration` (the experiment of 2026-10-07): stripping happens in
native space and the registration that follows is brain-to-brain against a
brain template. So what a stripper actually sees is a native volume —
reoriented, then N4-corrected on a copy no finer than
`max_registration_spacing_mm` — and no atlas-space volume exists at that point
at all.

Stage 05 deletes both intermediates when it finishes a subject: `cleanup`
removes `temp_reoriented/<subject>` and `temp_bias_corrected/<subject>`
unconditionally. The benchmark therefore reproduces them, the same arrangement
`atlas_space.py` uses for the resample — and, like it, by calling the
production functions rather than copying their logic.

Both parameters come from the live `preprocessing_config.yaml`, never from a
function default: the reorient default is `LPS` while both working machines run
`LAS`, and an orientation taken from the default would flip an axis against
production without saying so.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _entry in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocessing_config.yaml"


def _step_params(config_path: Path, name: str) -> Dict:
    """One step's `params` block from the preprocessing config."""
    config = yaml.safe_load(Path(config_path).read_text())
    for step in config.get("steps", []):
        if step.get("name") == name:
            return dict(step.get("params", {}) or {})
    return {}


def sessions_of(run_dir: Path, subject: str, modality: str = "t1"):
    """Sessions of `subject` that carry `modality`, in sort order."""
    anat_root = Path(run_dir) / "nifti" / subject
    if not anat_root.is_dir():
        return []
    found = []
    for session_dir in sorted(p for p in anat_root.iterdir() if p.is_dir()):
        name = f"{subject}_{session_dir.name}_{modality}.nii.gz"
        if (session_dir / "anat" / name).exists():
            found.append(session_dir.name)
    return found


def native_head(run_dir: Path, subject: str, session: str, out_dir: Path,
                config_path: Path = DEFAULT_CONFIG, modality: str = "t1",
                reorient: Optional[Callable] = None,
                bias_correct: Optional[Callable] = None) -> Path:
    """The volume stage 05 would hand its stripper, written to `out_dir`.

    Reuses an existing head, like `prepare_head` does: building these is the
    slow part and only the first run should pay it.

    `reorient` and `bias_correct` are injection points for tests; production
    code leaves them unset and the stage's own functions are used.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out = out_dir / f"{subject}_{session}_{modality}.nii.gz"
    if out.exists():
        return out

    source = (run_dir / "nifti" / subject / session / "anat"
              / f"{subject}_{session}_{modality}.nii.gz")
    if not source.exists():
        raise FileNotFoundError(f"{subject}/{session}: нет {source}")

    if reorient is None or bias_correct is None:
        from preprocessing_steps.bias_correction import process_subject_bias_correction
        from preprocessing_steps.reorient import process_subject_reorient
        reorient = reorient or process_subject_reorient
        bias_correct = bias_correct or process_subject_bias_correction

    work = out_dir / ".work" / subject / session
    reoriented, corrected = work / "reoriented", work / "bias_corrected"

    reorient_params = _step_params(config_path, "reorient")
    result = reorient(
        subject_dir=source.parent,
        output_dir=reoriented,
        modalities=[modality],
        target_orientation=reorient_params.get("target_orientation", "LAS"),
    )
    if not result.get(modality, {}).get("success"):
        raise RuntimeError(
            f"{subject}/{session}: reorient не удался — "
            f"{result.get(modality, {}).get('error')}")

    # The N4 output feeds registration only, so production runs it on a copy
    # no finer than this; a thin axis is coarsened, a thick one left alone.
    max_spacing = _step_params(config_path, "registration").get(
        "max_registration_spacing_mm", 1.0)
    result = bias_correct(
        subject_dir=reoriented / subject / session / "anat",
        output_dir=corrected,
        modalities=[modality],
        params=_step_params(config_path, "bias_correction"),
        temp_dir=corrected,
        max_spacing_mm=max_spacing,
    )
    if not result.get(modality, {}).get("success"):
        raise RuntimeError(
            f"{subject}/{session}: N4 не удался — "
            f"{result.get(modality, {}).get('error')}")

    produced = (corrected / subject / session / "anat"
                / f"{subject}_{session}_{modality}.nii.gz")
    if not produced.exists():
        raise RuntimeError(f"{subject}/{session}: N4 отчитался об успехе, "
                           f"но файла нет: {produced}")

    out.parent.mkdir(parents=True, exist_ok=True)
    produced.replace(out)
    return out


def subjects_from_run(run_dir: Path, modality: str = "t1"):
    """(subject, session) pairs of a run, one session per subject.

    The sweep measures one session per subject — the first in sort order — and
    which one it was goes into the CSV: a silent "whichever" would make §4
    impossible to re-derive.
    """
    nifti = Path(run_dir) / "nifti"
    if not nifti.is_dir():
        return []
    pairs: list[Tuple[str, str]] = []
    for subject_dir in sorted(p for p in nifti.iterdir() if p.is_dir()):
        sessions = sessions_of(run_dir, subject_dir.name, modality)
        if sessions:
            pairs.append((subject_dir.name, sessions[0]))
    return pairs
