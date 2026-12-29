"""The benchmark's input must be what stage 05 hands its stripper, exactly.

Since 2026-10-14 the pipeline strips **before** registration, so the volume a
stripper sees is native: reoriented, then N4-corrected on a copy no finer than
`max_registration_spacing_mm`. No atlas-space volume exists at that moment.

Stage 05 deletes both intermediates when it finishes each subject (`cleanup`
removes `temp_reoriented/<subject>` and `temp_bias_corrected/<subject>`
unconditionally), so the benchmark cannot take them from a run — it has to
reproduce them. That is the same arrangement `atlas_space.py` already uses for
the resample, and the reason both call production functions rather than copies
of their logic.

What must not drift:
  * the **orientation** comes from the live config (`LAS` on both machines),
    not from `process_subject_reorient`'s own default of `LPS`;
  * N4 runs with `max_spacing_mm` from the registration params, so a thin axis
    is coarsened to 1 mm and a thick one is left alone. Refining a coarse axis
    would move the mask relative to production.
"""
import nibabel as nib
import numpy as np
import pytest
import yaml

import native_space


def _write_nifti(path, shape=(16, 16, 8), zooms=(1.0, 1.0, 5.0)):
    """A small volume with a stated grid; content is irrelevant to geometry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([*zooms, 1.0])
    data = np.random.default_rng(0).random(shape).astype(np.float32) * 100
    img = nib.Nifti1Image(data, affine)
    img.header.set_zooms(zooms)
    nib.save(img, str(path))
    return path


def _run_dir(tmp_path, subject="sub-001", session="ses-001", **kwargs):
    """A stage 03 output tree holding one subject's t1."""
    anat = tmp_path / "run" / "nifti" / subject / session / "anat"
    _write_nifti(anat / f"{subject}_{session}_t1.nii.gz", **kwargs)
    return tmp_path / "run"


def _config(tmp_path, orientation="LAS", max_spacing=1.0):
    """A preprocessing config shaped like the live one."""
    cfg = {"steps": [
        {"name": "reorient", "enabled": True,
         "params": {"target_orientation": orientation}},
        {"name": "bias_correction", "enabled": True,
         "params": {"shrink_factor": 4, "n_iterations": [50, 50, 50, 50],
                    "convergence_threshold": 0.001,
                    "use_for_registration_only": True}},
        {"name": "registration", "enabled": True,
         "params": {"max_registration_spacing_mm": max_spacing}},
    ]}
    path = tmp_path / "preprocessing_config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


class TestGrid:
    def test_an_axis_already_coarser_than_the_limit_keeps_its_spacing(self, tmp_path):
        """Production N4 runs with max_spacing_mm = 1.0: a 5 mm slice stays
        5 mm, a finer in-plane axis is coarsened to 1 mm. Refining the coarse
        axis would hand the stripper a different volume than production does.
        """
        run = _run_dir(tmp_path, zooms=(0.5, 0.5, 5.0))

        head = native_space.native_head(
            run, "sub-001", "ses-001", tmp_path / "heads", _config(tmp_path))

        zooms = nib.load(str(head)).header.get_zooms()[:3]
        assert zooms == pytest.approx((1.0, 1.0, 5.0), abs=1e-3)


class TestConfigIsTheSourceOfTruth:
    def test_the_orientation_comes_from_the_config_not_the_function_default(
            self, tmp_path):
        """`process_subject_reorient` defaults to LPS; both machines run LAS.
        Taking the default would silently flip an axis against production."""
        run = _run_dir(tmp_path)
        seen = {}

        def fake_reorient(subject_dir, output_dir, modalities,
                          target_orientation="LPS"):
            seen["orientation"] = target_orientation
            out = output_dir / "sub-001" / "ses-001" / "anat"
            _write_nifti(out / "sub-001_ses-001_t1.nii.gz")
            return {"t1": {"success": True}}

        native_space.native_head(
            run, "sub-001", "ses-001", tmp_path / "heads",
            _config(tmp_path, orientation="LAS"), reorient=fake_reorient)

        assert seen["orientation"] == "LAS"


class TestSessionChoice:
    """A subject can hold several sessions; the manifest names none."""

    def test_the_first_session_in_sort_order_is_the_one_offered(self, tmp_path):
        """A silent "whichever" would make §4 impossible to re-derive."""
        run = tmp_path / "run"
        for session in ("ses-003", "ses-001", "ses-002"):
            _write_nifti(run / "nifti" / "sub-001" / session / "anat"
                         / f"sub-001_{session}_t1.nii.gz")

        assert native_space.sessions_of(run, "sub-001") == [
            "ses-001", "ses-002", "ses-003"]
        assert native_space.subjects_from_run(run) == [("sub-001", "ses-001")]

    def test_a_session_without_the_reference_modality_is_not_offered(self, tmp_path):
        """ses-001 holding only t2 must not be chosen for a t1 sweep."""
        run = tmp_path / "run"
        _write_nifti(run / "nifti" / "sub-001" / "ses-001" / "anat"
                     / "sub-001_ses-001_t2.nii.gz")
        _write_nifti(run / "nifti" / "sub-001" / "ses-002" / "anat"
                     / "sub-001_ses-002_t1.nii.gz")

        assert native_space.subjects_from_run(run) == [("sub-001", "ses-002")]

    def test_a_subject_with_no_usable_session_is_left_out_not_crashed_on(
            self, tmp_path):
        run = tmp_path / "run"
        _write_nifti(run / "nifti" / "sub-001" / "ses-001" / "anat"
                     / "sub-001_ses-001_t2.nii.gz")

        assert native_space.subjects_from_run(run) == []

    def test_a_run_with_no_nifti_directory_is_empty_not_an_error(self, tmp_path):
        """A run that failed before stage 03 must not take the sweep down."""
        assert native_space.subjects_from_run(tmp_path / "nowhere") == []


class TestReuse:
    def test_an_existing_head_is_not_rebuilt(self, tmp_path):
        """Building these is the slow part; only the first run should pay it."""
        run = _run_dir(tmp_path)
        heads = tmp_path / "heads"
        first = native_space.native_head(
            run, "sub-001", "ses-001", heads, _config(tmp_path))
        before = first.stat().st_mtime_ns

        def explode(**kwargs):
            raise AssertionError("пересобрал готовый объём")

        again = native_space.native_head(
            run, "sub-001", "ses-001", heads, _config(tmp_path),
            reorient=explode, bias_correct=explode)

        assert again == first
        assert again.stat().st_mtime_ns == before

    def test_a_missing_reference_modality_raises_with_the_path(self, tmp_path):
        """Naming the path turns 'nothing happened' into something findable."""
        run = _run_dir(tmp_path)

        with pytest.raises(FileNotFoundError, match="sub-002"):
            native_space.native_head(
                run, "sub-002", "ses-001", tmp_path / "heads", _config(tmp_path))

    def test_a_step_that_reports_failure_raises_rather_than_returning_a_path(
            self, tmp_path):
        """A head that silently does not exist would be measured as a tool
        failure on every tool at once."""
        run = _run_dir(tmp_path)

        def failing(**kwargs):
            return {"t1": {"success": False, "error": "так вышло"}}

        with pytest.raises(RuntimeError, match="так вышло"):
            native_space.native_head(
                run, "sub-001", "ses-001", tmp_path / "heads",
                _config(tmp_path), reorient=failing, bias_correct=failing)
