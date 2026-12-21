"""HTTP contracts for lobar overlays on real, synthetic NIfTI grids."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

import app as service
from lobar_overlay import OUTSIDE_ATLAS_INDEX

SUB = "sub-001"
SES = "ses-001"
NAME = f"{SUB}_{SES}_t1c"
LESION = f"/api/lesion-by-lobe/run?subject_id={SUB}&session_id={SES}"


@pytest.fixture
def overlay(tmp_path, monkeypatch):
    root = tmp_path
    (root / "configs").mkdir()
    (root / "configs/preprocessing_config.yaml").write_text("atlas: {name: SRI24}")
    real_root = Path(__file__).resolve().parents[1]
    mapping = real_root / "data/templates/lobar_atlas/lobar_mapping.json"
    (root / "configs/lobar_atlas_config.yaml").write_text(
        f"mapping_file: {mapping}\ntemplates: {{SRI24: {{file: atlas.nii.gz}}}}"
    )
    run = SimpleNamespace(run_id="run", output_path=str(root), current_stage=7,
                          lesion_type="glioblastoma", preprocessing_id="fixture")
    monkeypatch.setattr(service, "get_pipeline_run", lambda db, run_id: run if run_id == "run" else None)
    monkeypatch.setattr(service.settings, "pipeline_root", root)
    monkeypatch.setattr(service, "get_version_config", {"fixture": {"atlas": {"name": "SRI24"}}}.get)
    monkeypatch.setitem(service.app.dependency_overrides, service.get_db, lambda: None)
    atlas = np.zeros((13, 13, 13), dtype=np.uint8)
    atlas[2:11, 2:11, 2:11] = 1
    atlas[5, 5, 5:11] = [3, 8, 17, 22, 28, 2]
    nib.save(nib.Nifti1Image(atlas, np.eye(4)), root / "atlas.nii.gz")
    return TestClient(service.app), root


def _write_volume(root, stage, data, affine=None, suffix=""):
    path = root / stage / SUB / SES / "anat" / f"{NAME}{suffix}.nii.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.eye(4) if affine is None else affine), path)
    return path


def _prep(root, shape=(13, 13, 13), affine=None, suffix=""):
    return _write_volume(root, "preprocessed", np.zeros(shape, dtype=np.uint8), affine, suffix)


def _read_volume(response, tmp_path):
    assert response.status_code == 200, response.text
    path = tmp_path / "response.nii.gz"
    path.write_bytes(response.content)
    image = nib.load(path)
    return np.asarray(image.dataobj), image.affine


def test_atlas_returns_lobe_labels_and_registered_palette(overlay):
    client, root = overlay
    _prep(root)
    labels, _ = _read_volume(client.get("/api/lobar-atlas/run?style=fill"), root)
    palette = client.get("/api/lobar-atlas/palette")
    assert palette.status_code == 200
    assert [row["index"] for row in palette.json()] == [1, 2, 3, 4, 5, 6]
    assert set(np.unique(labels)) == {0, 1, 2, 3, 4, 5, 6}
    assert labels[5, 5, 5:11].tolist() == [1, 2, 3, 4, 5, 6]


def test_outline_is_default_and_fill_keeps_interior(overlay):
    client, root = overlay
    _prep(root)
    shell, _ = _read_volume(client.get("/api/lobar-atlas/run"), root)
    fill, _ = _read_volume(client.get("/api/lobar-atlas/run?style=fill"), root)
    assert shell[2:11, 4, 4].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert fill[2:11, 4, 4].tolist() == [1] * 9
    assert client.get("/api/lobar-atlas/run?style=invalid").status_code == 422


def test_outline_is_computed_after_resampling_to_the_selected_image(overlay):
    client, root = overlay
    _prep(root)
    affine = np.diag([2., 2., 2., 1.])
    image = _prep(root, shape=(7, 7, 7), affine=affine, suffix="_other")
    shell, actual = _read_volume(client.get(
        "/api/lobar-atlas/run", params={"filename": image.name}), root)
    np.testing.assert_array_equal(actual, affine)
    assert shell.shape == (7, 7, 7)
    assert shell[:, 2, 2].tolist() == [0, 1, 0, 0, 0, 1, 0]
    assert set(np.unique(shell)) == {0, 1}  # all five tiny lobes miss the coarse grid


def test_a_lesion_entirely_outside_the_atlas_is_marked_not_dropped(overlay):
    client, root = overlay
    _prep(root)
    mask = np.zeros((13, 13, 13), dtype=np.uint8)
    mask[0, 0, :3] = [1, 2, 4]
    _write_volume(root, "segmentation", mask, suffix="_segmask")
    labels, _ = _read_volume(client.get(LESION), root)
    assert np.count_nonzero(labels) == 3
    assert labels[0, 0, :3].tolist() == [OUTSIDE_ATLAS_INDEX] * 3


def test_lesion_overlay_preserves_mask_grid_and_limits_labels_to_the_mask(overlay):
    client, root = overlay
    _prep(root)
    mask = np.zeros((7, 7, 7), dtype=np.uint8)
    mask[1, 2, 2] = 4
    affine = np.diag([2., 2., 2., 1.])
    _write_volume(root, "segmentation", mask, affine, "_segmask")
    labels, actual = _read_volume(client.get(LESION), root)
    np.testing.assert_array_equal(actual, affine)
    assert np.count_nonzero(labels) == 1
    assert labels[1, 2, 2] == 1


def test_missing_preprocessed_files_and_mask_have_distinct_404s(overlay):
    client, root = overlay
    response = client.get("/api/lobar-atlas/run")
    assert response.status_code == 404 and "preprocessed" in response.json()["detail"].lower()
    no_prep = client.get(LESION)
    assert no_prep.status_code == 404 and "preprocessed" in no_prep.json()["detail"].lower()
    _prep(root)
    response = client.get(LESION)
    assert response.status_code == 404 and "mask" in response.json()["detail"].lower()


def test_nifti_files_carry_the_matching_session_report(overlay):
    client, root = overlay
    _prep(root)
    mask = _write_volume(root, "segmentation", np.zeros((13, 13, 13), dtype=np.uint8),
                         suffix="_segmask")
    lobes = {"frontal": {"total_volume_cm3": 3.125, "percent_of_lesion": 75.0}}
    mask.with_name(f"{NAME}_lobar_report.json").write_text(
        json.dumps({"mask_file": mask.name, "lobes": lobes})
    )
    response = client.get("/api/nifti-files/run")
    assert response.status_code == 200
    assert response.json()["files"][0]["lobar_report"]["lobes"] == lobes


def test_historical_run_uses_its_pinned_template(overlay, monkeypatch):
    client, root = overlay
    _prep(root)
    config_path = root / "configs/lobar_atlas_config.yaml"
    config_path.write_text(config_path.read_text().replace(
        "SRI24: {file: atlas.nii.gz}", "SRI24: {file: atlas.nii.gz}, other: {file: other.nii.gz}"
    ))
    alternate = np.full((13, 13, 13), 8, dtype=np.uint8)
    nib.save(nib.Nifti1Image(alternate, np.eye(4)), root / "other.nii.gz")
    run = service.get_pipeline_run(None, "run")
    run.preprocessing_id = "pinned"
    monkeypatch.setattr(service, "get_pipeline_run", lambda db, run_id: run)
    versions = {"pinned": {"atlas": {"name": "other"}}}
    monkeypatch.setattr(service, "get_version_config", versions.get)
    labels, _ = _read_volume(client.get("/api/lobar-atlas/run?style=fill"), root)
    assert np.unique(labels).tolist() == [2]


def test_lesion_lookup_does_not_fall_back_to_another_mask(overlay):
    client, root = overlay
    _prep(root)
    _write_volume(root, "segmentation", np.ones((13, 13, 13), dtype=np.uint8), suffix="_segmask")
    assert client.get(LESION + f"&mask_filename={NAME}_different_segmask.nii.gz").status_code == 404
    assert client.get(LESION.replace(SES, "ses-002")).status_code == 404


def test_unknown_template_never_falls_back_to_live_config(overlay, monkeypatch):
    client, root = overlay
    _prep(root)
    monkeypatch.setattr(service, "get_version_config", lambda _: None)
    monkeypatch.setattr(service, "preprocessing_snapshot_path", lambda _: root / "missing.yaml")
    response = client.get("/api/lobar-atlas/run")
    assert response.status_code == 404
    assert "шаблон" in response.json()["detail"].lower()


def test_saved_preprocessing_snapshot_can_resolve_a_missing_version(overlay, monkeypatch):
    client, root = overlay
    _prep(root)
    snapshot = root / "snapshot.yaml"
    snapshot.write_text("atlas: {name: SRI24}")
    run = service.get_pipeline_run(None, "run")
    run.preprocessing_id = service.compute_preprocessing_id(snapshot)
    monkeypatch.setattr(service, "get_version_config", lambda _: None)
    monkeypatch.setattr(service, "preprocessing_snapshot_path", lambda _: snapshot)
    assert client.get("/api/lobar-atlas/run").status_code == 200
    snapshot.write_text("atlas: {name: different}")
    assert "подтвердить" in client.get("/api/lobar-atlas/run").json()["detail"]


@pytest.mark.parametrize("recorded_grid_check", [False, True])
def test_shifted_legacy_mask_report_is_not_used_for_hover(overlay, recorded_grid_check):
    client, root = overlay
    _prep(root)
    affine = np.eye(4)
    affine[0, 3] = 1
    mask = _write_volume(root, "segmentation", np.zeros((13, 13, 13), dtype=np.uint8),
                         affine=affine, suffix="_segmask")
    report = {"lobes": {"frontal": {"total_volume_cm3": 3.125, "percent_of_lesion": 75}}}
    if recorded_grid_check:
        report.update(atlas_grid_checked=True, lesion_basis="tumor_core")
    mask.with_name(f"{NAME}_lobar_report.json").write_text(json.dumps(report))

    response = client.get("/api/nifti-files/run")
    assert response.status_code == 200
    hover = response.json()["files"][0]["lobar_report"]
    if recorded_grid_check:
        assert hover["lesion_basis"] == "tumor_core"
        assert hover["lobes"] == report["lobes"]
    else:
        assert hover is None


def test_a_broken_atlas_config_is_404_not_500(tmp_path, monkeypatch):
    """Отсутствующий или битый конфиг — «нет такого», а не «сломался сервер».

    Соседняя строка той же функции уже отдаёт 404 на отсутствующий файл
    соответствия; FileNotFoundError и KeyError пролетали мимо и становились
    голыми пятисотками.
    """
    import app as app_module

    monkeypatch.setattr(app_module.settings, "pipeline_root", tmp_path)

    with pytest.raises(HTTPException) as excinfo:
        app_module._lobar_config()

    assert excinfo.value.status_code == 404
