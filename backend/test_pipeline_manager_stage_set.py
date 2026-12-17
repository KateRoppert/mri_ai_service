"""The disease, not the per-machine pipeline_config.yaml, chooses which stages run.

pipeline_config.yaml is uncommitted and differs between machines, so a
tuberculosis demo cannot depend on someone remembering to switch stages
off by hand. The registry's pipeline_stages list is applied when the
runtime config is built, including the resume path that copies a stopped
run's snapshot.
"""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from pipeline_manager import PipelineManager

_STAGE_KEYS = [
    "stage_01_reorganize",
    "stage_02_metadata",
    "stage_03_convert",
    "stage_04_quality",
    "stage_05_preprocessing",
    "stage_06_segmentation",
    "stage_07_inverse_transform",
    "stage_08_anatomical_analysis",
]


def _manager(tmp_path):
    """A manager whose template enables every stage, the failure the registry must override."""
    pm = PipelineManager()
    pm.pipeline_root = tmp_path
    template = {
        "general": {"root_input_dir": "/in", "root_output_dir": "/out"},
        "stages": {
            name: {"enabled": True, "script": f"scripts/{name}.py"}
            for name in _STAGE_KEYS
        },
    }
    pm.config_template = tmp_path / "pipeline_config.yaml"
    pm.config_template.write_text(
        yaml.dump(template), encoding="utf-8")
    return pm


def _load(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _runtime_config(tmp_path, lesion_type):
    pm = _manager(tmp_path)
    written = pm.create_runtime_config(
        "run-1", str(tmp_path / "in"), str(tmp_path / "out"),
        lesion_type=lesion_type,
    )
    return _load(written)


def _runtime_config_from_snapshot(tmp_path, lesion_type):
    pm = _manager(tmp_path)
    snapshot = tmp_path / "stopped.yaml"
    snapshot.write_text(pm.config_template.read_text(encoding="utf-8"), encoding="utf-8")
    written = pm.create_runtime_config_from_snapshot(
        "run-2", str(tmp_path / "in"), str(tmp_path / "out"),
        snapshot, lesion_type=lesion_type,
    )
    return _load(written)


def test_tuberculosis_enables_only_three_stages(tmp_path):
    cfg = _runtime_config(tmp_path, lesion_type="tuberculosis")
    enabled = [name for name, stage in cfg["stages"].items() if stage["enabled"]]
    assert enabled == [
        "stage_01_reorganize",
        "stage_03_convert",
        "stage_06_segmentation",
    ]


def test_glioblastoma_stage_set_is_unchanged(tmp_path):
    cfg = _runtime_config(tmp_path, lesion_type="glioblastoma")
    assert cfg["stages"]["stage_05_preprocessing"]["enabled"] is True
    assert cfg["stages"]["stage_08_anatomical_analysis"]["enabled"] is True


def test_snapshot_path_applies_the_same_set(tmp_path):
    cfg = _runtime_config_from_snapshot(tmp_path, lesion_type="tuberculosis")
    assert cfg["stages"]["stage_05_preprocessing"]["enabled"] is False


@pytest.mark.parametrize("lesion, enabled, expected", [
    ("glioblastoma", False, False), ("glioblastoma", True, True),
    ("multiple_sclerosis", True, False), ("tuberculosis", True, False),
])
def test_optional_mgmt_requires_opt_in_on_start_and_resume(tmp_path, lesion, enabled, expected):
    pm = _manager(tmp_path)
    key = "stage_09_mgmt_status"
    template = _load(pm.config_template)
    template["stages"][key] = {"enabled": enabled, "script": "scripts/09_mgmt_status.py", "args": {}}
    pm.config_template.write_text(yaml.safe_dump(template))
    args = ("run", str(tmp_path / "in"), str(tmp_path / "out"))
    assert _load(pm.create_runtime_config(*args, lesion_type=lesion))["stages"][key]["enabled"] is expected
    snapshot = tmp_path / "stopped.yaml"
    snapshot.write_text(yaml.safe_dump(template))
    assert _load(pm.create_runtime_config_from_snapshot(
        *args, snapshot, lesion_type=lesion,
    ))["stages"][key]["enabled"] is expected
