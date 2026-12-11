"""Этап 06 пишет вердикт, когда сервис вернул classification, и маску — когда mask_path.

Недоступный сервис не оставляет файл вердикта. Уже записанный вердикт
пропускается так же, как уже записанная маска.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

PROJ_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJ_ROOT / "scripts"
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

_spec = importlib.util.spec_from_file_location(
    "seg06_clf", SCRIPTS_DIR / "06_segmentation.py")
seg = importlib.util.module_from_spec(_spec)
sys.modules["seg06_clf"] = seg
_spec.loader.exec_module(seg)


def _run_stage_06(tmp_path, response, skip_existing=False):
    nifti = tmp_path / "nifti" / "sub-001" / "ses-001" / "anat"
    nifti.mkdir(parents=True)
    (nifti / "sub-001_ses-001_cxr.nii.gz").write_bytes(b"x")
    output = tmp_path / "segmentation"

    config_path = tmp_path / "segmentation_config.yaml"
    config_path.write_text(yaml.safe_dump({
        "segmentation": {
            "active_profile": "direct",
            "model_name": "unused",
            "modality_input_map": {"cxr": "cxr"},
            "profiles": {
                "direct": {
                    "connection_type": "direct",
                    "server_url": "http://service-tb-clf:5002",
                    "description": "test",
                }
            },
        }
    }), encoding="utf-8")
    registry_path = tmp_path / "services.yaml"
    registry_path.write_text(yaml.safe_dump({
        "services": {
            "tuberculosis": {
                "service_id": "tb-clf",
                "url": "http://service-tb-clf:5002",
                "enabled": True,
            }
        }
    }), encoding="utf-8")

    args = SimpleNamespace(
        input_dir=tmp_path / "nifti",
        output_dir=output,
        lesion_type="tuberculosis",
        config=config_path,
        max_concurrent=1,
        max_subjects=None,
        benchmark=False,
        validate=False,
        skip_existing=skip_existing,
        results_dir=None,
        # argparse даёт --log-file значение по умолчанию всегда, а здесь
        # args собираются руками. Журнал задач читает его, чтобы положить
        # запись рядом с логами прогона; None означает «логов нет» и
        # превращает запись в заглушку.
        log_file=None,
    )
    seg.args = args
    seg.check_server_availability = lambda server_url, timeout=5: True

    calls = {"n": 0}

    async def _fake(self, case_id, input_dir, output_dir, lesion_type, options=None):
        calls["n"] += 1
        if isinstance(response, Exception):
            raise response
        return True, response

    seg.AsyncSegmentationClient.segment_by_path_async = _fake
    if isinstance(response, dict) and response.get("mask_path"):
        Path(response["mask_path"]).write_bytes(b"mask")

    runner = seg.SegmentationRunner(
        seg.Config(config_path),
        seg.ServicesRegistry(registry_path),
        args,
    )
    return runner.run(), calls["n"]


def test_classification_result_is_written_as_json(tmp_path):
    ok, _calls = _run_stage_06(tmp_path, response={"classification": {
        "label": "tuberculosis", "probability": 0.935, "threshold": 0.5,
        "encoder": "microsoft/rad-dino", "head": "head_shenzhen_montgomery.pkl",
        "source_file": "sub-001_ses-001_cxr.nii.gz"}})
    written = json.loads((tmp_path / "segmentation" / "sub-001" / "ses-001" /
                          "anat" / "tuberculosis" /
                          "sub-001_ses-001_classification.json").read_text())
    assert ok
    assert written["probability"] == 0.935
    assert written["source_file"] == "sub-001_ses-001_cxr.nii.gz"


def test_mask_result_path_is_untouched(tmp_path):
    ok, _calls = _run_stage_06(tmp_path, response={
        "mask_path": str(tmp_path / "m.nii.gz"),
        "output_classes": {1: "ed"},
    })
    assert ok and not list(tmp_path.rglob("*_classification.json"))


def test_result_without_mask_or_verdict_is_a_failure(tmp_path):
    ok, _calls = _run_stage_06(tmp_path, response={"output_classes": {1: "ed"}})
    assert ok is False
    assert not list(tmp_path.rglob("*_classification.json"))


def test_unreachable_service_writes_nothing(tmp_path):
    ok, _calls = _run_stage_06(tmp_path, response=ConnectionError())
    assert ok is False
    assert not list(tmp_path.rglob("*_classification.json"))


def test_existing_verdict_is_skipped(tmp_path):
    verdict = (tmp_path / "segmentation" / "sub-001" / "ses-001" /
               "anat" / "tuberculosis" / "sub-001_ses-001_classification.json")
    verdict.parent.mkdir(parents=True)
    verdict.write_text('{"label": "normal"}')
    ok, calls = _run_stage_06(tmp_path, response={"classification": {
        "label": "tuberculosis", "probability": 0.1, "threshold": 0.5,
        "encoder": "microsoft/rad-dino", "head": "head_shenzhen_montgomery.pkl",
        "source_file": "sub-001_ses-001_cxr.nii.gz"}}, skip_existing=True)
    assert ok is True
    assert calls == 0
    assert json.loads(verdict.read_text())["label"] == "normal"


@pytest.mark.asyncio
async def test_job_result_keeps_the_classification_block():
    class _Response:
        status = 200

        def __init__(self, payload):
            self._payload = payload

        async def json(self):
            return self._payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    class _Session:
        def get(self, url):
            if url.endswith("/status"):
                return _Response({"status": "succeeded", "gpu_id": 0})
            return _Response({"classification": {
                "label": "tuberculosis", "probability": 0.935, "threshold": 0.5,
                "encoder": "microsoft/rad-dino", "head": "head_shenzhen_montgomery.pkl",
                "source_file": "sub-001_ses-001_cxr.nii.gz",
            }})

    client = seg.AsyncSegmentationClient("http://service-tb-clf:5002")
    success, status = await client._wait_for_completion_v2(_Session(), "job-1", poll_interval=0)
    assert success is True
    assert status["classification"]["probability"] == 0.935
    assert not status.get("mask_path")
