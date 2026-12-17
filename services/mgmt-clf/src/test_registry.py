import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def config(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def test_existing_service_mapping_is_unchanged():
    assert {
        lesion: (entry["service_id"], entry["url"], entry["enabled"])
        for lesion, entry in config("services.yaml")["services"].items()
    } == {
        "glioblastoma": ("gbm-seg", "http://service-gbm-seg:5000", True),
        "multiple_sclerosis": ("ms-seg", "http://service-ms-seg:5001", True),
        "tuberculosis": ("tb-clf", "http://service-tb-clf:5002", True),
    }


def test_mgmt_registry_is_keyed_by_analysis():
    entry = config("services.yaml")["analysis_services"]["mgmt"]
    assert (entry["service_id"], entry["url"], entry["enabled"]) == (
        "mgmt-clf", "http://service-mgmt-clf:5003", True,
    )


def test_only_glioblastoma_gets_stage_nine_and_mgmt_report():
    for lesion, entry in config("lesion_types.yaml").items():
        assert (9 in entry["pipeline_stages"]) == (lesion == "glioblastoma")
        assert ("mgmt" in entry["reports"]) == (lesion == "glioblastoma")


@pytest.mark.skipif(not shutil.which("docker"), reason="Compose is not installed")
def test_barguzin_replaces_public_port_and_preserves_input_volumes():
    result = subprocess.run(
        ["docker", "compose", "--env-file", "/dev/null", "-f", "docker-compose.yml",
         "-f", "docker-compose.barguzin.yml", "--profile", "full", "config", "--format", "json"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    service = json.loads(result.stdout)["services"]["service-mgmt-clf"]
    assert [(p["host_ip"], p["published"]) for p in service["ports"]] == [("127.0.0.1", "5003")]
    assert service["restart"] == "unless-stopped"
    assert {v["target"] for v in service["volumes"]} >= {
        "/mnt/datastorage", "/home", "/workspace", "/app/weights",
    }
