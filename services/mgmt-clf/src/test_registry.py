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


def test_only_glioblastoma_reports_mgmt():
    """С 18.12.2026 MGMT не этап пайплайна, а расчёт по кнопке врача.

    В `pipeline_stages` его поэтому нет ни у кого; в `reports` он остаётся —
    отчёт глиобластома действительно отдаёт, просто по запросу.
    """
    for lesion, entry in config("lesion_types.yaml").items():
        assert 9 not in entry["pipeline_stages"]
        assert ("mgmt" in entry["reports"]) == (lesion == "glioblastoma")


def test_every_runtime_module_reaches_the_image():
    """Dockerfile копирует файлы поимённо, а не каталогом.

    Забытый модуль не виден ни одному тесту: он падает при старте контейнера,
    то есть у врача. Этот список и есть проверка.
    """
    dockerfile = (ROOT / "services" / "mgmt-clf" / "Dockerfile").read_text(encoding="utf-8")
    modules = {path.name for path in (ROOT / "services" / "mgmt-clf" / "src").glob("*.py")
               if not path.name.startswith("test_")}

    assert modules, "в src не осталось модулей — проверка потеряла смысл"
    assert [name for name in sorted(modules) if f"src/{name}" not in dockerfile] == []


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
