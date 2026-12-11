"""Эндпоинт удаления записей истории."""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_deletes_what_it_can_and_reports_the_rest():
    """Отказ по одной строке не делает неуспешной всю партию."""
    outcome = {"deleted": ["run-a"],
               "refused": [{"run_id": "run-b", "reason": "running"}]}
    with patch("app.delete_pipeline_runs", return_value=outcome) as delete:
        response = client.post("/api/pipeline-runs/delete",
                               json={"run_ids": ["run-a", "run-b"]})

    assert response.status_code == 200
    assert response.json() == outcome
    assert delete.call_args.args[1] == ["run-a", "run-b"]


def test_empty_list_is_rejected_before_reaching_the_database():
    response = client.post("/api/pipeline-runs/delete", json={"run_ids": []})
    assert response.status_code == 422


def test_the_literal_path_is_not_swallowed_as_a_run_id():
    """`delete` — это маршрут, а не идентификатор прогона."""
    with patch("app.delete_pipeline_runs",
               return_value={"deleted": [], "refused": []}) as delete:
        client.post("/api/pipeline-runs/delete", json={"run_ids": ["x"]})
    delete.assert_called_once()
