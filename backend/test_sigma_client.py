"""Транспорт СИГМА. Сеть замокана: шлюз здесь не нужен."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from sigma_client import SigmaClient, SigmaError


class _Response:
    def __init__(self, status, body, headers=None):
        self.status_code = status
        self.text = body
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise AssertionError(f"HTTP {self.status_code}")


def _capture_post(monkeypatch, status, body):
    seen = {}

    def fake(self, url, data=None, json=None, headers=None, timeout=None,
             allow_redirects=True, params=None):
        seen["url"] = url
        seen["json"] = json
        seen["data"] = data
        return _Response(status, body)

    monkeypatch.setattr("sigma_client.requests.Session.post", fake)
    return seen


def _capture_token(monkeypatch, expires_in):
    calls = {"count": 0}

    def fake(self, url, data=None, json=None, headers=None, timeout=None,
             allow_redirects=True, params=None):
        calls["count"] += 1
        calls["data"] = data
        return _Response(200, '{"access_token": "tok", "expires_in": %s}' % expires_in)

    monkeypatch.setattr("sigma_client.requests.Session.post", fake)
    return calls


def test_event_url_keeps_the_trailing_slash(monkeypatch):
    """Без завершающего слеша шлюз отвечает 401, а не 404."""
    seen = _capture_post(monkeypatch, status=201, body='"ok"')
    SigmaClient("http://x/api-gateway").send_event("S1", {"Id": "a"})
    assert seen["url"] == "http://x/api-gateway/events/sources/S1/events/"


def test_event_is_wrapped_in_msg(monkeypatch):
    seen = _capture_post(monkeypatch, status=201, body='"ok"')
    SigmaClient("http://x/api-gateway").send_event("S1", {"Id": "a"})
    assert seen["json"] == {"msg": {"Id": "a"}}


def test_non_201_raises_with_the_body(monkeypatch):
    _capture_post(monkeypatch, status=422, body='{"detail":"bad"}')
    with pytest.raises(SigmaError) as excinfo:
        SigmaClient("http://x/api-gateway").send_event("S1", {})
    assert "422" in str(excinfo.value) and "bad" in str(excinfo.value)


def test_app_token_is_reused_until_it_nearly_expires(monkeypatch):
    """300 секунд жизни; ходить в Keycloak на каждое событие незачем."""
    calls = _capture_token(monkeypatch, expires_in=300)
    client = SigmaClient("http://x/api-gateway", app_id="A", app_secret="S",
                         keycloak_url="http://kc")
    assert client.app_token() == "tok"
    assert client.app_token() == "tok"
    assert calls["count"] == 1
    assert calls["data"]["client_id"] == "app-A"
    assert calls["data"]["grant_type"] == "client_credentials"


def test_register_source_accepts_both_answer_shapes(monkeypatch):
    """Инструкция отдаёт карточку, пример другой команды — строку-URL."""
    for body, expected in (('{"id": "U1"}', "U1"),
                           ('"http://x/events/sources/U1"', "U1")):
        _capture_post(monkeypatch, status=201, body=body)
        assert SigmaClient("http://x/api-gateway").register_source(
            "n", "d", "dom", "0.0.0.0/0", {"type": "object"}) == expected


def test_register_source_takes_the_uuid_out_of_an_events_url(monkeypatch):
    """Чужой пример возвращает URL отправки, и он кончается на /events/."""
    url = '"http://x/events/sources/11111111-2222-3333-4444-555555555555/events/"'
    _capture_post(monkeypatch, status=201, body=url)
    assert SigmaClient("http://x/api-gateway").register_source(
        "n", "d", "dom", "0.0.0.0/0", {"type": "object"},
    ) == "11111111-2222-3333-4444-555555555555"


def test_list_events_asks_for_processed_explicitly(monkeypatch):
    """processed=false на платформе прячет уже обогащённые записи."""
    seen = {}

    def fake(self, url, params=None, headers=None, timeout=None):
        seen["url"] = url
        seen["params"] = params
        return _Response(200, "[]")

    monkeypatch.setattr("sigma_client.requests.Session.get", fake)
    listed = SigmaClient("http://x/api-gateway").list_events(
        "S1", processed=True, limit=5)
    assert listed == []
    assert seen["url"] == "http://x/api-gateway/events/sources/S1/events/"
    assert seen["params"]["processed"] == "true"
    assert seen["params"]["limit"] == 5


def test_user_token_rejects_a_changed_state(monkeypatch):
    """state сверяется: иначе код авторизации мог прийти не от нашего запроса."""
    def fake_get(self, url, params=None, timeout=None, headers=None,
                 allow_redirects=True):
        return _Response(200, '<form action="http://kc/login-actions/authenticate?x=1">')

    def fake_post(self, url, data=None, json=None, headers=None, timeout=None,
                  allow_redirects=True, params=None):
        return _Response(302, "", headers={"Location": "http://localhost:3000/callback?code=c&state=other"})

    monkeypatch.setattr("sigma_client.requests.Session.get", fake_get)
    monkeypatch.setattr("sigma_client.requests.Session.post", fake_post)
    client = SigmaClient(
        "http://x/api-gateway",
        user_email="a@b.c", user_password="p",
        keycloak_url="http://kc", client_id="sigma-frontend",
        redirect_uri="http://localhost:3000/callback",
    )
    with pytest.raises(SigmaError, match="state"):
        client.user_token()


def test_an_existing_keycloak_session_skips_the_login_form(monkeypatch):
    """Второй вход за запуск получает код сразу: форма уже пройдена.

    Идти по этому редиректу нельзя — он ведёт на redirect_uri, адрес
    браузера пользователя, которого здесь нет. На боевом Keycloak это
    упиралось в localhost:3000 и теряло уже выданный код.
    """
    from sigma_client import SigmaClient

    client = SigmaClient(
        "https://x/api-gateway", keycloak_url="https://x/keycloak",
        realm="sigma", client_id="c", redirect_uri="http://localhost:3000/callback",
        user_email="a@b.c", user_password="p",
    )
    seen = {}

    def fake_get(url, params=None, timeout=None, headers=None,
                 allow_redirects=True):
        seen["allow_redirects"] = allow_redirects
        location = (f"http://localhost:3000/callback?state={params['state']}"
                    "&code=granted")
        return _Response(302, "", headers={"Location": location})

    def fake_post(url, data=None, json=None, headers=None, timeout=None,
                  allow_redirects=True, params=None):
        seen["code"] = (data or {}).get("code")
        # json затенён одноимённым параметром — отдаём литерал.
        return _Response(200, '{"access_token": "T", "expires_in": 300}')

    monkeypatch.setattr(client.session, "get", fake_get)
    monkeypatch.setattr(client.session, "post", fake_post)

    assert client.user_token() == "T"
    assert seen["allow_redirects"] is False
    assert seen["code"] == "granted"


def test_the_user_token_is_reused_within_one_run(monkeypatch):
    """Повторный вход оставлял бы лишние сессии и ломал второй запрос."""
    from sigma_client import SigmaClient

    client = SigmaClient(
        "https://x/api-gateway", keycloak_url="https://x/keycloak",
        realm="sigma", client_id="c", redirect_uri="http://localhost:3000/callback",
        user_email="a@b.c", user_password="p",
    )
    client._user_access = "cached"
    calls = []
    monkeypatch.setattr(client.session, "get",
                        lambda *a, **k: calls.append(1) or _Response(200, ""))

    assert client.user_token() == "cached"
    assert calls == []


def test_listing_falls_back_to_the_user_token(monkeypatch):
    """Без реквизитов приложения листинг всё равно нужен.

    На нём держится проверка дубликатов и подтверждение доставки; боевой
    контур отдаёт список и под пользовательским токеном.
    """
    from sigma_client import SigmaClient

    client = SigmaClient(
        "https://x/api-gateway", keycloak_url="https://x/keycloak",
        realm="sigma", client_id="c", redirect_uri="http://localhost:3000/callback",
        user_email="a@b.c", user_password="p",
    )
    client._user_access = "USER-TOKEN"
    seen = {}

    def fake_get(url, params=None, headers=None, timeout=None,
                 allow_redirects=True):
        seen["auth"] = (headers or {}).get("Authorization")
        return _Response(200, "[]")

    monkeypatch.setattr(client.session, "get", fake_get)

    assert client.list_events("S1") == []
    assert seen["auth"] == "Bearer USER-TOKEN"
