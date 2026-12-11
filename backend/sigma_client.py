"""HTTP-транспорт платформы СИГМА. Про исследования и очередь не знает.

Успех отправки — 201 и тело «ok». Завершающий слеш в /events/ обязателен:
без него шлюз отвечает 401, потому что правило публичного маршрута не
совпадает, и это не 404.

Токен приложения живёт 300 секунд. Ходить за ним на каждое событие незачем,
поэтому он кэшируется с запасом 30 секунд до истечения.
"""
import base64
import hashlib
import html
import os
import re
import secrets
import time
from urllib.parse import parse_qs, urlparse

import requests

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


class SigmaError(Exception):
    """Платформа ответила отказом или ответ нельзя разобрать."""


class SigmaClient:
    def __init__(
        self,
        endpoint_url,
        *,
        app_id=None,
        app_secret=None,
        user_email=None,
        user_password=None,
        keycloak_url=None,
        realm="sigma",
        client_id=None,
        redirect_uri=None,
        timeout=15.0,
    ):
        self.endpoint = str(endpoint_url).rstrip("/")
        self.app_id = app_id
        self.app_secret = app_secret
        self.user_email = user_email
        self.user_password = user_password
        self.keycloak_url = (keycloak_url or "").rstrip("/")
        self.realm = realm or "sigma"
        self.client_id = client_id
        self.redirect_uri = redirect_uri
        self.timeout = timeout
        self.session = requests.Session()
        self._user_access = None
        self._app_access = None
        self._app_deadline = 0.0

    def user_token(self) -> str:
        """Authorization Code + PKCE без браузера. state сверяется обязательно.

        Токен кешируется: за один запуск вход нужен один раз. Повторный
        вход не просто расточителен — после первого у Keycloak остаётся
        сессия, и второй запрос к /auth отдаёт код сразу, без формы входа.
        """
        if self._user_access:
            return self._user_access
        if not self.user_email or not self.user_password:
            raise SigmaError("Для пользовательского токена нужны email и пароль")
        verifier = secrets.token_urlsafe(48)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        state = secrets.token_urlsafe(24)
        # Редиректам не следуем: он ведёт на redirect_uri — адрес браузера
        # пользователя, которого здесь нет. Пойти по нему значит упереться
        # в localhost:3000 и потерять уже выданный код.
        page = self.session.get(
            f"{self._realm_url()}/protocol/openid-connect/auth",
            params={
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "scope": "openid",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            },
            allow_redirects=False,
            timeout=self.timeout,
        )
        if page.status_code in (302, 303):
            # Сессия в Keycloak уже есть: код выдан сразу, форма не нужна.
            location = page.headers.get("Location", "")
        else:
            page.raise_for_status()
            action = self._login_action(page.text)
            sent = self.session.post(
                action,
                data={
                    "username": self.user_email,
                    "password": self.user_password,
                    "credentialId": "",
                },
                allow_redirects=False,
                timeout=self.timeout,
            )
            if sent.status_code != 302:
                raise SigmaError(
                    f"Keycloak отклонил вход: HTTP {sent.status_code} {sent.text[:300]}"
                )
            location = sent.headers.get("Location", "")

        query = parse_qs(urlparse(location).query)
        if query.get("state", [None])[0] != state:
            raise SigmaError("state не совпал в ответе Keycloak")
        code = query.get("code", [None])[0]
        if not code:
            raise SigmaError("В ответе Keycloak нет кода авторизации")
        tokens = self._token_request({
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "code": code,
            "code_verifier": verifier,
        })
        self._user_access = tokens["access_token"]
        return self._user_access

    def app_token(self) -> str:
        """client_credentials. client_id на платформе — app-<идентификатор>."""
        now = time.monotonic()
        if self._app_access and now < self._app_deadline:
            return self._app_access
        if not self.app_id or not self.app_secret:
            raise SigmaError("Для токена приложения нужны SIGMA_APP_ID и SIGMA_SECRET_KEY")
        tokens = self._token_request({
            "grant_type": "client_credentials",
            "client_id": f"app-{self.app_id}",
            "client_secret": self.app_secret,
        })
        expires_in = float(tokens.get("expires_in") or 300)
        # Запас 30 секунд: токен, который вот-вот протухнет, лучше обновить заранее.
        self._app_deadline = time.monotonic() + max(0.0, expires_in - 30)
        self._app_access = tokens["access_token"]
        return self._app_access

    def register_source(self, name, description, domain, ip, data_schema) -> str:
        """Зарегистрировать источник. Ответ — карточка с id или URL со UUID."""
        headers = {}
        if self.user_email and self.user_password:
            headers["Authorization"] = f"Bearer {self.user_token()}"
        response = self.session.post(
            f"{self.endpoint}/events/sources/",
            json={
                "name": name,
                "description": description,
                "domain": domain,
                "ip": ip,
                "active": True,
                "data_schema": data_schema,
            },
            headers=headers,
            timeout=self.timeout,
        )
        if response.status_code != 201:
            raise SigmaError(
                f"Регистрация источника не удалась: HTTP {response.status_code} "
                f"{response.text[:300]}"
            )
        return _source_id(response.json())

    def send_event(self, source_id, msg) -> dict:
        """Публичный маршрут. Тело — конверт msg, путь кончается слешем."""
        url = f"{self.endpoint}/events/sources/{source_id}/events/"
        response = self.session.post(
            url, json={"msg": msg}, timeout=self.timeout,
        )
        if response.status_code in (401, 403) and (self._user_access or self.app_id):
            token = self._user_access or self.app_token()
            response = self.session.post(
                url,
                json={"msg": msg},
                headers={"Authorization": f"Bearer {token}"},
                timeout=self.timeout,
            )
        return self._accepted(response)

    def list_events(self, source_id, *, processed=False, limit=100) -> list:
        """Листинг. processed передаётся явно: false прячет обогащённые записи."""
        # Реквизитов приложения у нас может не быть, а читать нужно: на этом
        # листинге держится проверка дубликатов и подтверждение доставки.
        # Боевой контур отдаёт список и под пользовательским токеном.
        headers = {}
        if self.app_id and self.app_secret:
            headers["Authorization"] = f"Bearer {self.app_token()}"
        elif self.user_email and self.user_password:
            headers["Authorization"] = f"Bearer {self.user_token()}"
        response = self.session.get(
            f"{self.endpoint}/events/sources/{source_id}/events/",
            params={"processed": "true" if processed else "false", "limit": limit},
            headers=headers,
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise SigmaError(
                f"Список событий не получен: HTTP {response.status_code} "
                f"{response.text[:300]}"
            )
        body = response.json()
        if not isinstance(body, list):
            raise SigmaError(f"Список событий — не список: {body!r}")
        return body

    def _realm_url(self) -> str:
        return f"{self.keycloak_url}/realms/{self.realm}"

    def _token_request(self, form: dict) -> dict:
        response = self.session.post(
            f"{self._realm_url()}/protocol/openid-connect/token",
            data=form,
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise SigmaError(
                f"Токен не выдан: HTTP {response.status_code} {response.text[:300]}"
            )
        body = response.json()
        if "access_token" not in body:
            raise SigmaError(f"В ответе Keycloak нет access_token: {body!r}")
        return body

    @staticmethod
    def _login_action(page: str) -> str:
        match = re.search(r'action="([^"]*login-actions/authenticate[^"]*)"', page)
        if not match:
            raise SigmaError("На странице Keycloak нет формы входа")
        return html.unescape(match.group(1))

    @staticmethod
    def _accepted(response) -> dict:
        if response.status_code != 201:
            raise SigmaError(
                f"Событие не принято: HTTP {response.status_code} {response.text[:300]}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise SigmaError(f"Ответ 201 не JSON: {response.text[:300]}") from exc
        if body != "ok":
            raise SigmaError(f"Ответ 201, но тело не ok: {body!r}")
        return {"status": 201, "body": body}


def client_from_config(config) -> "SigmaClient":
    """Клиент по конфигу. Секреты читаются здесь и больше нигде не собираются."""
    return SigmaClient(
        config.endpoint,
        app_id=os.environ.get("SIGMA_APP_ID") or None,
        app_secret=os.environ.get("SIGMA_SECRET_KEY") or None,
        user_email=os.environ.get("SIGMA_USER_EMAIL") or None,
        user_password=os.environ.get("SIGMA_USER_PASSWORD") or None,
        keycloak_url=config.keycloak_url,
        realm=config.realm,
        client_id=config.client_id,
        redirect_uri=config.redirect_uri,
    )


def _source_id(body) -> str:
    """Карточка даёт id. URL из чужого примера прячет UUID до /events/."""
    if isinstance(body, dict) and body.get("id"):
        return str(body["id"])
    if isinstance(body, str):
        found = UUID_RE.search(body)
        if found:
            return found.group(0)
        segment = body.rstrip("/").rsplit("/", 1)[-1]
        if segment:
            return segment
    raise SigmaError(f"В ответе регистрации нет идентификатора источника: {body!r}")
