import hmac
import json
import os
import time
import uuid

from django.http import JsonResponse

from core.errors import error_body
from core.logging import log_request


class RequestIdMiddleware:
    """X-Request-ID : en-tête prioritaire, sinon corps, sinon génération."""

    def __init__(self, get_response):
        self.get_response = get_response

    @staticmethod
    def _from_body(request):
        try:
            data = json.loads(request.body or b"{}")
        except Exception:
            return None
        value = data.get("request_id") if isinstance(data, dict) else None
        if isinstance(value, str) and 0 < len(value) <= 100:
            return value
        return None

    def __call__(self, request):
        request_id = request.headers.get("X-Request-ID") or self._from_body(request)
        if not request_id:
            request_id = "req-" + uuid.uuid4().hex[:12]
        request.request_id = request_id
        response = self.get_response(request)
        response["X-Request-ID"] = request_id
        return response


class RequestLogMiddleware:
    """Une ligne de journal par requête : request_id, méthode, chemin, code, durée. Aucun contenu."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        start = time.monotonic()
        response = self.get_response(request)
        duration_ms = round((time.monotonic() - start) * 1000, 1)
        log_request(request.request_id, request.method, request.path, response.status_code, duration_ms)
        return response


class InternalTokenMiddleware:
    """X-Internal-Token (échec fermé), /health public."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path != "/health":
            expected = os.environ.get("INTERNAL_TOKEN", "")
            given = request.headers.get("X-Internal-Token", "")
            if not expected or not hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8")):
                body = error_body(
                    request.request_id, "UNAUTHORIZED",
                    "Jeton inter-composants absent ou invalide.", False, None,
                )
                return JsonResponse(body, status=401)
        return self.get_response(request)