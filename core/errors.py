"""ROLE : Format d'erreur commun + sous-codes de M2 (details.reason : INVALID_STATE, STATE_TOO_LARGE, UNKNOWN_QUESTION, INVALID_ANSWER_VALUE).

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import logging

from rest_framework.exceptions import APIException
from rest_framework.response import Response

logger = logging.getLogger("m2")


class ApiError(Exception):
    def __init__(self, code, message, http_status, retryable=False, details=None):
        super().__init__(code)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.retryable = retryable
        self.details = details


def error_body(request_id, code, message, retryable=False, details=None):
    return {
        "status": "error",
        "request_id": request_id,
        "error": {
            "code": code,
            "message": message,
            "retryable": retryable,
            "details": details,
        },
    }


def exception_handler(exc, context):
    request = context.get("request")
    request_id = getattr(request, "request_id", None)

    if isinstance(exc, ApiError):
        body = error_body(request_id, exc.code, exc.message, exc.retryable, exc.details)
        return Response(body, status=exc.http_status)

    if isinstance(exc, APIException) and exc.status_code < 500:
        body = error_body(request_id, "INVALID_REQUEST", "Requête invalide.", False, None)
        return Response(body, status=exc.status_code)

    # jamais de contenu de demande ni de trace technique dans la réponse ou les journaux
    logger.error("request_id=%s error=%s", request_id, type(exc).__name__)
    body = error_body(request_id, "INTERNAL_ERROR", "Erreur interne.", False, None)
    return Response(body, status=500)