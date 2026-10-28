"""ROLE : Jeton d'état opaque : sérialise (version, symptôme, candidats, probabilités, réponses déjà données, question en attente, expiration), signe avec HMAC (DIAGNOSIS_STATE_SECRET), valide (altération, expiration, version, taille). Aucune donnée d'identification dedans.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import base64
import hashlib
import hmac
import json
import os
import time

STATE_VERSION = 1


class StateError(Exception):
    """reason = INVALID_STATE ou STATE_TOO_LARGE"""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _secret():
    value = os.environ.get("DIAGNOSIS_STATE_SECRET")
    if not value:
        raise RuntimeError("DIAGNOSIS_STATE_SECRET manquant")
    return value.encode("utf-8")


def _ttl():
    return int(os.environ.get("DIAGNOSIS_STATE_TTL_S", "3600"))


def _max_chars():
    return int(os.environ.get("MAX_STATE_CHARS", "4096"))


def _max_answers():
    return int(os.environ.get("DIAG_MAX_QUESTIONS", "8"))


def _b64e(raw):
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(body):
    digest = hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).digest()
    return _b64e(digest)


def encode_state(symptom, candidates, answers=None, pending_question=None, now=None):
    """Retourne le jeton opaque signé.

    candidates : liste de [maladie, probabilité initiale] (Top-K)
    answers : liste de {"question_id": ..., "value": ...}
    pending_question : identifiant de la question posée, ou None
    """
    answers = answers or []
    if len(answers) > _max_answers():
        raise StateError("STATE_TOO_LARGE")
    now = int(time.time() if now is None else now)
    payload = {
        "v": STATE_VERSION,
        "exp": now + _ttl(),
        "symptom": symptom,
        "candidates": candidates,
        "answers": answers,
        "pending": pending_question,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    body = _b64e(raw.encode("ascii"))
    token = body + "." + _sign(body)
    if len(token) > _max_chars():
        raise StateError("STATE_TOO_LARGE")
    return token


def decode_state(token, now=None):
    """Vérifie et retourne le contenu du jeton, sinon StateError."""
    if not isinstance(token, str):
        raise StateError("INVALID_STATE")
    if len(token) > _max_chars():
        raise StateError("STATE_TOO_LARGE")
    parts = token.split(".")
    if len(parts) != 2:
        raise StateError("INVALID_STATE")
    body, signature = parts
    try:
        if not hmac.compare_digest(signature, _sign(body)):
            raise StateError("INVALID_STATE")
        payload = json.loads(_b64d(body).decode("ascii"))
    except StateError:
        raise
    except Exception:
        raise StateError("INVALID_STATE")
    if not isinstance(payload, dict) or payload.get("v") != STATE_VERSION:
        raise StateError("INVALID_STATE")
    now = int(time.time() if now is None else now)
    if not isinstance(payload.get("exp"), int) or payload["exp"] < now:
        raise StateError("INVALID_STATE")
    if len(payload.get("answers", [])) > _max_answers():
        raise StateError("STATE_TOO_LARGE")
    return payload