"""Journaux JSON corrélés par identifiant de requête.

On y trouve : request_id, méthode, chemin, code de réponse et durée. Jamais le texte d'une question,
d'un symptôme, d'une réponse, ni un jeton (jeton interne ou jeton d'état).
"""
import json
import logging

FIELDS = ("request_id", "method", "path", "status", "duration_ms")


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"level": record.levelname, "logger": record.name, "message": record.getMessage()}
        for field in FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        return json.dumps(payload, ensure_ascii=False)


def log_request(request_id, method, path, status, duration_ms):
    logging.getLogger("m2.access").info(
        "request",
        extra={"request_id": request_id, "method": method, "path": path,
               "status": status, "duration_ms": duration_ms},
    )