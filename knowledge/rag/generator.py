"""ROLE : Interface Generator + backends : `stub` (réponse fixe, hors ligne, pour tests et CI) et `openai_compatible` (LLM externe : délai LLM_TIMEOUT_S, erreurs traduites en SERVICE_UNAVAILABLE / SERVICE_TIMEOUT). Interface prête pour recevoir des passages en V2.
"""
import json
import os
import socket
import urllib.error
import urllib.request


class LLMUnavailable(Exception):
    pass


class LLMTimeout(Exception):
    pass


class StubGenerator:
    """Réponse fixe, hors ligne, pour les tests et la CI."""

    def generate(self, system_prompt, question):
        return (
            "Ceci est une réponse de démonstration. En version de base, un LLM rédige ici "
            "une information médicale générale. Pour un avis personnalisé, consultez un "
            "professionnel de santé."
        )


class OpenAICompatibleGenerator:
    """LLM externe compatible OpenAI (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)."""

    def generate(self, system_prompt, question):
        base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        if not base:
            raise LLMUnavailable()
        limit = int(os.environ.get("LLM_MAX_TOKENS", "600"))
        if limit <= 100:
            system_prompt += " Réponds en une phrase courte de 25 mots maximum."
        body = json.dumps({
            "model": os.environ.get("LLM_MODEL", ""),
            "max_tokens": limit,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
        }).encode("utf-8")
        request = urllib.request.Request(
            base + "/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "medical-knowledge-service/1.0",
                "Authorization": "Bearer " + os.environ.get("LLM_API_KEY", ""),
            },
        )
        try:
            timeout = float(os.environ.get("LLM_TIMEOUT_S", "15"))
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            choice = payload["choices"][0]
            if choice.get("finish_reason") not in (None, "stop"):
                return ""
            return choice["message"]["content"].strip()
        except (socket.timeout, TimeoutError):
            raise LLMTimeout()
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise LLMTimeout()
            raise LLMUnavailable()
        except (KeyError, IndexError, ValueError):
            raise LLMUnavailable()


def get_generator():
    backend = os.environ.get("LLM_BACKEND", "stub")
    if backend == "openai_compatible":
        return OpenAICompatibleGenerator()
    return StubGenerator()