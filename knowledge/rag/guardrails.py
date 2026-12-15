"""ROLE : Contrôle avant et après le LLM : domaine médical (sinon fallback), absence de diagnostic ferme ou de prescription dans la réponse, signe d'urgence → consigne ; calcule disclaimer_required (règle à valider DV-11).

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import re
import unicodedata

from knowledge.diagnosis.emergency import is_emergency

MEDICAL_STEMS = (
    "sympt", "malad", "douleur", "fievre", "toux", "grippe", "rhume", "hypertension",
    "diabet", "sante", "medic", "infect", "virus", "vaccin", "allerg", "cancer",
    "cardi", "poumon", "sang", "cholesterol", "asthme", "migraine", "angine",
    "bronchite", "maux", "fatigue", "sommeil", "nausee", "vomi", "traitement",
    "hepatit", "tubercul", "contagi", "se transmet",
    "prevenir", "prevention", "tension arterielle", "mal de", "mal a",
)

DIAGNOSIS_REQUEST = re.compile(
    r"\b(est ce que j ai|ai je|suis je|quel est mon diagnostic|de quoi je souffre)\b"
)
FORBIDDEN_IN_ANSWER = re.compile(
    r"\b(?<!\bsi )(?<!\bquand )(?<!\blorsque )(vous avez (la|le|une|un) |vous souffrez d|vous etes atteint|"
    r"je vous prescris|je vous recommande de prendre|prenez \d+)"
)
PERSONAL = re.compile(r"\b(j ai|je|mon|ma|mes|moi)\b")


def normalize(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[-'’]", " ", text)


def is_medical(question):
    text = normalize(question)
    return any(stem in text for stem in MEDICAL_STEMS)


def asks_diagnosis(question):
    return bool(DIAGNOSIS_REQUEST.search(normalize(question)))


def violates_scope(answer):
    return bool(FORBIDDEN_IN_ANSWER.search(normalize(answer)))


def disclaimer_needed(question):
    """Règle provisoire (DV-11) : vrai si la question touche à la santé personnelle."""
    return bool(PERSONAL.search(normalize(question)))


def emergency_in(question):
    return is_emergency(question)