"""ROLE : Liste VALIDÉE des preuves graves (DV-11) et consigne d'urgence ; déclenche state=emergency sans attendre la fin.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import unicodedata

EMERGENCY_MESSAGE = "Consultez un service d'urgence sans attendre."

# Liste PROVISOIRE, à valider avec le professeur (DV-11).
# Chaque règle : tous les groupes doivent être présents ; un groupe est satisfait
# par n'importe laquelle de ses variantes.
SEVERE_RULES = [
    (("thoracique", "poitrine"), ("essouffl", "souffle")),
    (("thoracique", "poitrine"), ("bras gauche",)),
    (("thoracique", "poitrine"), ("irradi",)),
    (("thoracique", "poitrine"), ("respirer", "respiration")),
]

# Identifiants de preuves graves du catalogue (data/symptom_catalog.json), à remplir après DV-11.
SEVERE_EVIDENCE_IDS = set()


def _normalize(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def is_emergency(symptom, answers=(), severe_evidence=None):
    """True si le symptôme ou une réponse correspond à une preuve grave."""
    severe_evidence = SEVERE_EVIDENCE_IDS if severe_evidence is None else severe_evidence
    text = _normalize(symptom)
    for rule in SEVERE_RULES:
        if all(any(variant in text for variant in group) for group in rule):
            return True
    for answer in answers:
        if answer.get("question_id") in severe_evidence and answer.get("value") == "oui":
            return True
    return False
