"""ROLE : Critères d'arrêt : confiance ≥ DIAG_CONFIDENCE_STOP, max questions, gain minimal, plus de question → stop_reason.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import os


def _env_float(name, default):
    return float(os.environ.get(name, default))


def should_stop(probs, questions_asked, best_gain,
                confidence=None, max_questions=None, min_gain=None, margin=None):
    """Retourne le stop_reason, ou None si la boucle continue.

    probs : {maladie: probabilité} (calibrée quand la calibration est faite)
    questions_asked : nombre de questions déjà posées
    best_gain : gain de la meilleure question restante, ou None s'il n'en reste aucune
    Valeurs par défaut : DIAG_CONFIDENCE_STOP (0.75), DIAG_MAX_QUESTIONS (8) ;
    min_gain (0.01) et margin (0.10) sont à régler sur la validation (DV-09).
    """
    confidence = _env_float("DIAG_CONFIDENCE_STOP", 0.75) if confidence is None else confidence
    max_questions = int(_env_float("DIAG_MAX_QUESTIONS", 8)) if max_questions is None else max_questions
    min_gain = 0.01 if min_gain is None else min_gain
    margin = 0.10 if margin is None else margin

    ranked = sorted(probs.values(), reverse=True)
    top = ranked[0] if ranked else 0.0
    second = ranked[1] if len(ranked) > 1 else 0.0

    if top >= confidence and (top - second) >= margin:
        return "confidence_reached"
    if questions_asked >= max_questions:
        return "max_questions"
    if best_gain is None:
        return "no_question_left"
    if best_gain < min_gain:
        return "low_gain"
    return None
