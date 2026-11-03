"""ROLE : step(symptom | state+answer) → data du contrat : orchestre preselect, bayes, emergency, stop, questions, state. Pur et déterministe.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import math

from knowledge.diagnosis.bayes import update_boolean
from knowledge.diagnosis.emergency import EMERGENCY_MESSAGE, is_emergency
from knowledge.diagnosis.model import get_model
from knowledge.diagnosis.questions import choose_question
from knowledge.diagnosis.state import decode_state, encode_state
from knowledge.diagnosis.stop import should_stop

MAX_HYPOTHESES = 5


class AnswerError(Exception):
    """reason = UNKNOWN_QUESTION ou INVALID_ANSWER_VALUE"""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _floor4(x):
    return math.floor(x * 10000) / 10000


def _hypotheses(probs):
    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_HYPOTHESES]
    return [{"disease": d, "probability": _floor4(p)} for d, p in ranked]


def _replay(candidates, answers, model):
    probs = dict(candidates)
    for a in answers:
        p_yes = model.p_yes(a["question_id"], probs.keys())
        probs = update_boolean(probs, p_yes, a["value"])
    return probs


def _emergency(questions_asked):
    return {
        "state": "emergency",
        "hypotheses": [],
        "probabilities_calibrated": False,
        "questions_asked": questions_asked,
        "emergency_message": EMERGENCY_MESSAGE,
        "disclaimer_required": True,
    }


def step(symptom=None, state=None, answer=None, model=None, now=None):
    """Une étape de diagnostic sans état. Retourne le `data` du contrat.

    Exactement un de symptom (1er appel) ou state (+ answer, appels suivants).
    Par défaut : présélection hybride sur les cas synthétiques (model.get_model()).
    """
    model = model or get_model()
    if (symptom is None) == (state is None):
        raise ValueError("exactement un de symptom ou state")

    if symptom is not None:
        if is_emergency(symptom):
            return _emergency(0)
        candidates = model.preselect(symptom)
        answers = []
    else:
        payload = decode_state(state, now=now)
        symptom = payload["symptom"]
        candidates = {d: p for d, p in payload["candidates"]}
        answers = list(payload["answers"])
        pending = payload["pending"]
        if not isinstance(answer, dict) or pending is None or answer.get("question_id") != pending:
            raise AnswerError("UNKNOWN_QUESTION")
        if answer.get("value") not in model.question(pending)["options"]:
            raise AnswerError("INVALID_ANSWER_VALUE")
        answers.append({"question_id": pending, "value": answer["value"]})
        if is_emergency(symptom, answers):
            return _emergency(len(answers))

    probs = _replay(candidates, answers, model)
    # probabilités affichées et testées pour l'arrêt : calibrées si le modèle l'est
    calibrate = getattr(model, "calibrate", None)
    shown = calibrate(probs) if calibrate else probs
    # une question déjà posée ou déjà citée dans le symptôme n'est jamais reposée
    asked = [a["question_id"] for a in answers]
    mentioned = getattr(model, "mentioned", lambda text: [])(symptom)
    stats = {q: model.p_yes(q, probs.keys()) for q in model.question_ids()}
    best = choose_question(probs, stats, asked + list(mentioned))
    reason = should_stop(shown, len(answers), best[1] if best else None)

    data = {
        "hypotheses": _hypotheses(shown),
        "probabilities_calibrated": calibrate is not None,
        "questions_asked": len(answers),
        "disclaimer_required": True,
    }
    if reason:
        data["state"] = "final"
        data["stop_reason"] = reason
        return data

    question_id = best[0]
    data["state"] = "in_progress"
    data["next_question"] = model.question(question_id)
    data["diagnosis_state"] = encode_state(
        symptom, [[d, p] for d, p in candidates.items()], answers, question_id, now=now
    )
    return data