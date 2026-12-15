"""Calibration par température : p_d proportionnel à p_d^(1/T), réglée sur la VALIDATION seulement."""
import math
from collections import defaultdict

from knowledge.diagnosis.bayes import update_boolean
from knowledge.diagnosis.queries import make_queries
from knowledge.diagnosis.questions import choose_question
from knowledge.diagnosis.stop import should_stop

GRID = [round(0.5 + 0.1 * i, 1) for i in range(56)]  # 0,5 à 6,0


def apply_temperature(probs, t):
    """T > 1 aplatit les probabilités (corrige un excès de confiance), T < 1 les accentue."""
    if not probs or t == 1:
        return dict(probs)
    logs = {d: math.log(max(p, 1e-12)) / t for d, p in probs.items()}
    top = max(logs.values())
    exps = {d: math.exp(v - top) for d, v in logs.items()}
    total = sum(exps.values())
    return {d: v / total for d, v in exps.items()}


def nll(samples, t):
    """Log-vraisemblance négative moyenne de la vraie maladie."""
    total = 0.0
    for probs, true in samples:
        total -= math.log(max(apply_temperature(probs, t).get(true, 0.0), 1e-12))
    return total / len(samples)


def fit_temperature(samples, grid=GRID):
    """Température qui minimise la log-vraisemblance négative sur les échantillons de validation."""
    if not samples:
        return 1.0
    return min(grid, key=lambda t: (nll(samples, t), t))


def calibration_error(pairs, bins=5):
    """Erreur de calibration moyenne : écart entre confiance annoncée et réussite observée."""
    if not pairs:
        return 0.0
    buckets = defaultdict(list)
    for confidence, correct in pairs:
        buckets[min(int(confidence * bins), bins - 1)].append((confidence, correct))
    error = 0.0
    for items in buckets.values():
        mean_conf = sum(c for c, _ in items) / len(items)
        accuracy = sum(1 for _, ok in items if ok) / len(items)
        error += len(items) / len(pairs) * abs(mean_conf - accuracy)
    return error


def simulate_posterior(model, text, case, max_steps=12):
    """Probabilités finales (non calibrées) d'un patient simulé : même boucle que le moteur, sans jeton."""
    probs = model.preselect(text)
    mentioned = list(model.mentioned(text))
    asked = []
    for _ in range(max_steps):
        stats = {e: model.p_yes(e, probs.keys()) for e in model.question_ids()}
        best = choose_question(probs, stats, asked + mentioned)
        if should_stop(probs, len(asked), best[1] if best else None):
            break
        asked.append(best[0])
        answer = {1: "oui", 0: "non"}.get(case["evidence"].get(best[0]), "ne_sait_pas")
        probs = update_boolean(probs, model.p_yes(best[0], probs.keys()), answer)
    return probs


def collect_samples(model):
    """(probabilités finales, vraie maladie) pour chaque patient simulé de la validation."""
    by_id = {c["id"]: c for c in model.validation}
    return [(simulate_posterior(model, q["text"], by_id[q["id"]]), q["disease"])
            for q in make_queries(model.validation)]


def report(samples, t):
    """Mesures sur la validation avant (T = 1) et après calibration."""
    def measures(temp):
        pairs = []
        for probs, true in samples:
            cal = apply_temperature(probs, temp)
            top = max(cal, key=cal.get)
            pairs.append((cal[top], top == true))
        return {"ece": calibration_error(pairs), "nll": nll(samples, temp)}
    return {"temperature": t, "n": len(samples), "before": measures(1.0), "after": measures(t)}