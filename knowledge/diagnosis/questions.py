"""ROLE : Catalogue des questions (id, texte français, answer_type, options) et choix de la question suivante par gain d'information attendu parmi les preuves non encore posées.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import math

from knowledge.diagnosis.bayes import update_boolean


def entropy(probs):
    """H(D) = - somme de p_d x log2(p_d)."""
    return -sum(p * math.log2(p) for p in probs.values() if p > 0)


def expected_gain(probs, p_yes):
    """Gain d'information attendu d'une question oui/non.

    probs : {maladie: probabilité actuelle}
    p_yes : {maladie: P(oui | maladie)}
    Gain(e) = H(D) - somme sur v de P(e = v) x H(D | e = v)
    """
    p_oui = sum(probs[d] * p_yes.get(d, 0.0) for d in probs)
    expected = 0.0
    for value, p_value in (("oui", p_oui), ("non", 1 - p_oui)):
        if p_value <= 0:
            continue
        expected += p_value * entropy(update_boolean(probs, p_yes, value))
    return entropy(probs) - expected


def choose_question(probs, stats, asked):
    """Choisit la question au gain maximal parmi celles non encore posées.

    stats : {question_id: {maladie: P(oui | maladie)}}
    asked : ensemble ou liste des question_id déjà posés (jamais reposés)
    Retourne (question_id, gain) ou None s'il ne reste aucune question.
    En cas d'égalité, l'ordre alphabétique des identifiants décide (résultat déterministe).
    """
    asked = set(asked)
    best = None
    for question_id in sorted(stats):
        if question_id in asked:
            continue
        gain = expected_gain(probs, stats[question_id])
        if best is None or gain > best[1] + 1e-12:
            best = (question_id, gain)
    return best