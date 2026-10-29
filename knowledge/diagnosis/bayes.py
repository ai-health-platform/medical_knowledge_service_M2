"""ROLE : Mise à jour bayésienne des probabilités pour une réponse oui/non ; ne_sait_pas = aucune modification.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import math

UNKNOWN_VALUES = {None, "ne_sait_pas", "ne sait pas", "inconnu"}
EPSILON = 1e-12


def laplace(n, total, n_values=2):
    """P(e = v | d) lissé : (n + 1) / (N + nombre de valeurs possibles)."""
    return (n + 1) / (total + n_values)


def normalize(log_p):
    """Transforme des logarithmes de probabilités en probabilités de somme 1."""
    top = max(log_p.values())
    exps = {d: math.exp(v - top) for d, v in log_p.items()}
    total = sum(exps.values())
    return {d: v / total for d, v in exps.items()}


def update(probs, likelihoods, value="oui"):
    """Mise à jour bayésienne : P(d | e = v) proportionnelle à P(d) x P(e = v | d).

    probs : {maladie: probabilité actuelle}
    likelihoods : {maladie: P(e = v | d)} pour la réponse reçue
    value : réponse ; une valeur inconnue ne modifie rien
    """
    if value in UNKNOWN_VALUES:
        return dict(probs)
    log_p = {}
    for disease, p in probs.items():
        lik = likelihoods.get(disease, EPSILON)
        log_p[disease] = math.log(max(p, EPSILON)) + math.log(max(lik, EPSILON))
    return normalize(log_p)


def update_boolean(probs, p_yes_by_disease, value):
    """Réponse oui/non : P(oui | d) fourni par maladie, P(non | d) = 1 - P(oui | d)."""
    if value in UNKNOWN_VALUES:
        return dict(probs)
    if value == "oui":
        likelihoods = dict(p_yes_by_disease)
    elif value == "non":
        likelihoods = {d: 1 - p for d, p in p_yes_by_disease.items()}
    else:
        raise ValueError("valeur booléenne attendue : oui, non ou ne_sait_pas")
    return update(probs, likelihoods, value)