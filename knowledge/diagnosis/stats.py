"""ROLE : Statistiques sur le jeu d'entraînement : P(maladie) et P(preuve | maladie) avec lissage de Laplace ; versionnées.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from collections import Counter


def compute_stats(train_cases, evidence_ids):
    """Statistiques sur l'entraînement seulement : P(maladie) et P(preuve = oui | maladie), lissage de Laplace."""
    counts = Counter(c["disease"] for c in train_cases)
    total = sum(counts.values())
    diseases = sorted(counts)
    prior = {d: counts[d] / total for d in diseases}
    p_yes = {e: {} for e in evidence_ids}
    for disease in diseases:
        subset = [c for c in train_cases if c["disease"] == disease]
        for e in evidence_ids:
            # seuls les cas où la question a été posée comptent
            n = sum(1 for c in subset if e in c["evidence"])
            yes = sum(c["evidence"].get(e, 0) for c in subset)
            p_yes[e][disease] = (yes + 1) / (n + 2)
    return {"prior": prior, "p_yes": p_yes}