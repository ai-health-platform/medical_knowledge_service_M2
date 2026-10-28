"""ROLE : 1er appel : recherche hybride sur les cas (N=30), regroupement par maladie, Top-K (6), probabilités initiales par softmax avec température.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import math
import os
from collections import defaultdict


def _env_number(name, default, cast):
    value = os.environ.get(name)
    return cast(value) if value not in (None, "") else default


def preselect(symptom, search, cases, n=None, k=None, temperature=None):
    """Recherche hybride -> N meilleurs cas -> regroupement par maladie -> Top-K -> softmax.

    Retourne {maladie: probabilité initiale} (somme = 1).
    """
    n = _env_number("DIAG_CASES_N", 30, int) if n is None else n
    k = _env_number("DIAG_TOP_K", 6, int) if k is None else k
    temperature = _env_number("DIAG_TEMPERATURE", 0.1, float) if temperature is None else temperature

    hits = search.search(symptom, n)
    scores = defaultdict(float)
    for hit in hits:
        scores[cases[hit["id"]]["disease"]] += hit["rrf"]
    if not scores:
        return {}
    top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    best = top[0][1]
    exps = {d: math.exp((s - best) / temperature) for d, s in top}
    total = sum(exps.values())
    return {d: v / total for d, v in exps.items()}