"""ROLE : Fusion RRF : score(d) = Σ 1/(60 + rang_i(d)) sur les listes BM25 et FAISS ; fonction pure, testée à la main.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
def rrf(rankings, k=60):
    """Fusion par rang : score(d) = somme sur les listes de 1 / (k + rang), rang à partir de 1.

    rankings : liste de listes d'identifiants, du meilleur au moins bon.
    Retourne [(identifiant, score)] triés par score décroissant (égalités : identifiant croissant).
    """
    scores = {}
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))