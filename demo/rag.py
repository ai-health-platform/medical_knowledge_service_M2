"""RAG hybride sur les cas du fichier : BM25 + recherche vectorielle + fusion RRF.

On réutilise la recherche hybride du projet (dossier knowledge/retrieval). Chaque cas d'entraînement devient un
petit document : les questions auxquelles le patient a répondu « Oui ». Le formulaire donne la requête.
"""
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # racine du dépôt (contient knowledge/)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge.retrieval.search import HybridSearch  # noqa: E402
from knowledge.retrieval.text import tokenize  # noqa: E402

# mots des questions sans valeur pour la recherche ("Avez-vous déjà eu ... ?")
GENERIC = {"avez", "etes", "eu", "ete", "connu", "deja", "quelque", "part", "lien", "raison", "consultation"}


def clean_text(text):
    return " ".join(t for t in tokenize(text) if t not in GENERIC)


def rank_diseases(doc_ids, case_disease):
    """Classement des maladies : somme de 1 / (60 + rang) des cas retrouvés."""
    scores = defaultdict(float)
    for position, doc in enumerate(doc_ids, start=1):
        scores[case_disease[doc]] += 1.0 / (60 + position)
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


class CaseRAG:
    def __init__(self, model, cases):
        self.model = model
        train = cases[cases["split"] == "train"]
        self.case_ids = list(train.index)
        self.case_disease = list(train["maladie"])
        self.qtext = {q["id"]: q["text"] for q in model.questions}
        docs = [" ".join(clean_text(self.qtext[q]) for q, v in ev.items() if v == 1) for ev in train["evidence"]]
        self.search = HybridSearch().build(docs)

    def query_text(self, symptom_ids):
        return " ".join(clean_text(self.qtext[q]) for q in symptom_ids).strip()

    def retrieve(self, symptom_ids, n=30, temperature=0.1, blend=0.15):
        """Retourne les probabilités de départ et le détail de la recherche, ou None si rien n'est trouvé.

        blend : part de la fréquence des maladies mélangée aux résultats, pour ne jamais exclure
        définitivement une maladie sur la seule recherche.
        """
        query = self.query_text(symptom_ids)
        hits = self.search.search(query, n) if query else []
        if not hits:
            return None
        scores = defaultdict(float)
        for h in hits:
            scores[self.case_disease[h["id"]]] += h["rrf"]
        best = max(scores.values())
        exps = {d: math.exp((s - best) / temperature) for d, s in scores.items()}
        total = sum(exps.values())
        presel = np.array([exps.get(d, 0.0) / total for d in self.model.diseases])
        base = (1 - blend) * presel + blend * self.model.prior
        base = base / base.sum()
        rows = [{"Cas": self.case_ids[h["id"]], "Maladie": self.case_disease[h["id"]],
                 "Rang BM25": str(h["bm25_rank"] or "—"), "Rang vectoriel": str(h["vector_rank"] or "—"),
                 "Score RRF": round(h["rrf"], 4)} for h in hits[:10]]
        return {"query": query, "presel": presel, "base": base, "hits": rows, "n_hits": len(hits)}