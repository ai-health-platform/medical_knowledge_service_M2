"""Évalue le RAG hybride sur le jeu de test, avec les mêmes patients simulés pour toutes les méthodes.

Pour chaque cas de test, on tire au hasard (graine fixe) jusqu'à 3 symptômes à « Oui » : ce sont les cases
que le patient aurait cochées dans le formulaire. Usage : python demo/evaluate_rag.py
"""
import json
import random
from pathlib import Path

import pandas as pd

from engine import NBModel, run_adaptive
from rag import CaseRAG, rank_diseases

OUT = Path(__file__).resolve().parent / "output"


def main():
    model = NBModel.from_dict(json.loads((OUT / "model.json").read_text(encoding="utf-8")))
    cases = pd.read_csv(OUT / "cases.csv", index_col="id")
    cases["evidence"] = cases["evidence"].apply(json.loads)
    rag = CaseRAG(model, cases)
    test = cases[cases["split"] == "test"]

    names = ["BM25 seul", "Vectoriel seul", "Hybride (RRF)"]
    hits = {n: [0, 0] for n in names}                       # top1, top3
    start_top1 = 0
    adaptive = {"RAG hybride + questions": [0, 0, 0], "Bayes seul + questions": [0, 0, 0]}  # top1, top3, nb questions
    n = 0
    for case_id, row in test.iterrows():
        yes_ids = sorted(q for q, v in row["evidence"].items() if v == 1)
        if not yes_ids:
            continue
        chosen = sorted(random.Random(case_id).sample(yes_ids, min(3, len(yes_ids))))
        query = rag.query_text(chosen)
        truth = row["maladie"]
        n += 1

        lists = {
            "BM25 seul": rag.search.search_bm25(query, 30),
            "Vectoriel seul": rag.search.search_vector(query, 30),
            "Hybride (RRF)": [h["id"] for h in rag.search.search(query, 30)],
        }
        for name, docs in lists.items():
            ranking = rank_diseases(docs, rag.case_disease)
            hits[name][0] += ranking[:1] == [truth]
            hits[name][1] += truth in ranking[:3]

        result = rag.retrieve(chosen)
        base_rag = result["base"] if result else model.prior
        start_top1 += model.top(base_rag, 1)[0][0] == truth
        base_bayes = model.posterior({q: 1 for q in chosen})
        for name, base in (("RAG hybride + questions", base_rag), ("Bayes seul + questions", base_bayes)):
            probs, steps, _ = run_adaptive(model, row["evidence"], base=base, exclude=chosen)
            ranking = [d for d, _ in model.top(probs, 3)]
            adaptive[name][0] += ranking[:1] == [truth]
            adaptive[name][1] += truth in ranking
            adaptive[name][2] += len(steps)

    lines = ["# Évaluation du RAG hybride (jeu de test, %d patients simulés)" % n, "",
             "| Méthode | Top-1 | Top-3 | Questions (moy.) |", "|---|---|---|---|"]
    for name in names:
        lines.append("| Recherche de cas : %s | %.3f | %.3f | — |" % (name, hits[name][0] / n, hits[name][1] / n))
    for name, (t1, t3, q) in adaptive.items():
        lines.append("| %s | %.3f | %.3f | %.1f |" % (name, t1 / n, t3 / n, q / n))
    lines += ["", "Départ du RAG hybride seul (avant les questions) : Top-1 %.3f" % (start_top1 / n), "",
              "Les symptômes de départ sont 1 à 3 réponses « Oui » du dossier ; les questions ne portent que sur "
              "des réponses présentes dans le dossier."]
    report = "\n".join(lines)
    print(report)
    (OUT / "rag_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()