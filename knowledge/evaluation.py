"""Évaluation du service sur des cas HORS entraînement (validation + test) : recherche et diagnostic.

Les cas sont synthétiques : les chiffres mesurent la méthode sur ces données, pas la médecine.
"""
from collections import defaultdict
from contextlib import contextmanager

from knowledge.diagnosis.bayes import update_boolean
from knowledge.diagnosis.calibration import calibration_error as _calibration_error
from knowledge.diagnosis.engine import step
from knowledge.diagnosis.queries import PHRASES, make_queries  # noqa: F401
from knowledge.diagnosis.questions import choose_question
from knowledge.diagnosis.stop import should_stop


def held_out(model):
    """Cas jamais utilisés pour construire l'index ni les statistiques."""
    return model.validation + model.test


# ---------------------------------------------------------------- recherche (US6)

def _rank_diseases(docs, train, n):
    """Classement des maladies : somme de 1 / (60 + rang) des cas retrouvés (mêmes règles pour les 3 méthodes)."""
    scores = defaultdict(float)
    for position, doc in enumerate(docs[:n], start=1):
        scores[train[doc]["disease"]] += 1.0 / (60 + position)
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def evaluate_retrieval(model, queries, n=30, k=6):
    """BM25 seul, recherche vectorielle seule et hybride : top-1, top-3, recall@K, MRR."""
    search = model.search
    methods = {"BM25 seul": [], "Vectoriel seul": [], "Hybride (RRF)": []}
    for q in queries:
        bm25_docs = search.search_bm25(q["text"], n)
        vec_docs = search.search_vector(q["text"], n)
        hybrid_docs = [h["id"] for h in search.search(q["text"], n)]
        methods["BM25 seul"].append((q, _rank_diseases(bm25_docs, model.train, n)))
        methods["Vectoriel seul"].append((q, _rank_diseases(vec_docs, model.train, n)))
        methods["Hybride (RRF)"].append((q, _rank_diseases(hybrid_docs, model.train, n)))
    results = {}
    for name, rows in methods.items():
        results[name] = _retrieval_metrics(rows, k)
    return results


def _retrieval_metrics(rows, k):
    total = len(rows)
    top1 = top3 = topk = 0
    mrr = 0.0
    for q, ranking in rows:
        true = q["disease"]
        if true in ranking:
            rank = ranking.index(true) + 1
            mrr += 1.0 / rank
            top1 += rank == 1
            top3 += rank <= 3
            topk += rank <= k
    return {"n": total, "top1": top1 / total, "top3": top3 / total,
            "recall_k": topk / total, "mrr": mrr / total}


# ---------------------------------------------------------------- diagnostic (US10)

def _answer(case, question_id):
    return "oui" if case["evidence"].get(question_id) == 1 else "non"


def run_hybrid(model, query, case, now=1000, max_steps=12):
    """Méthode retenue : présélection hybride puis boucle bayésienne, via le moteur réel."""
    data = step(symptom=query["text"], model=model, now=now)
    for _ in range(max_steps):
        if data["state"] != "in_progress":
            break
        q = data["next_question"]["question_id"]
        data = step(state=data["diagnosis_state"],
                    answer={"question_id": q, "value": _answer(case, q)}, model=model, now=now)
    return data["hypotheses"], data["questions_asked"], data.get("stop_reason")


def run_naive_bayes(model, query, case, max_steps=12):
    """Référence 1 : naïve Bayes complète, sans présélection (toutes les maladies, a priori)."""
    probs = dict(model.stats["prior"])
    asked = []
    mentioned = list(model.mentioned(query["text"]))
    for e in mentioned:  # les preuves citées dans le symptôme sont des réponses « oui »
        probs = update_boolean(probs, model.p_yes(e, probs.keys()), "oui")
    reason = None
    for _ in range(max_steps):
        stats = {e: model.p_yes(e, probs.keys()) for e in model.question_ids()}
        best = choose_question(probs, stats, asked + mentioned)
        reason = should_stop(probs, len(asked), best[1] if best else None)
        if reason:
            break
        q = best[0]
        asked.append(q)
        probs = update_boolean(probs, model.p_yes(q, probs.keys()), _answer(case, q))
    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"disease": d, "probability": p} for d, p in ranked[:5]], len(asked), reason


@contextmanager
def temperature(model, value):
    """Fixe temporairement la température de calibration du modèle (1.0 = sans calibration)."""
    previous = model.temperature
    model.temperature = value
    try:
        yield
    finally:
        model.temperature = previous


def _run_method(runner, model, queries, by_id):
    top1 = top3 = top5 = 0
    questions, pairs = [], []
    for q in queries:
        hyps, asked, _ = runner(model, q, by_id[q["id"]])
        ranking = [h["disease"] for h in hyps]
        true = q["disease"]
        top1 += bool(ranking and ranking[0] == true)
        top3 += true in ranking[:3]
        top5 += true in ranking[:5]
        questions.append(asked)
        if hyps:
            pairs.append((hyps[0]["probability"], ranking[0] == true))
    n = len(queries)
    return {"n": n, "top1": top1 / n, "top3": top3 / n, "top5": top5 / n,
            "questions": sum(questions) / n, "max_questions": max(questions),
            "ece": _calibration_error(pairs)}


def evaluate_diagnosis(model, queries, cases_by_id):
    """Méthode retenue sans puis avec calibration, et naïve Bayes complète."""
    out = {}
    with temperature(model, 1.0):
        out["Hybride + Bayes, sans calibration"] = _run_method(run_hybrid, model, queries, cases_by_id)
    out["Hybride + Bayes, calibrée (T=%.1f)" % model.temperature] = _run_method(
        run_hybrid, model, queries, cases_by_id)
    out["Naïve Bayes complète (réf. 1)"] = _run_method(run_naive_bayes, model, queries, cases_by_id)
    return out


def fmt_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def select_cases(model, which):
    if which == "test":
        return model.test
    if which == "validation":
        return model.validation
    return held_out(model)


def cases_by_id(model):
    return {c["id"]: c for c in model.train + model.validation + model.test}