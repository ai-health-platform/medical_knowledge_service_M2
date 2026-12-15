"""Évaluation du service sur des cas HORS entraînement (validation + test) : recherche, diagnostic, rapport.

Les cas sont synthétiques : les chiffres mesurent la méthode sur ces données, pas la médecine.
"""
import math
import os
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone

from knowledge.diagnosis.baseline import SoftmaxClassifier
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
    return {1: "oui", 0: "non"}.get(case["evidence"].get(question_id), "ne_sait_pas")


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


def _naive_bayes_loop(model, query, case, max_steps=12):
    """Boucle de la référence 1 : a priori de toutes les maladies, questions par gain d'information."""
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
    return probs, asked, mentioned, reason


def run_naive_bayes(model, query, case, max_steps=12):
    """Référence 1 : naïve Bayes complète, sans présélection (toutes les maladies, a priori)."""
    probs, asked, _, reason = _naive_bayes_loop(model, query, case, max_steps)
    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"disease": d, "probability": p} for d, p in ranked[:5]], len(asked), reason


def get_classifier(model):
    """Classifieur supervisé de la référence 2, entraîné une fois sur l'entraînement seulement."""
    if getattr(model, "_baseline", None) is None:
        diseases = sorted({c["disease"] for c in model.train})
        model._baseline = SoftmaxClassifier(model.evidence_ids, diseases).fit(model.train)
    return model._baseline


def run_classifier(model, query, case, max_steps=12):
    """Référence 2 : mêmes questions et mêmes règles d'arrêt que la référence 1, décision finale par le
    classifieur supervisé à partir des réponses recueillies."""
    _, asked, mentioned, reason = _naive_bayes_loop(model, query, case, max_steps)
    evidence = {e: 1 for e in mentioned}
    for q in asked:
        if q in case["evidence"]:
            evidence[q] = case["evidence"][q]
    return get_classifier(model).top(evidence, 5), len(asked), reason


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
    """Méthode retenue sans puis avec calibration, naïve Bayes complète et classifieur supervisé."""
    out = {}
    with temperature(model, 1.0):
        out["Hybride + Bayes, sans calibration"] = _run_method(run_hybrid, model, queries, cases_by_id)
    out["Hybride + Bayes, calibrée (T=%.1f)" % model.temperature] = _run_method(
        run_hybrid, model, queries, cases_by_id)
    out["Naïve Bayes complète (réf. 1)"] = _run_method(run_naive_bayes, model, queries, cases_by_id)
    out["Classifieur supervisé (réf. 2)"] = _run_method(run_classifier, model, queries, cases_by_id)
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


# ---------------------------------------------------------------- rapport final (US10-4)

def _pct(x):
    return "%.1f %%" % (100 * x)


def _margin(p, n):
    """Demi-largeur de l'intervalle à 95 % (en points de pourcentage)."""
    return 196 * math.sqrt(max(p * (1 - p), 1e-9) / n)


def _env(name, default):
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def build_report(model, retrieval, diagnosis, n_retrieval, n_test):
    """Rapport d'évaluation et de calibration (texte Markdown), avec tous les chiffres issus des mesures."""
    lines = ["# Rapport d'évaluation et de calibration : module M2", ""]
    lines.append("Date : %s · jeu de cas : %s · cas : %d entraînement, %d validation, %d test · "
                 "recherche vectorielle : %s" % (
                     datetime.now(timezone.utc).strftime("%Y-%m-%d"), model.data_version, len(model.train),
                     len(model.validation), len(model.test), model.search.vectors.backend))
    lines += ["", "## 1. Protocole", "",
              "- Patients simulés : pour chaque cas hors entraînement, 1 à 3 preuves présentes sont tirées au hasard "
              "(graine fixe) et donnent le symptôme initial ; le patient répond ensuite selon les preuves du cas.",
              "- Recherche : %d cas hors entraînement (validation et test). Diagnostic : %d cas du jeu de test figé." % (
                  n_retrieval, n_test),
              "- Mêmes statistiques, mêmes règles d'arrêt et même choix de question (gain d'information) pour toutes "
              "les méthodes de diagnostic ; seule la façon d'obtenir les probabilités ou la décision finale change.",
              "- Le jeu de test n'a servi ni à régler les seuils ni à calibrer : la température est réglée sur la "
              "validation uniquement.", ""]

    # --- recherche
    lines += ["## 2. Recherche de cas (US6)", ""]
    rows = [[name, _pct(m["top1"]), _pct(m["top3"]), _pct(m["recall_k"]), "%.3f" % m["mrr"]]
            for name, m in retrieval.items()]
    lines += [fmt_table(["Méthode", "Top-1", "Top-3", "Recall@6", "MRR"], rows), ""]
    hybrid = retrieval["Hybride (RRF)"]
    singles = {n: m for n, m in retrieval.items() if n != "Hybride (RRF)"}
    best_single = max(singles, key=lambda n: singles[n]["top1"])
    gap = 100 * (hybrid["top1"] - singles[best_single]["top1"])
    margin = _margin(hybrid["top1"], n_retrieval)
    verdict = "écart non significatif" if abs(gap) <= margin else (
        "gain au-delà de l'incertitude" if gap > 0 else "perte au-delà de l'incertitude")
    lines.append("**Lecture :** l'hybride obtient %s en Top-1, contre %s pour la meilleure recherche seule (%s) : "
                 "écart de %+.1f point(s), pour une incertitude d'environ ±%.1f point(s) à 95 %% (%s)." % (
                     _pct(hybrid["top1"]), _pct(singles[best_single]["top1"]), best_single, gap, margin, verdict))
    lines.append("")

    # --- diagnostic
    lines += ["## 3. Diagnostic différentiel (US10)", ""]
    rows = [[name, _pct(m["top1"]), _pct(m["top3"]), _pct(m["top5"]), "%.2f" % m["questions"], "%.3f" % m["ece"]]
            for name, m in diagnosis.items()]
    lines += [fmt_table(["Méthode", "Top-1", "Top-3", "Top-5", "Questions (moy.)", "Erreur de calibration"], rows), ""]
    best = max(diagnosis, key=lambda n: diagnosis[n]["top1"])
    fewest = min(diagnosis, key=lambda n: diagnosis[n]["questions"])
    lines.append("**Lecture :** la meilleure précision Top-1 est obtenue par « %s » (%s, incertitude d'environ "
                 "±%.1f point(s) pour %d cas) ; le moins de questions est posé par « %s » (%.2f en moyenne)." % (
                     best, _pct(diagnosis[best]["top1"]), _margin(diagnosis[best]["top1"], n_test), n_test,
                     fewest, diagnosis[fewest]["questions"]))
    lines.append("")

    # --- calibration
    lines += ["## 4. Calibration (US8-7)", ""]
    report = model.calibration_report
    uncal = diagnosis["Hybride + Bayes, sans calibration"]
    cal = next(m for n, m in diagnosis.items() if n.startswith("Hybride + Bayes, calibrée"))
    if report:
        lines.append("- Température T = %.1f, réglée sur %d patients simulés de validation (p proportionnelle à p^(1/T))."
                     % (report["temperature"], report["n"]))
        lines.append("- Validation : erreur de calibration %.3f avant, %.3f après ; log-vraisemblance négative "
                     "%.3f avant, %.3f après." % (report["before"]["ece"], report["after"]["ece"],
                                                  report["before"]["nll"], report["after"]["nll"]))
    else:
        lines.append("- Température imposée par DIAG_CALIBRATION_T : %.1f." % model.temperature)
    lines.append("- Test : erreur de calibration %.3f sans calibration, %.3f avec ; questions en moyenne %.2f contre "
                 "%.2f ; Top-1 %s contre %s." % (uncal["ece"], cal["ece"], uncal["questions"], cal["questions"],
                                                 _pct(uncal["top1"]), _pct(cal["top1"])))
    lines.append("")

    # --- seuils
    lines += ["## 5. Seuils retenus (DV-09)", ""]
    rows = [
        ["Confiance d'arrêt (calibrée)", _env("DIAG_CONFIDENCE_STOP", "0.75"), "valeur de départ"],
        ["Écart minimal avec la 2e maladie", "0.10", "valeur de départ"],
        ["Questions minimales avant arrêt sur confiance", _env("DIAG_MIN_QUESTIONS", "2"),
         "ajout non prévu par le guide"],
        ["Questions maximales", _env("DIAG_MAX_QUESTIONS", "8"), "valeur de départ"],
        ["Gain d'information minimal", "0.01 bit", "valeur de départ"],
        ["Cas retenus avant regroupement (N)", _env("DIAG_CASES_N", "30"), "valeur de départ"],
        ["Maladies candidates (K)", _env("DIAG_TOP_K", "6"), "valeur de départ"],
        ["Température du softmax de présélection", _env("DIAG_TEMPERATURE", "0.1"), "non réglée sur la validation"],
        ["Température de calibration", "%.1f" % model.temperature, "réglée sur la validation"],
    ]
    lines += [fmt_table(["Paramètre", "Valeur", "Statut"], rows), "",
              "Ces valeurs sont à valider avec le professeur : aucune n'a été optimisée sur le jeu de test.", ""]

    # --- limites et conclusion
    lines += ["## 6. Limites", "",
              ("- Données du fichier %s (à décrire : source, synthétiques ou non) : les probabilités n'ont aucune "
               "valeur médicale." % model.data_version) if model.data_version.startswith("dataset-") else
              "- Données synthétiques : les profils de maladies sont inventés ; les probabilités n'ont aucune valeur "
              "médicale.",
              "- Nombre limité de maladies (%d) et patients simulés : les scores sont plus élevés que sur de vrais dossiers." % len(
                  {c["disease"] for c in model.train}),
              "- Embeddings par hachage (hors ligne), pas un modèle sémantique : le gain de la recherche vectorielle "
              "est sous-estimé.",
              "- Jeu de test de %d cas : l'incertitude est de l'ordre de ±%.0f points sur le Top-1." % (
                  n_test, _margin(0.7, n_test)),
              "- La liste des signes graves (urgence) est provisoire et à valider (DV-11).", "",
              "## 7. Conclusion", "",
              "- Recherche : %s" % ("l'hybride est au moins équivalent aux recherches seules." if gap >= -margin else
                                    "l'hybride est en retrait par rapport à « %s »." % best_single),
              "- Diagnostic : la calibration %s l'erreur de calibration sur le test (%.3f contre %.3f)." % (
                  "réduit" if cal["ece"] < uncal["ece"] else "ne réduit pas", cal["ece"], uncal["ece"]),
              "- Référence supervisée : %s en Top-1 contre %s pour la méthode retenue calibrée." % (
                  _pct(diagnosis["Classifieur supervisé (réf. 2)"]["top1"]), _pct(cal["top1"])),
              "- %s" % _retained_vs_reference(diagnosis, cal, n_test),
              "- La méthode retenue est conservée seulement si elle apporte un avantage mesuré ou si l'explicabilité "
              "justifie son coût (guide, section 10) : lire ces chiffres avec le professeur.", ""]
    return "\n".join(lines)


def _retained_vs_reference(diagnosis, cal, n_test):
    """Phrase de comparaison entre la méthode retenue calibrée et la naïve Bayes complète."""
    ref = diagnosis["Naïve Bayes complète (réf. 1)"]
    gap = 100 * (cal["top1"] - ref["top1"])
    margin = _margin(cal["top1"], n_test)
    verdict = "au-delà" if abs(gap) > margin else "dans la limite"
    fewer = "moins" if cal["questions"] < ref["questions"] else "autant ou plus"
    return ("Méthode retenue contre naïve Bayes complète : Top-1 %s contre %s (écart de %+.1f point(s), %s de "
            "l'incertitude d'environ ±%.1f point(s)) ; %s de questions (%.2f contre %.2f)." % (
                _pct(cal["top1"]), _pct(ref["top1"]), gap, verdict, margin, fewer,
                cal["questions"], ref["questions"]))