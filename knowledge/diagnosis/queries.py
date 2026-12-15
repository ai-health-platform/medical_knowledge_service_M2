"""Symptômes en langage naturel construits à partir des cas (évaluation et calibration)."""
import random

from knowledge.diagnosis import cases as case_module

PHRASES = {
    "fievre": "j'ai de la fièvre", "toux_seche": "toux sèche", "toux_grasse": "toux avec crachats",
    "douleur_gorge": "mal à la gorge", "courbatures": "courbatures", "nez_qui_coule": "nez qui coule",
    "essoufflement": "essoufflement", "eternuements": "éternuements", "fatigue": "très fatigué",
    "frissons": "frissons", "maux_tete": "maux de tête",
}


def _phrase(evidence_id):
    if case_module.DATA_FILE:
        return " ".join(case_module.EVIDENCE[evidence_id][1])
    return PHRASES[evidence_id]


def make_queries(cases, max_evidence=3, seed=7):
    """Un symptôme en langage naturel par cas (jusqu'à 3 preuves présentes, choix déterministe)."""
    queries = []
    for case in cases:
        present = [e for e in sorted(case["evidence"]) if case["evidence"][e] == 1]
        if not present:
            continue
        rng = random.Random(seed * 100003 + case["id"])
        chosen = sorted(rng.sample(present, min(max_evidence, len(present))))
        queries.append({"id": case["id"], "disease": case["disease"], "evidence": chosen,
                        "text": ", ".join(_phrase(e) for e in chosen)})
    return queries