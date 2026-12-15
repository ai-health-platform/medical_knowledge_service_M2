"""ROLE : Chargement des cas patients SYNTHÉTIQUES (maladie + preuves) et transformation en documents indexables (CaseRecord, Evidence).

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
"""Cas patients SYNTHÉTIQUES (100 % fictifs, graine fixe) : maladie + preuves structurées.

Les profils ci-dessous sont inventés pour le mini MVP : ils ne sont pas des données médicales.
Un vrai jeu de type DDXPlus pourra les remplacer sans changer le reste du code.
"""
import os
import random
import sys

from knowledge.diagnosis import dataset

DATA_VERSION = "synthetic-v1"

# preuve -> (texte de la question, mots-clés indexés pour la recherche lexicale et vectorielle)
EVIDENCE = {
    "fievre": ("Avez-vous de la fièvre ?", ["fievre", "temperature", "chaud"]),
    "toux_seche": ("Avez-vous une toux sèche ?", ["toux", "seche"]),
    "toux_grasse": ("Avez-vous une toux avec des crachats ?", ["toux", "grasse", "crachats"]),
    "douleur_gorge": ("Avez-vous mal à la gorge ?", ["gorge", "mal", "douleur"]),
    "courbatures": ("Avez-vous des courbatures ?", ["courbatures", "musculaires"]),
    "nez_qui_coule": ("Avez-vous le nez qui coule ?", ["nez", "coule"]),
    "essoufflement": ("Avez-vous du mal à respirer ?", ["essoufflement", "souffle", "respirer"]),
    "eternuements": ("Éternuez-vous souvent ?", ["eternuements", "eternue"]),
    "fatigue": ("Vous sentez-vous très fatigué ?", ["fatigue", "epuisement"]),
    "frissons": ("Avez-vous des frissons ?", ["frissons"]),
    "maux_tete": ("Avez-vous mal à la tête ?", ["maux", "tete", "migraine"]),
}

# maladie -> probabilité de chaque preuve (fictive)
PROFILES = {
    "grippe": {"fievre": 0.9, "toux_seche": 0.6, "toux_grasse": 0.1, "douleur_gorge": 0.3,
               "courbatures": 0.85, "nez_qui_coule": 0.4, "essoufflement": 0.1,
               "eternuements": 0.2, "fatigue": 0.8, "frissons": 0.7, "maux_tete": 0.6},
    "rhume": {"fievre": 0.2, "toux_seche": 0.4, "toux_grasse": 0.1, "douleur_gorge": 0.5,
              "courbatures": 0.2, "nez_qui_coule": 0.9, "essoufflement": 0.02,
              "eternuements": 0.8, "fatigue": 0.3, "frissons": 0.1, "maux_tete": 0.3},
    "bronchite": {"fievre": 0.4, "toux_seche": 0.4, "toux_grasse": 0.8, "douleur_gorge": 0.2,
                  "courbatures": 0.3, "nez_qui_coule": 0.2, "essoufflement": 0.4,
                  "eternuements": 0.1, "fatigue": 0.5, "frissons": 0.2, "maux_tete": 0.2},
    "angine": {"fievre": 0.6, "toux_seche": 0.1, "toux_grasse": 0.05, "douleur_gorge": 0.95,
               "courbatures": 0.15, "nez_qui_coule": 0.1, "essoufflement": 0.02,
               "eternuements": 0.05, "fatigue": 0.4, "frissons": 0.3, "maux_tete": 0.3},
    "pneumonie": {"fievre": 0.9, "toux_seche": 0.2, "toux_grasse": 0.8, "douleur_gorge": 0.1,
                  "courbatures": 0.4, "nez_qui_coule": 0.05, "essoufflement": 0.8,
                  "eternuements": 0.02, "fatigue": 0.8, "frissons": 0.8, "maux_tete": 0.3},
    "allergie": {"fievre": 0.02, "toux_seche": 0.3, "toux_grasse": 0.02, "douleur_gorge": 0.2,
                 "courbatures": 0.02, "nez_qui_coule": 0.8, "essoufflement": 0.1,
                 "eternuements": 0.95, "fatigue": 0.2, "frissons": 0.02, "maux_tete": 0.2},
}


def generate_cases(per_disease=60, seed=42):
    """Liste déterministe de cas : {"id", "disease", "evidence": {preuve: 0 ou 1}}."""
    rng = random.Random(seed)
    cases = []
    for disease in sorted(PROFILES):
        for _ in range(per_disease):
            evidence = {e: 1 if rng.random() < p else 0 for e, p in sorted(PROFILES[disease].items())}
            cases.append({"disease": disease, "evidence": evidence})
    rng.shuffle(cases)
    for i, case in enumerate(cases):
        case["id"] = i
    return cases


def split_cases(cases):
    """Séparation unique et figée : entraînement 70 %, validation 20 %, test 10 % (selon l'identifiant)."""
    train, validation, test = [], [], []
    for case in cases:
        bucket = case["id"] % 10
        (train if bucket < 7 else validation if bucket < 9 else test).append(case)
    return train, validation, test


def case_text(case):
    """Document indexable : mots-clés des preuves présentes (les preuves, pas un dialogue)."""
    words = []
    for evidence_id, value in sorted(case["evidence"].items()):
        if value == 1:
            words.extend(EVIDENCE[evidence_id][1])
    return " ".join(words)


# ---------------------------------------------------------------- jeu de données réel du projet (CSV / XLSX)
# Si DIAG_DATA_FILE est défini, les cas inventés ci-dessus sont remplacés par ceux du fichier.
# Sans cette variable (et pendant `manage.py test`), rien ne change.
DATA_FILE = "" if sys.argv[1:2] == ["test"] else os.environ.get("DIAG_DATA_FILE", "")

if DATA_FILE:
    EVIDENCE, _DATASET_CASES, DATA_VERSION = dataset.load(
        DATA_FILE,
        top_diseases=int(os.environ.get("DIAG_DATA_TOP_DISEASES") or 0),  # 0 = toutes
        max_per_disease=int(os.environ.get("DIAG_DATA_MAX_PER_DISEASE") or 100),
        min_count=int(os.environ.get("DIAG_DATA_MIN_COUNT") or 20),
    )

    def generate_cases(per_disease=60, seed=42):
        """Cas lus dans le fichier de données (les arguments sont sans effet)."""
        return list(_DATASET_CASES)
