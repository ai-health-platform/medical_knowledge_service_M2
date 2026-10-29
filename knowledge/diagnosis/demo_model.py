"""Modèle FICTIF temporaire pour le mini MVP du diagnostic.

À remplacer par preselect.py (recherche hybride sur les cas synthétiques)
et stats.py (P(e | d) calculé sur le jeu d'entraînement). Valeurs inventées.
"""

OPTIONS = ["oui", "non", "ne_sait_pas"]

PRIORS = {"grippe": 0.4, "rhume": 0.3, "bronchite": 0.2, "angine": 0.1}

QUESTIONS = {
    "fievre": {
        "text": "Avez-vous de la fièvre ?",
        "p_yes": {"grippe": 0.9, "rhume": 0.2, "bronchite": 0.4, "angine": 0.5},
    },
    "toux_seche": {
        "text": "Avez-vous une toux sèche ?",
        "p_yes": {"grippe": 0.3, "rhume": 0.5, "bronchite": 0.8, "angine": 0.1},
    },
    "douleur_gorge": {
        "text": "Avez-vous mal à la gorge ?",
        "p_yes": {"grippe": 0.3, "rhume": 0.5, "bronchite": 0.2, "angine": 0.95},
    },
    "courbatures": {
        "text": "Avez-vous des courbatures ?",
        "p_yes": {"grippe": 0.85, "rhume": 0.2, "bronchite": 0.3, "angine": 0.15},
    },
    "nez_qui_coule": {
        "text": "Avez-vous le nez qui coule ?",
        "p_yes": {"grippe": 0.4, "rhume": 0.9, "bronchite": 0.2, "angine": 0.1},
    },
}


class DemoModel:
    def preselect(self, symptom):
        total = sum(PRIORS.values())
        return {d: p / total for d, p in PRIORS.items()}

    def question_ids(self):
        return sorted(QUESTIONS)

    def question(self, question_id):
        return {
            "question_id": question_id,
            "text": QUESTIONS[question_id]["text"],
            "answer_type": "boolean",
            "options": list(OPTIONS),
        }

    def p_yes(self, question_id, diseases):
        table = QUESTIONS[question_id]["p_yes"]
        return {d: table.get(d, 0.5) for d in diseases}


DEFAULT = DemoModel()