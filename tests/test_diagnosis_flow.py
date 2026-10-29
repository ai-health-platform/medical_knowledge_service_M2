"""ROLE : Diagnostic complet de bout en bout, rejouable, hypothèses triées et ≤ 1 au total.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import os
import unittest

from knowledge.diagnosis.demo_model import DEFAULT as DEMO
from knowledge.diagnosis.engine import AnswerError, step
from knowledge.diagnosis.state import StateError

NOW = 1000


def setup_env():
    os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
    os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
    os.environ["MAX_STATE_CHARS"] = "4096"
    os.environ["DIAG_MAX_QUESTIONS"] = "8"
    os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"


class DiagnosisFlowTests(unittest.TestCase):
    """Boucle de diagnostic sur le petit modèle fictif (valeurs exactes et reproductibles)."""

    def setUp(self):
        setup_env()

    def first(self):
        return step(symptom="fièvre et toux depuis 2 jours", model=DEMO, now=NOW)

    def check_hypotheses(self, data):
        probs = [h["probability"] for h in data["hypotheses"]]
        self.assertLessEqual(len(probs), 5)
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.0)

    def test_premier_appel(self):
        d = self.first()
        self.assertEqual(d["state"], "in_progress")
        self.assertEqual(d["questions_asked"], 0)
        self.assertTrue(d["diagnosis_state"])
        self.assertIn(d["next_question"]["question_id"], ["fievre", "toux_seche", "douleur_gorge", "courbatures", "nez_qui_coule"])
        self.assertTrue(d["disclaimer_required"])
        self.check_hypotheses(d)

    def test_rejouable(self):
        self.assertEqual(self.first(), self.first())

    def test_diagnostic_complet(self):
        d = self.first()
        asked = []
        steps = 0
        while d["state"] == "in_progress":
            q = d["next_question"]["question_id"]
            self.assertNotIn(q, asked)
            asked.append(q)
            d = step(state=d["diagnosis_state"], answer={"question_id": q, "value": "oui"}, model=DEMO, now=NOW)
            self.check_hypotheses(d)
            steps += 1
            self.assertLessEqual(steps, 9)
        self.assertEqual(d["state"], "final")
        self.assertIn(d["stop_reason"], ["confidence_reached", "max_questions", "low_gain", "no_question_left"])
        self.assertTrue(d["disclaimer_required"])
        self.assertNotIn("diagnosis_state", d)

    def test_ne_sait_pas_ne_change_rien(self):
        d1 = self.first()
        q = d1["next_question"]["question_id"]
        d2 = step(state=d1["diagnosis_state"], answer={"question_id": q, "value": "ne_sait_pas"}, model=DEMO, now=NOW)
        self.assertEqual(d1["hypotheses"], d2["hypotheses"])
        self.assertEqual(d2["questions_asked"], 1)

    def test_urgence_au_premier_appel(self):
        d = step(symptom="J'ai une douleur thoracique intense qui irradie dans le bras gauche", model=DEMO, now=NOW)
        self.assertEqual(d["state"], "emergency")
        self.assertEqual(d["hypotheses"], [])
        self.assertTrue(d["emergency_message"])
        self.assertTrue(d["disclaimer_required"])

    def test_question_non_posee(self):
        d = self.first()
        with self.assertRaises(AnswerError) as c:
            step(state=d["diagnosis_state"], answer={"question_id": "inconnue", "value": "oui"}, model=DEMO, now=NOW)
        self.assertEqual(c.exception.reason, "UNKNOWN_QUESTION")

    def test_valeur_hors_options(self):
        d = self.first()
        q = d["next_question"]["question_id"]
        with self.assertRaises(AnswerError) as c:
            step(state=d["diagnosis_state"], answer={"question_id": q, "value": "peut-etre"}, model=DEMO, now=NOW)
        self.assertEqual(c.exception.reason, "INVALID_ANSWER_VALUE")

    def test_jeton_altere(self):
        d = self.first()
        q = d["next_question"]["question_id"]
        bad = d["diagnosis_state"][:-3] + "AAA"
        with self.assertRaises(StateError):
            step(state=bad, answer={"question_id": q, "value": "oui"}, model=DEMO, now=NOW)

    def test_exactement_un_des_deux(self):
        with self.assertRaises(ValueError):
            step(model=DEMO, now=NOW)
        with self.assertRaises(ValueError):
            step(symptom="toux", state="x.y", model=DEMO, now=NOW)


class HybridDiagnosisTests(unittest.TestCase):
    """Boucle de diagnostic avec la présélection hybride sur les cas synthétiques (modèle par défaut)."""

    def setUp(self):
        setup_env()

    def run_loop(self, symptom, answers):
        d = step(symptom=symptom, now=NOW)
        first = d
        asked = []
        for value in answers:
            if d["state"] != "in_progress":
                break
            q = d["next_question"]["question_id"]
            self.assertNotIn(q, asked)
            asked.append(q)
            d = step(state=d["diagnosis_state"], answer={"question_id": q, "value": value}, now=NOW)
        return first, d, asked

    def test_premier_appel_hybride(self):
        d = step(symptom="mal de gorge", now=NOW)
        self.assertEqual(d["state"], "in_progress")
        self.assertEqual(d["hypotheses"][0]["disease"], "angine")
        self.assertNotEqual(d["next_question"]["question_id"], "douleur_gorge")  # déjà citée

    def test_rejouable_hybride(self):
        self.assertEqual(step(symptom="fièvre et toux", now=NOW), step(symptom="fièvre et toux", now=NOW))

    def test_boucle_se_termine_avec_hypotheses_triees(self):
        _, d, _ = self.run_loop("fièvre et toux depuis 2 jours", ["oui"] * 10)
        self.assertEqual(d["state"], "final")
        probs = [h["probability"] for h in d["hypotheses"]]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.0)
        self.assertLessEqual(len(probs), 5)
        self.assertTrue(d["disclaimer_required"])

    def test_reponses_coherentes_menent_a_la_bonne_maladie(self):
        # profil de l'angine : gorge oui, fièvre oui, nez non, toux non
        d = step(symptom="mal de gorge", now=NOW)
        for _ in range(8):
            if d["state"] != "in_progress":
                break
            q = d["next_question"]["question_id"]
            value = "oui" if q in ("fievre", "douleur_gorge") else "non"
            d = step(state=d["diagnosis_state"], answer={"question_id": q, "value": value}, now=NOW)
        self.assertEqual(d["hypotheses"][0]["disease"], "angine")

    def test_urgence_hybride(self):
        d = step(symptom="douleur thoracique et essoufflement", now=NOW)
        self.assertEqual(d["state"], "emergency")


if __name__ == "__main__":
    unittest.main()