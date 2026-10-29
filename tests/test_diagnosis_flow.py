"""ROLE : Diagnostic complet de bout en bout, rejouable, hypothèses triées et ≤ 1 au total.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import os
import unittest

from knowledge.diagnosis.engine import AnswerError, step
from knowledge.diagnosis.state import StateError

NOW = 1000


class DiagnosisFlowTests(unittest.TestCase):
    def setUp(self):
        os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
        os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
        os.environ["MAX_STATE_CHARS"] = "4096"
        os.environ["DIAG_MAX_QUESTIONS"] = "8"
        os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"

    def first(self):
        return step(symptom="fièvre et toux depuis 2 jours", now=NOW)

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
            d = step(state=d["diagnosis_state"], answer={"question_id": q, "value": "oui"}, now=NOW)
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
        d2 = step(state=d1["diagnosis_state"], answer={"question_id": q, "value": "ne_sait_pas"}, now=NOW)
        self.assertEqual(d1["hypotheses"], d2["hypotheses"])
        self.assertEqual(d2["questions_asked"], 1)

    def test_urgence_au_premier_appel(self):
        d = step(symptom="J'ai une douleur thoracique intense qui irradie dans le bras gauche", now=NOW)
        self.assertEqual(d["state"], "emergency")
        self.assertEqual(d["hypotheses"], [])
        self.assertTrue(d["emergency_message"])
        self.assertTrue(d["disclaimer_required"])

    def test_question_non_posee(self):
        d = self.first()
        with self.assertRaises(AnswerError) as c:
            step(state=d["diagnosis_state"], answer={"question_id": "inconnue", "value": "oui"}, now=NOW)
        self.assertEqual(c.exception.reason, "UNKNOWN_QUESTION")

    def test_valeur_hors_options(self):
        d = self.first()
        q = d["next_question"]["question_id"]
        with self.assertRaises(AnswerError) as c:
            step(state=d["diagnosis_state"], answer={"question_id": q, "value": "peut-etre"}, now=NOW)
        self.assertEqual(c.exception.reason, "INVALID_ANSWER_VALUE")

    def test_jeton_altere(self):
        d = self.first()
        q = d["next_question"]["question_id"]
        bad = d["diagnosis_state"][:-3] + "AAA"
        with self.assertRaises(StateError):
            step(state=bad, answer={"question_id": q, "value": "oui"}, now=NOW)

    def test_exactement_un_des_deux(self):
        with self.assertRaises(ValueError):
            step(now=NOW)
        with self.assertRaises(ValueError):
            step(symptom="toux", state="x.y", now=NOW)


if __name__ == "__main__":
    unittest.main()