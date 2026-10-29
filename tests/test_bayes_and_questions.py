"""ROLE : Mise à jour bayésienne, gain d'information, ne_sait_pas, question jamais reposée.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import unittest

from knowledge.diagnosis.bayes import laplace, update_boolean
from knowledge.diagnosis.questions import choose_question, entropy, expected_gain

PROBS = {"grippe": 0.5, "bronchite": 0.3, "rhume": 0.2}
P_FIEVRE = {"grippe": 0.9, "bronchite": 0.4, "rhume": 0.2}
P_TOUX = {"grippe": 0.3, "bronchite": 0.8, "rhume": 0.5}
STATS = {"fievre": P_FIEVRE, "toux_seche": P_TOUX}


class BayesTests(unittest.TestCase):
    def test_fievre_oui(self):
        r = update_boolean(PROBS, P_FIEVRE, "oui")
        self.assertAlmostEqual(r["grippe"], 0.738, places=3)
        self.assertAlmostEqual(r["bronchite"], 0.197, places=3)
        self.assertAlmostEqual(r["rhume"], 0.066, places=3)

    def test_fievre_non(self):
        r = update_boolean(PROBS, P_FIEVRE, "non")
        self.assertAlmostEqual(r["grippe"], 0.128, places=3)
        self.assertAlmostEqual(r["bronchite"], 0.462, places=3)
        self.assertAlmostEqual(r["rhume"], 0.410, places=3)

    def test_somme_egale_un(self):
        r = update_boolean(PROBS, P_FIEVRE, "oui")
        self.assertAlmostEqual(sum(r.values()), 1.0, places=9)

    def test_ne_sait_pas_ne_change_rien(self):
        self.assertEqual(update_boolean(PROBS, P_FIEVRE, "ne_sait_pas"), PROBS)

    def test_valeur_invalide(self):
        with self.assertRaises(ValueError):
            update_boolean(PROBS, P_FIEVRE, "peut-etre")

    def test_laplace_valeur_jamais_vue(self):
        self.assertGreater(laplace(0, 50, 2), 0)
        self.assertAlmostEqual(laplace(0, 50, 2), 1 / 52)


class QuestionTests(unittest.TestCase):
    def test_entropie_actuelle(self):
        self.assertAlmostEqual(entropy(PROBS), 1.485, delta=0.005)

    def test_gain_fievre(self):
        self.assertAlmostEqual(expected_gain(PROBS, P_FIEVRE), 0.295, delta=0.005)

    def test_gain_toux_seche(self):
        self.assertAlmostEqual(expected_gain(PROBS, P_TOUX), 0.142, delta=0.005)

    def test_choisit_la_meilleure_question(self):
        question_id, gain = choose_question(PROBS, STATS, asked=[])
        self.assertEqual(question_id, "fievre")
        self.assertAlmostEqual(gain, 0.295, delta=0.005)

    def test_ne_repose_jamais_une_question(self):
        question_id, _ = choose_question(PROBS, STATS, asked=["fievre"])
        self.assertEqual(question_id, "toux_seche")

    def test_plus_de_question(self):
        self.assertIsNone(choose_question(PROBS, STATS, asked=["fievre", "toux_seche"]))

    def test_deterministe(self):
        self.assertEqual(choose_question(PROBS, STATS, []), choose_question(PROBS, STATS, []))


if __name__ == "__main__":
    unittest.main()