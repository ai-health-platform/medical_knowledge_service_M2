"""ROLE : Mise à jour bayésienne, gain d'information, ne_sait_pas, question jamais reposée.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import unittest

from knowledge.diagnosis.bayes import laplace, update_boolean

PROBS = {"grippe": 0.5, "bronchite": 0.3, "rhume": 0.2}
P_FIEVRE = {"grippe": 0.9, "bronchite": 0.4, "rhume": 0.2}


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