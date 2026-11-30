import unittest

import numpy as np

from knowledge.diagnosis.baseline import SoftmaxClassifier

IDS = ["fievre", "gorge", "nez"]
DISEASES = ["grippe", "angine", "rhume"]


def toy_cases():
    """Trois maladies que une preuve distingue chacune."""
    profiles = {"grippe": {"fievre": 1, "gorge": 0, "nez": 0},
                "angine": {"fievre": 0, "gorge": 1, "nez": 0},
                "rhume": {"fievre": 0, "gorge": 0, "nez": 1}}
    return [{"disease": d, "evidence": dict(ev)} for d, ev in profiles.items() for _ in range(20)]


class SoftmaxClassifierTests(unittest.TestCase):
    def setUp(self):
        self.clf = SoftmaxClassifier(IDS, DISEASES).fit(toy_cases())

    def test_indicateurs_oui_non_inconnu(self):
        x = self.clf.features({"fievre": 1, "gorge": 0})
        self.assertEqual(x.tolist(), [1, 0, 0, 0, 1, 0])   # oui fievre ; non gorge ; nez inconnu
        self.assertEqual(self.clf.features({}).sum(), 0)

    def test_apprend_a_separer_les_maladies(self):
        full = {"grippe": {"fievre": 1, "gorge": 0, "nez": 0}, "angine": {"fievre": 0, "gorge": 1, "nez": 0},
                "rhume": {"fievre": 0, "gorge": 0, "nez": 1}}
        for disease, evidence in full.items():
            self.assertEqual(self.clf.top(evidence, 1)[0]["disease"], disease)

    def test_fonctionne_avec_une_seule_preuve_connue(self):
        self.assertEqual(self.clf.top({"nez": 1}, 1)[0]["disease"], "rhume")
        self.assertEqual(self.clf.top({"gorge": 1}, 1)[0]["disease"], "angine")

    def test_probabilites_somme_un(self):
        self.assertAlmostEqual(float(self.clf.predict_proba({"fievre": 1}).sum()), 1.0)
        self.assertAlmostEqual(sum(h["probability"] for h in self.clf.top({"fievre": 1}, 3)), 1.0)

    def test_entrainement_deterministe(self):
        other = SoftmaxClassifier(IDS, DISEASES).fit(toy_cases())
        np.testing.assert_allclose(self.clf.W, other.W)
        np.testing.assert_allclose(self.clf.b, other.b)

    def test_sans_information_probabilites_proches_des_frequences(self):
        p = self.clf.predict_proba({})
        self.assertLess(float(p.max() - p.min()), 0.2)


if __name__ == "__main__":
    unittest.main()