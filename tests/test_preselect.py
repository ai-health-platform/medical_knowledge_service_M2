import unittest

from knowledge.diagnosis.cases import generate_cases, split_cases
from knowledge.diagnosis.model import CaseModel
from knowledge.diagnosis.stats import compute_stats

MODEL = CaseModel()


class CasesTests(unittest.TestCase):
    def test_cas_deterministes(self):
        self.assertEqual(generate_cases(), generate_cases())

    def test_separation_figee_sans_chevauchement(self):
        train, validation, test = split_cases(generate_cases())
        ids = [{c["id"] for c in part} for part in (train, validation, test)]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        self.assertEqual(len(train) + len(validation) + len(test), 360)

    def test_statistiques_lissees_jamais_nulles(self):
        stats = compute_stats(MODEL.train, MODEL.evidence_ids)
        self.assertAlmostEqual(sum(stats["prior"].values()), 1.0)
        for table in stats["p_yes"].values():
            for p in table.values():
                self.assertTrue(0 < p < 1)


class PreselectTests(unittest.TestCase):
    def top(self, symptom):
        probs = MODEL.preselect(symptom)
        return max(probs, key=probs.get), probs

    def test_mal_de_gorge_angine(self):
        self.assertEqual(self.top("mal de gorge")[0], "angine")

    def test_nez_qui_coule_eternue_allergie(self):
        self.assertEqual(self.top("j'ai le nez qui coule et j'éternue")[0], "allergie")

    def test_toux_grasse_crachats_bronchite(self):
        self.assertEqual(self.top("toux grasse avec crachats")[0], "bronchite")

    def test_fievre_courbatures_frissons_grippe(self):
        self.assertEqual(self.top("fièvre, courbatures et frissons")[0], "grippe")

    def test_somme_egale_un_et_top_k(self):
        _, probs = self.top("fièvre et toux depuis 2 jours")
        self.assertAlmostEqual(sum(probs.values()), 1.0)
        self.assertLessEqual(len(probs), 6)

    def test_symptome_hors_jeu_de_donnees(self):
        _, probs = self.top("orteil cassé")
        self.assertAlmostEqual(sum(probs.values()), 1.0)

    def test_preuves_deja_citees_non_redemandees(self):
        self.assertIn("fievre", MODEL.mentioned("fièvre et toux depuis 2 jours"))
        self.assertNotIn("fievre", MODEL.mentioned("mal de gorge"))


if __name__ == "__main__":
    unittest.main()