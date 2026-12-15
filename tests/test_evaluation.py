import os
import unittest

from knowledge import evaluation as ev
from knowledge.diagnosis.model import CaseModel

MODEL = CaseModel()
BY_ID = ev.cases_by_id(MODEL)


def setup_env():
    os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
    os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
    os.environ["MAX_STATE_CHARS"] = "4096"
    os.environ["DIAG_MAX_QUESTIONS"] = "8"
    os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"


class QueriesTests(unittest.TestCase):
    def test_requetes_deterministes(self):
        a = ev.make_queries(ev.held_out(MODEL))
        b = ev.make_queries(ev.held_out(MODEL))
        self.assertEqual(a, b)

    def test_requetes_hors_entrainement(self):
        train_ids = {c["id"] for c in MODEL.train}
        for q in ev.make_queries(ev.held_out(MODEL)):
            self.assertNotIn(q["id"], train_ids)
            self.assertTrue(1 <= len(q["evidence"]) <= 3)


class RetrievalEvalTests(unittest.TestCase):
    def test_trois_methodes_et_metriques_valides(self):
        results = ev.evaluate_retrieval(MODEL, ev.make_queries(ev.held_out(MODEL)))
        self.assertEqual(set(results), {"BM25 seul", "Vectoriel seul", "Hybride (RRF)"})
        for m in results.values():
            for key in ("top1", "top3", "recall_k", "mrr"):
                self.assertTrue(0.0 <= m[key] <= 1.0)
            self.assertLessEqual(m["top1"], m["top3"])
            self.assertLessEqual(m["top3"], m["recall_k"])

    def test_la_recherche_trouve_la_bonne_maladie_dans_le_top_3(self):
        results = ev.evaluate_retrieval(MODEL, ev.make_queries(ev.held_out(MODEL)))
        self.assertGreater(results["Hybride (RRF)"]["top3"], 0.8)


class DiagnosisEvalTests(unittest.TestCase):
    def setUp(self):
        setup_env()

    def test_methodes_comparees(self):
        queries = ev.make_queries(MODEL.test)
        results = ev.evaluate_diagnosis(MODEL, queries, BY_ID)
        self.assertEqual(len(results), 4)
        self.assertIn("Hybride + Bayes, sans calibration", results)
        self.assertIn("Naïve Bayes complète (réf. 1)", results)
        self.assertIn("Classifieur supervisé (réf. 2)", results)
        self.assertTrue(any(name.startswith("Hybride + Bayes, calibrée") for name in results))
        for m in results.values():
            self.assertTrue(0.0 <= m["top1"] <= m["top3"] <= m["top5"] <= 1.0)
            self.assertTrue(0.0 <= m["ece"] <= 1.0)
            self.assertLessEqual(m["max_questions"], 8)
            self.assertGreater(m["top3"], 0.7)

    def test_les_deux_references_posent_les_memes_questions(self):
        results = ev.evaluate_diagnosis(MODEL, ev.make_queries(MODEL.test), BY_ID)
        self.assertEqual(results["Naïve Bayes complète (réf. 1)"]["questions"],
                         results["Classifieur supervisé (réf. 2)"]["questions"])

    def test_le_classifieur_est_entraine_une_seule_fois(self):
        self.assertIs(ev.get_classifier(MODEL), ev.get_classifier(MODEL))

    def test_la_temperature_est_restituee_apres_evaluation(self):
        before = MODEL.temperature
        ev.evaluate_diagnosis(MODEL, ev.make_queries(MODEL.test), BY_ID)
        self.assertEqual(MODEL.temperature, before)

    def test_calibration_parfaite_donne_zero(self):
        pairs = [(1.0, True)] * 5 + [(0.0, False)] * 5
        self.assertAlmostEqual(ev._calibration_error(pairs), 0.0)

    def test_calibration_trop_confiante(self):
        pairs = [(0.9, True)] * 5 + [(0.9, False)] * 5   # 90 % annoncé, 50 % réel
        self.assertAlmostEqual(ev._calibration_error(pairs), 0.4)


class ReportTests(unittest.TestCase):
    def setUp(self):
        setup_env()
        queries = ev.make_queries(ev.held_out(MODEL))
        test_queries = ev.make_queries(MODEL.test)
        self.retrieval = ev.evaluate_retrieval(MODEL, queries)
        self.diagnosis = ev.evaluate_diagnosis(MODEL, test_queries, BY_ID)
        self.text = ev.build_report(MODEL, self.retrieval, self.diagnosis, len(queries), len(test_queries))

    def test_toutes_les_sections_sont_presentes(self):
        for title in ("## 1. Protocole", "## 2. Recherche de cas", "## 3. Diagnostic", "## 4. Calibration",
                      "## 5. Seuils retenus", "## 6. Limites", "## 7. Conclusion"):
            self.assertIn(title, self.text)

    def test_les_quatre_methodes_et_les_trois_recherches_figurent(self):
        for name in list(self.retrieval) + list(self.diagnosis):
            self.assertIn(name, self.text)

    def test_les_chiffres_du_rapport_viennent_des_mesures(self):
        top1 = "%.1f %%" % (100 * self.diagnosis["Naïve Bayes complète (réf. 1)"]["top1"])
        self.assertIn(top1, self.text)
        self.assertIn("T = %.1f" % MODEL.temperature, self.text)

    def test_le_rapport_dit_les_limites_et_le_statut_des_seuils(self):
        self.assertIn("synthétiques", self.text)
        self.assertIn("à valider avec le professeur", self.text)
        self.assertIn("DV-09", self.text)

    def test_le_rapport_est_reproductible(self):
        again = ev.build_report(MODEL, self.retrieval, self.diagnosis, 108, 36)
        # seule la date peut différer entre deux exécutions le même jour : le texte est identique
        self.assertEqual(again.split("\n")[2], self.text.split("\n")[2])


if __name__ == "__main__":
    unittest.main()