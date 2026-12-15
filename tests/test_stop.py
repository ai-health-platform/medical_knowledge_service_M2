import unittest

from knowledge.diagnosis.stop import should_stop

SURE = {"grippe": 0.80, "rhume": 0.15, "bronchite": 0.05}
UNSURE = {"grippe": 0.40, "rhume": 0.35, "bronchite": 0.25}


class StopTests(unittest.TestCase):
    def test_confiance_atteinte(self):
        self.assertEqual(should_stop(SURE, 3, 0.5), "confidence_reached")

    def test_pas_d_arret_sur_confiance_avant_le_minimum_de_questions(self):
        self.assertIsNone(should_stop(SURE, 1, 0.5))
        self.assertEqual(should_stop(SURE, 1, 0.5, min_questions=1), "confidence_reached")

    def test_marge_insuffisante(self):
        close = {"grippe": 0.78, "rhume": 0.77}
        self.assertNotEqual(should_stop(close, 3, 0.5), "confidence_reached")

    def test_max_questions(self):
        self.assertEqual(should_stop(UNSURE, 8, 0.5), "max_questions")

    def test_plus_de_question(self):
        self.assertEqual(should_stop(UNSURE, 3, None), "no_question_left")

    def test_gain_trop_faible(self):
        self.assertEqual(should_stop(UNSURE, 3, 0.001), "low_gain")

    def test_on_continue(self):
        self.assertIsNone(should_stop(UNSURE, 3, 0.5))


if __name__ == "__main__":
    unittest.main()