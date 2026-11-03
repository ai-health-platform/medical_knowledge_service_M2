import os
import unittest

from knowledge.diagnosis import calibration
from knowledge.diagnosis.demo_model import DEFAULT as DEMO
from knowledge.diagnosis.engine import step
from knowledge.diagnosis.model import CaseModel

MODEL = CaseModel()


def setup_env():
    os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
    os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
    os.environ["MAX_STATE_CHARS"] = "4096"
    os.environ["DIAG_MAX_QUESTIONS"] = "8"
    os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"


class TemperatureTests(unittest.TestCase):
    def test_temperature_un_ne_change_rien(self):
        probs = {"a": 0.7, "b": 0.3}
        self.assertEqual(calibration.apply_temperature(probs, 1.0), probs)

    def test_somme_egale_un_et_ordre_conserve(self):
        out = calibration.apply_temperature({"a": 0.7, "b": 0.2, "c": 0.1}, 2.0)
        self.assertAlmostEqual(sum(out.values()), 1.0)
        self.assertTrue(out["a"] > out["b"] > out["c"])

    def test_temperature_haute_aplatit(self):
        probs = {"a": 0.9, "b": 0.1}
        self.assertLess(calibration.apply_temperature(probs, 2.0)["a"], 0.9)
        self.assertGreater(calibration.apply_temperature(probs, 0.5)["a"], 0.9)

    def test_modele_trop_confiant_donne_une_temperature_haute(self):
        # annonce 95 % mais ne réussit que 60 % du temps
        samples = [({"a": 0.95, "b": 0.05}, "a" if i % 5 < 3 else "b") for i in range(100)]
        self.assertGreater(calibration.fit_temperature(samples), 1.0)

    def test_modele_trop_prudent_donne_une_temperature_basse(self):
        samples = [({"a": 0.55, "b": 0.45}, "a") for _ in range(100)]
        self.assertLess(calibration.fit_temperature(samples), 1.0)

    def test_sans_echantillon_temperature_neutre(self):
        self.assertEqual(calibration.fit_temperature([]), 1.0)


class ModelCalibrationTests(unittest.TestCase):
    def setUp(self):
        setup_env()

    def test_temperature_reglee_sur_la_validation(self):
        self.assertIn(MODEL.temperature, calibration.GRID)
        self.assertEqual(MODEL.calibration_report["n"], len(MODEL.validation))

    def test_la_calibration_ne_degrade_pas_la_validation(self):
        r = MODEL.calibration_report
        self.assertLessEqual(r["after"]["nll"], r["before"]["nll"] + 1e-9)
        self.assertLessEqual(r["after"]["ece"], r["before"]["ece"] + 1e-9)

    def test_modele_reproductible(self):
        self.assertEqual(CaseModel().temperature, MODEL.temperature)

    def test_les_probabilites_du_moteur_sont_marquees_calibrees(self):
        d = step(symptom="mal de gorge", model=MODEL, now=1000)
        self.assertTrue(d["probabilities_calibrated"])
        probs = [h["probability"] for h in d["hypotheses"]]
        self.assertLessEqual(sum(probs), 1.0)
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_modele_fictif_reste_non_calibre(self):
        d = step(symptom="fièvre et toux", model=DEMO, now=1000)
        self.assertFalse(d["probabilities_calibrated"])

    def test_temperature_imposee_par_l_environnement(self):
        os.environ["DIAG_CALIBRATION_T"] = "2.0"
        try:
            self.assertEqual(CaseModel().temperature, 2.0)
        finally:
            del os.environ["DIAG_CALIBRATION_T"]


if __name__ == "__main__":
    unittest.main()