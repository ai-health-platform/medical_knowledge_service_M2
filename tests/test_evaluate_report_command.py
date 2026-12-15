import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.management import call_command
from django.test import SimpleTestCase

from knowledge.management.commands import evaluate_diagnosis, evaluate_report


class EvaluateReportCommandTests(SimpleTestCase):
    def test_ecrit_le_rapport_final(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(evaluate_report, "REPORTS", Path(tmp)):
                out = io.StringIO()
                call_command("evaluate_report", stdout=out)
            text = (Path(tmp) / "rapport_evaluation_M2.md").read_text(encoding="utf-8")
        self.assertIn("# Rapport d'évaluation et de calibration", text)
        self.assertIn("Classifieur supervisé (réf. 2)", text)
        self.assertIn("Rapport écrit", out.getvalue())

    def test_la_commande_de_diagnostic_affiche_les_quatre_methodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(evaluate_diagnosis, "REPORTS", Path(tmp)):
                out = io.StringIO()
                call_command("evaluate_diagnosis", stdout=out)
        for name in ("sans calibration", "calibrée", "Naïve Bayes", "Classifieur supervisé"):
            self.assertIn(name, out.getvalue())