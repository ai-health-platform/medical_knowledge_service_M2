"""ROLE : Évalue top-1/3/5, nombre de questions, calibration, comparaison avec un Bayes naïf et un classifieur supervisé → reports/.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from pathlib import Path

from django.core.management.base import BaseCommand

from knowledge import evaluation as ev
from knowledge.diagnosis.model import get_model

REPORTS = Path(__file__).resolve().parents[3] / "reports"


class Command(BaseCommand):
    help = "Compare la méthode retenue (hybride + Bayes) à la naïve Bayes complète (top-k, questions, calibration)."

    def add_arguments(self, parser):
        parser.add_argument("--set", choices=["held_out", "validation", "test"], default="test",
                            help="cas utilisés : test figé (défaut), validation ou hors entraînement")

    def handle(self, *args, **options):
        model = get_model()
        queries = ev.make_queries(ev.select_cases(model, options["set"]))
        results = ev.evaluate_diagnosis(model, queries, ev.cases_by_id(model))
        rows = [[name, f"{m['top1']:.3f}", f"{m['top3']:.3f}", f"{m['top5']:.3f}",
                 f"{m['questions']:.2f}", f"{m['ece']:.3f}"] for name, m in results.items()]
        r = model.calibration_report
        calib = (f"erreur de calibration sur la validation : {r['before']['ece']:.3f} avant, "
                 f"{r['after']['ece']:.3f} après") if r else "température imposée par DIAG_CALIBRATION_T"
        table = ev.fmt_table(
            ["Méthode", "Top-1", "Top-3", "Top-5", "Questions (moy.)", "Erreur de calibration"], rows)
        report = (
            "# Évaluation du diagnostic (US10, partielle)\n\n"
            f"- Jeu de cas : {model.data_version} (synthétique), patients simulés : {len(queries)} "
            f"({options['set']})\n"
            "- Le patient simulé répond selon les preuves du cas ; symptôme initial : 1 à 3 preuves du cas\n"
            "- Mêmes règles d'arrêt, mêmes statistiques et même choix de question pour les deux méthodes\n"
            f"- Calibration : température T = {model.temperature} réglée sur la validation uniquement "
            f"({calib})\n"
            "- Non faite : classifieur supervisé (référence 2)\n\n"
            f"{table}\n"
        )
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "diagnosis_report.md").write_text(report, encoding="utf-8")
        self.stdout.write(report)
        self.stdout.write("Rapport écrit dans reports/diagnosis_report.md")