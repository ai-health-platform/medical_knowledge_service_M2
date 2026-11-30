from pathlib import Path

from django.core.management.base import BaseCommand

from knowledge import evaluation as ev
from knowledge.diagnosis.model import get_model

REPORTS = Path(__file__).resolve().parents[3] / "reports"


class Command(BaseCommand):
    help = "Rapport d'évaluation et de calibration final : recherche, diagnostic, calibration, seuils, limites."

    def handle(self, *args, **options):
        model = get_model()
        by_id = ev.cases_by_id(model)
        retrieval_queries = ev.make_queries(ev.held_out(model))
        test_queries = ev.make_queries(model.test)
        retrieval = ev.evaluate_retrieval(model, retrieval_queries)
        diagnosis = ev.evaluate_diagnosis(model, test_queries, by_id)
        report = ev.build_report(model, retrieval, diagnosis, len(retrieval_queries), len(test_queries))
        REPORTS.mkdir(exist_ok=True)
        path = REPORTS / "rapport_evaluation_M2.md"
        path.write_text(report, encoding="utf-8")
        self.stdout.write(report)
        self.stdout.write("Rapport écrit dans %s" % path)