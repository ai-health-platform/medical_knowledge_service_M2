"""ROLE : Évalue BM25 seul / FAISS seul / hybride (recall@K, MRR) pour retrouver les cas du diagnostic sur evaluation/retrieval_eval_set.csv → reports/.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from pathlib import Path

from django.core.management.base import BaseCommand

from knowledge import evaluation as ev
from knowledge.diagnosis.model import get_model

REPORTS = Path(__file__).resolve().parents[3] / "reports"


class Command(BaseCommand):
    help = "Compare BM25 seul, recherche vectorielle seule et hybride (top-1, top-3, recall@K, MRR)."

    def add_arguments(self, parser):
        parser.add_argument("--set", choices=["held_out", "validation", "test"], default="held_out",
                            help="cas utilisés : hors entraînement (défaut), validation ou test")

    def handle(self, *args, **options):
        model = get_model()
        queries = ev.make_queries(ev.select_cases(model, options["set"]))
        results = ev.evaluate_retrieval(model, queries)
        rows = [[name, f"{m['top1']:.3f}", f"{m['top3']:.3f}", f"{m['recall_k']:.3f}", f"{m['mrr']:.3f}"]
                for name, m in results.items()]
        table = ev.fmt_table(["Méthode", "Top-1", "Top-3", "Recall@6", "MRR"], rows)
        report = (
            "# Évaluation de la recherche de cas (US6)\n\n"
            f"- Jeu de cas : {model.data_version} (synthétique), requêtes : {len(queries)} "
            f"({options['set']}), index entraînement : {len(model.train)} cas\n"
            f"- Recherche vectorielle : {model.search.vectors.backend}, embeddings par hachage\n"
            "- Classement des maladies : somme de 1/(60 + rang) des 30 meilleurs cas retrouvés\n\n"
            f"{table}\n"
        )
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "retrieval_report.md").write_text(report, encoding="utf-8")
        self.stdout.write(report)
        self.stdout.write("Rapport écrit dans reports/retrieval_report.md")