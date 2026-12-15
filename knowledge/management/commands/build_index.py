from django.core.management.base import BaseCommand, CommandError

from knowledge.diagnosis import cases as case_module
from knowledge.retrieval import index_store as store


class Command(BaseCommand):
    help = "Construit et publie l'index des cas du diagnostic (BM25 + vecteurs) avec son manifeste."

    def add_arguments(self, parser):
        parser.add_argument("--check", action="store_true",
                            help="vérifie l'index publié (cohérence et reconstruction identique) sans le reconstruire")

    def handle(self, *args, **options):
        index_dir = store.default_dir()
        if options["check"]:
            problems = store.verify(index_dir)
            if problems:
                raise CommandError("Index incohérent : " + "; ".join(problems))
            self.stdout.write("Index sain : %s" % index_dir)
            return

        train, _, _ = case_module.split_cases(case_module.generate_cases())
        texts = [case_module.case_text(c) for c in train]
        _, first = store.build(texts, case_module.DATA_VERSION)
        _, second = store.build(texts, case_module.DATA_VERSION)
        if first["fingerprint"] != second["fingerprint"]:
            raise CommandError("Reconstruction non identique : index non publié")
        try:
            manifest = store.publish(index_dir, texts, case_module.DATA_VERSION)
        except store.IndexBuildError as e:
            raise CommandError("Contrôle de cohérence échoué, l'index précédent reste en service : %s" % e)
        self.stdout.write("Index publié dans %s" % index_dir)
        self.stdout.write("  version du jeu de cas : %s" % manifest["data_version"])
        self.stdout.write("  documents : %d" % manifest["documents"])
        self.stdout.write("  empreinte : %s" % manifest["fingerprint"])
        self.stdout.write("  recherche vectorielle : %s" % manifest["vector"]["backend"])
        self.stdout.write("  construit le : %s" % manifest["built_at"])
        self.stdout.write("Reconstruction identique : oui")