"""`python manage.py clean_data` : nettoie tout le fichier DIAG_DATA_FILE et écrit le bilan du nettoyage."""
import hashlib
import os
import re
from collections import Counter
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from knowledge.diagnosis import dataset

REPORTS = Path(__file__).resolve().parents[3] / "reports"


class Command(BaseCommand):
    help = "Nettoyage du jeu de données : bilan dans reports/nettoyage_data.md"

    def handle(self, *args, **options):
        source = os.environ.get("DIAG_DATA_FILE")
        if not source or not Path(source).exists():
            raise CommandError("DIAG_DATA_FILE manquant ou introuvable (voir .env)")
        rows = dataset._iter_rows(Path(source))
        first = next(rows)
        conv_col, disease_col, has_header = dataset._columns(first)

        def lines():
            if not has_header:
                yield first
            yield from rows

        n, diseases, seen = Counter(), Counter(), set()
        for line in lines():
            n["lues"] += 1
            if n["lues"] % 100000 == 0:
                self.stdout.write("  %d lignes..." % n["lues"])
            if len(line) <= max(conv_col, disease_col) or not line[conv_col] or not line[disease_col]:
                n["vides"] += 1
                continue
            conversation = str(line[conv_col]).strip()
            disease = re.sub(r"\s+", " ", str(line[disease_col])).strip()
            key = hashlib.md5((conversation + "|" + disease).encode("utf-8")).digest()
            if key in seen:
                n["doublons"] += 1
                continue
            seen.add(key)
            pairs = dataset.parse_conversation(conversation)
            values = [dataset.VALUES.get(dataset._norm(a)) for _, a in pairs]
            if all(v is None for v in values):
                n["illisibles"] += 1
                continue
            n["gardees"] += 1
            n["reponses"] += len(values)
            n["oui_non"] += sum(v is not None for v in values)
            diseases[disease] += 1

        report = ["# Nettoyage des données", "", "| Étape | Nombre |", "|---|---|",
                  "| Lignes lues | %d |" % n["lues"],
                  "| Lignes vides ou incomplètes supprimées | %d |" % n["vides"],
                  "| Doublons supprimés | %d |" % n["doublons"],
                  "| Sans réponse Oui/Non exploitable, supprimées | %d |" % n["illisibles"],
                  "| Conversations gardées | %d |" % n["gardees"],
                  "| Réponses Oui/Non gardées | %d sur %d |" % (n["oui_non"], n["reponses"]),
                  "| Maladies | %d |" % len(diseases), "", "| Maladie | Conversations |", "|---|---|"]
        report += ["| %s | %d |" % item for item in diseases.most_common()]
        REPORTS.mkdir(exist_ok=True)
        path = REPORTS / "nettoyage_data.md"
        path.write_text("\n".join(report), encoding="utf-8")
        self.stdout.write("\n".join(report[:11]))
        self.stdout.write("Bilan complet : %s" % path)
