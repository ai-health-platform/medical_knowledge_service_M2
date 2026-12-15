import io
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase

from knowledge.retrieval import index_store as store


class BuildIndexCommandTests(SimpleTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.dir = self.root / "index"
        self.previous = os.environ.get("INDEX_DIR")
        os.environ["INDEX_DIR"] = str(self.dir)

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("INDEX_DIR", None)
        else:
            os.environ["INDEX_DIR"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def run_command(self, *args):
        out = io.StringIO()
        call_command("build_index", *args, stdout=out)
        return out.getvalue()

    def test_publie_l_index_et_affiche_le_manifeste(self):
        output = self.run_command()
        self.assertIn("Index publié", output)
        self.assertIn("Reconstruction identique : oui", output)
        _, manifest = store.load(self.dir)
        self.assertIn(manifest["fingerprint"], output)

    def test_deux_executions_donnent_la_meme_empreinte(self):
        self.run_command()
        first = store.load(self.dir)[1]["fingerprint"]
        self.run_command()
        self.assertEqual(store.load(self.dir)[1]["fingerprint"], first)

    def test_verification_d_un_index_sain(self):
        self.run_command()
        self.assertIn("Index sain", self.run_command("--check"))

    def test_verification_sans_index(self):
        with self.assertRaises(CommandError):
            self.run_command("--check")

    def test_anomalie_l_index_precedent_reste_en_service(self):
        self.run_command()
        before = store.load(self.dir)[1]["fingerprint"]
        with patch.object(store, "verify", return_value=["anomalie simulée"]):
            with self.assertRaises(CommandError):
                self.run_command()
        self.assertEqual(store.load(self.dir)[1]["fingerprint"], before)