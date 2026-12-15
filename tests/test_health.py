import os
from unittest.mock import patch

from django.test import SimpleTestCase


class HealthTests(SimpleTestCase):
    def test_service_pret(self):
        os.environ["LLM_BACKEND"] = "stub"
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        c = r.json()["components"]
        self.assertEqual(r.json()["status"], "ok")
        self.assertEqual(c["index"], "loaded")
        self.assertEqual(c["data_version"], "synthetic-v1")
        self.assertEqual(len(c["index_fingerprint"]), 16)
        self.assertIn(c["index_source"], ("persisted", "memory"))

    def test_index_ou_modele_impossible_a_charger(self):
        with patch("knowledge.views.get_model", side_effect=RuntimeError("index illisible")):
            r = self.client.get("/health")
        self.assertEqual(r.status_code, 503)
        body = r.json()
        self.assertEqual(body["status"], "degraded")
        self.assertEqual(body["components"]["index"], "missing")
        self.assertNotIn("illisible", str(body))   # aucun détail technique dans la réponse