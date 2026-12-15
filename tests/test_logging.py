import json
import logging
import os

from django.test import SimpleTestCase

from core.logging import JsonFormatter

URL = "/v1/diagnosis/steps"
SECRET_SYMPTOM = "symptome tres prive xyz"
TOKEN = "jeton-de-test-secret"


class AccessLogTests(SimpleTestCase):
    def setUp(self):
        os.environ["INTERNAL_TOKEN"] = TOKEN
        os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
        os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
        os.environ["MAX_STATE_CHARS"] = "4096"
        os.environ["DIAG_MAX_QUESTIONS"] = "8"
        os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"

    def post(self, token=TOKEN, request_id="req-log-1"):
        headers = {"HTTP_X_INTERNAL_TOKEN": token} if token is not None else {}
        return self.client.post(URL, data=json.dumps({"request_id": request_id, "symptom": SECRET_SYMPTOM}),
                                content_type="application/json", **headers)

    def test_une_ligne_par_requete_avec_les_champs_attendus(self):
        with self.assertLogs("m2.access", level="INFO") as cm:
            self.post()
        self.assertEqual(len(cm.records), 1)
        record = cm.records[0]
        self.assertEqual(record.request_id, "req-log-1")
        self.assertEqual(record.method, "POST")
        self.assertEqual(record.path, URL)
        self.assertEqual(record.status, 200)
        self.assertGreaterEqual(record.duration_ms, 0)

    def test_les_refus_sont_aussi_journalises(self):
        with self.assertLogs("m2.access", level="INFO") as cm:
            self.post(token="faux", request_id="req-log-2")
        self.assertEqual(cm.records[0].status, 401)
        self.assertEqual(cm.records[0].request_id, "req-log-2")

    def test_aucun_contenu_ni_jeton_dans_les_journaux(self):
        with self.assertLogs("m2.access", level="INFO") as cm:
            self.post()
        formatter = JsonFormatter()
        for record in cm.records:
            line = formatter.format(record)
            self.assertNotIn(SECRET_SYMPTOM, line)
            self.assertNotIn(TOKEN, line)
            for value in record.__dict__.values():
                self.assertNotIn(SECRET_SYMPTOM, str(value))
                self.assertNotIn(TOKEN, str(value))

    def test_format_json_valide(self):
        with self.assertLogs("m2.access", level="INFO") as cm:
            self.post()
        data = json.loads(JsonFormatter().format(cm.records[0]))
        self.assertEqual(set(data), {"level", "logger", "message", "request_id", "method", "path", "status",
                                     "duration_ms"})

    def test_identifiant_genere_quand_absent(self):
        with self.assertLogs("m2.access", level="INFO") as cm:
            self.client.post(URL, data="{}", content_type="application/json", HTTP_X_INTERNAL_TOKEN=TOKEN)
        self.assertTrue(cm.records[0].request_id.startswith("req-"))


class FormatterTests(SimpleTestCase):
    def test_champs_manquants_ignores(self):
        record = logging.LogRecord("m2.access", logging.INFO, __file__, 1, "request", None, None)
        data = json.loads(JsonFormatter().format(record))
        self.assertEqual(data["message"], "request")
        self.assertNotIn("request_id", data)