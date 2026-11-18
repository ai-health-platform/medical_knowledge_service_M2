"""Les vraies réponses du service respectent docs/openapi.yaml (contrat vérifié contre le code réel)."""
import json
import os
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from knowledge.rag.generator import LLMTimeout, LLMUnavailable
from tests.openapi_check import check_response

DIAG = "/v1/diagnosis/steps"
GENERAL = "/v1/questions/general"


class LiveContractTests(SimpleTestCase):
    def setUp(self):
        os.environ["INTERNAL_TOKEN"] = "test-token"
        os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
        os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
        os.environ["MAX_STATE_CHARS"] = "4096"
        os.environ["DIAG_MAX_QUESTIONS"] = "8"
        os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"
        os.environ["LLM_BACKEND"] = "stub"

    def post(self, path, body, token="test-token"):
        headers = {"HTTP_X_INTERNAL_TOKEN": token} if token is not None else {}
        return self.client.post(path, data=json.dumps(body), content_type="application/json", **headers)

    def assertConforme(self, path, method, response):
        self.assertEqual(check_response(path, method, response.status_code, response.json()), [],
                         "%s %s -> %s" % (method, path, response.status_code))

    def test_sante(self):
        self.assertConforme("/health", "get", self.client.get("/health"))

    def test_sante_degradee(self):
        with patch("knowledge.views.get_model", side_effect=RuntimeError("index illisible")):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 503)
        self.assertConforme("/health", "get", response)
    
    def test_diagnostic_complet_conforme_a_chaque_etape(self):
        r = self.post(DIAG, {"request_id": "req-c1", "symptom": "fièvre et toux depuis 2 jours"})
        self.assertConforme(DIAG, "post", r)
        data = r.json()["data"]
        for _ in range(10):
            if data["state"] != "in_progress":
                break
            r = self.post(DIAG, {"request_id": "req-c2", "diagnosis_state": data["diagnosis_state"],
                                 "answer": {"question_id": data["next_question"]["question_id"], "value": "oui"}})
            self.assertConforme(DIAG, "post", r)
            data = r.json()["data"]
        self.assertEqual(data["state"], "final")

    def test_urgence(self):
        r = self.post(DIAG, {"symptom": "douleur thoracique intense qui irradie dans le bras gauche"})
        self.assertConforme(DIAG, "post", r)
        self.assertEqual(r.json()["data"]["state"], "emergency")

    def test_erreurs_du_diagnostic(self):
        for response, status in (
            (self.post(DIAG, {"symptom": "toux"}, token="faux"), 401),
            (self.post(DIAG, {"symptom": "toux", "diagnosis_state": "a.b"}), 400),
            (self.post(DIAG, {"diagnosis_state": "abc.def", "answer": {"question_id": "q", "value": "oui"}}), 400),
        ):
            self.assertEqual(response.status_code, status)
            self.assertConforme(DIAG, "post", response)

    def test_question_generale(self):
        for question in ("Quels sont les symptômes de la grippe ?", "Quelle est la capitale de la France ?"):
            self.assertConforme(GENERAL, "post", self.post(GENERAL, {"question": question}))

    def test_erreurs_de_la_question_generale(self):
        for response, status in (
            (self.post(GENERAL, {"question": "   "}), 400),
            (self.post(GENERAL, {"question": "toux"}, token=None), 401),
        ):
            self.assertEqual(response.status_code, status)
            self.assertConforme(GENERAL, "post", response)

    def test_llm_indisponible_et_delai(self):
        for error, status in ((LLMUnavailable(), 503), (LLMTimeout(), 504)):
            generator = MagicMock()
            generator.generate.side_effect = error
            with patch("knowledge.views.get_generator", return_value=generator):
                response = self.post(GENERAL, {"question": "Quels sont les symptômes de la grippe ?"})
            self.assertEqual(response.status_code, status)
            self.assertConforme(GENERAL, "post", response)