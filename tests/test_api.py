"""ROLE : Contrat des deux routes : entrées valides, vides, trop longues, jeton invalide, format d'erreur.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import json
import os

from django.test import SimpleTestCase

URL = "/v1/diagnosis/steps"


class DiagnosisApiTests(SimpleTestCase):
    def setUp(self):
        os.environ["INTERNAL_TOKEN"] = "test-token"
        os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
        os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
        os.environ["MAX_STATE_CHARS"] = "4096"
        os.environ["DIAG_MAX_QUESTIONS"] = "8"
        os.environ["DIAG_CONFIDENCE_STOP"] = "0.75"

    def post(self, body, token="test-token", request_id=None):
        headers = {}
        if token is not None:
            headers["HTTP_X_INTERNAL_TOKEN"] = token
        if request_id:
            headers["HTTP_X_REQUEST_ID"] = request_id
        return self.client.post(URL, data=json.dumps(body), content_type="application/json", **headers)

    def first(self):
        return self.post({"request_id": "req-1", "symptom": "fièvre et toux depuis 2 jours"}).json()

    def test_health_sans_jeton(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)

    def test_jeton_absent(self):
        r = self.post({"symptom": "toux"}, token=None)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json()["error"]["code"], "UNAUTHORIZED")

    def test_jeton_invalide(self):
        self.assertEqual(self.post({"symptom": "toux"}, token="faux").status_code, 401)

    def test_premier_appel(self):
        r = self.post({"request_id": "req-1", "symptom": "fièvre et toux depuis 2 jours"})
        self.assertEqual(r.status_code, 200)
        b = r.json()
        self.assertEqual(b["status"], "success")
        self.assertEqual(b["request_id"], "req-1")
        self.assertEqual(b["data"]["state"], "in_progress")
        self.assertTrue(b["data"]["disclaimer_required"])

    def test_en_tete_request_id_prioritaire(self):
        r = self.post({"request_id": "req-corps", "symptom": "toux"}, request_id="req-entete")
        self.assertEqual(r.json()["request_id"], "req-entete")

    def test_appel_suivant(self):
        d = self.first()["data"]
        r = self.post({
            "diagnosis_state": d["diagnosis_state"],
            "answer": {"question_id": d["next_question"]["question_id"], "value": "oui"},
        })
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["data"]["questions_asked"], 1)

    def test_symptome_et_jeton_ensemble(self):
        r = self.post({"symptom": "toux", "diagnosis_state": "x.y"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "INVALID_REQUEST")

    def test_ni_symptome_ni_jeton(self):
        self.assertEqual(self.post({"request_id": "req-1"}).status_code, 400)

    def test_symptome_vide(self):
        self.assertEqual(self.post({"symptom": "   "}).status_code, 400)

    def test_symptome_trop_long(self):
        self.assertEqual(self.post({"symptom": "a" * 501}).status_code, 400)

    def test_jeton_altere(self):
        d = self.first()["data"]
        bad = d["diagnosis_state"][:-3] + "AAA"
        r = self.post({"diagnosis_state": bad, "answer": {"question_id": "fievre", "value": "oui"}})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["details"]["reason"], "INVALID_STATE")

    def test_question_non_posee(self):
        d = self.first()["data"]
        r = self.post({"diagnosis_state": d["diagnosis_state"],
                       "answer": {"question_id": "inconnue", "value": "oui"}})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["details"]["reason"], "UNKNOWN_QUESTION")

    def test_valeur_hors_options(self):
        d = self.first()["data"]
        r = self.post({"diagnosis_state": d["diagnosis_state"],
                       "answer": {"question_id": d["next_question"]["question_id"], "value": "peut-etre"}})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["details"]["reason"], "INVALID_ANSWER_VALUE")

    def test_urgence(self):
        r = self.post({"symptom": "douleur thoracique intense qui irradie dans le bras gauche"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["data"]["state"], "emergency")