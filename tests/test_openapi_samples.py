"""Le fichier OpenAPI est valide et décrit bien les vraies réponses du service (exemples réels)."""
import unittest

from tests.openapi_check import SPEC_PATH, check, check_response, load_spec

SPEC = load_spec()

FIRST = {"status": "success", "request_id": "req-0101", "data": {
    "hypotheses": [{"disease": "grippe", "probability": 0.4}, {"disease": "rhume", "probability": 0.3}],
    "probabilities_calibrated": False, "questions_asked": 0, "disclaimer_required": True,
    "state": "in_progress",
    "next_question": {"question_id": "courbatures", "text": "Avez-vous des courbatures ?",
                      "answer_type": "boolean", "options": ["oui", "non", "ne_sait_pas"]},
    "diagnosis_state": "eyJhbnN3ZXJzIjpbXX0.CwNm"}}
FINAL = {"status": "success", "request_id": "req-0107", "data": {
    "state": "final", "hypotheses": [{"disease": "angine", "probability": 0.78}],
    "probabilities_calibrated": True, "questions_asked": 6, "stop_reason": "confidence_reached",
    "disclaimer_required": True}}
EMERGENCY = {"status": "success", "request_id": "req-0200", "data": {
    "state": "emergency", "hypotheses": [], "probabilities_calibrated": False, "questions_asked": 0,
    "emergency_message": "Consultez un service d'urgence sans attendre.", "disclaimer_required": True}}
GENERAL = {"status": "success", "request_id": "req-0400", "data": {
    "answer": "Ceci est une réponse de démonstration.", "sources": [], "fallback": False,
    "disclaimer_required": False}}
HEALTH = {"status": "ok", "components": {"llm": "stub", "index": "loaded", "data_version": "synthetic-v1",
                                         "index_fingerprint": "ef50b99de015a1b2", "index_source": "persisted"}}
HEALTH_503 = {"status": "degraded", "components": {"llm": "stub", "index": "missing", "data_version": "unknown"}}
ERROR_401 = {"status": "error", "request_id": "req-0300", "error": {
    "code": "UNAUTHORIZED", "message": "Jeton inter-composants absent ou invalide.", "retryable": False,
    "details": None}}
ERROR_400 = {"status": "error", "request_id": "req-1005", "error": {
    "code": "INVALID_REQUEST", "message": "Requête invalide.", "retryable": False,
    "details": {"reason": "INVALID_STATE"}}}
ERROR_503 = {"status": "error", "request_id": "r", "error": {
    "code": "SERVICE_UNAVAILABLE", "message": "Le modèle est indisponible.", "retryable": True, "details": None}}


class SpecTests(unittest.TestCase):
    def test_trois_routes_documentees(self):
        self.assertEqual(set(SPEC["paths"]), {"/health", "/v1/diagnosis/steps", "/v1/questions/general"})

    def test_version_et_securite(self):
        self.assertEqual(SPEC["info"]["version"], "1.0.0")
        self.assertIn("InternalToken", SPEC["components"]["securitySchemes"])
        self.assertEqual(SPEC["paths"]["/health"]["get"]["security"], [])

    def test_toutes_les_references_se_resolvent(self):
        text = SPEC_PATH.read_text(encoding="utf-8")
        for name in {part.split('"')[0] for part in text.split('#/components/schemas/')[1:]}:
            self.assertIn(name, SPEC["components"]["schemas"])


class RealResponsesTests(unittest.TestCase):
    def assertConforme(self, path, method, status, body):
        self.assertEqual(check_response(path, method, status, body), [])

    def test_diagnostic_premier_appel(self):
        self.assertConforme("/v1/diagnosis/steps", "post", 200, FIRST)

    def test_diagnostic_final(self):
        self.assertConforme("/v1/diagnosis/steps", "post", 200, FINAL)

    def test_diagnostic_urgence(self):
        self.assertConforme("/v1/diagnosis/steps", "post", 200, EMERGENCY)

    def test_question_generale(self):
        self.assertConforme("/v1/questions/general", "post", 200, GENERAL)

    def test_sante(self):
        self.assertConforme("/health", "get", 200, HEALTH)
    
    def test_sante_degradee(self):
        self.assertConforme("/health", "get", 503, HEALTH_503)

    def test_erreurs(self):
        self.assertConforme("/v1/diagnosis/steps", "post", 401, ERROR_401)
        self.assertConforme("/v1/diagnosis/steps", "post", 400, ERROR_400)
        self.assertConforme("/v1/questions/general", "post", 503, ERROR_503)


class ValidateurTests(unittest.TestCase):
    """Le validateur détecte bien les réponses hors contrat."""

    def errors(self, body):
        return check_response("/v1/diagnosis/steps", "post", 200, body)

    def test_champ_obligatoire_absent(self):
        bad = {"status": "success", "request_id": "r", "data": {k: v for k, v in FIRST["data"].items()
                                                                  if k != "disclaimer_required"}}
        self.assertTrue(any("disclaimer_required" in e for e in self.errors(bad)))

    def test_etat_inconnu(self):
        bad = {**FINAL, "data": {**FINAL["data"], "state": "termine"}}
        self.assertTrue(self.errors(bad))

    def test_probabilite_hors_bornes(self):
        bad = {**FINAL, "data": {**FINAL["data"], "hypotheses": [{"disease": "x", "probability": 1.5}]}}
        self.assertTrue(self.errors(bad))

    def test_trop_d_hypotheses(self):
        many = [{"disease": "d%d" % i, "probability": 0.1} for i in range(6)]
        bad = {**FINAL, "data": {**FINAL["data"], "hypotheses": many}}
        self.assertTrue(self.errors(bad))

    def test_type_incorrect(self):
        bad = {**FINAL, "data": {**FINAL["data"], "questions_asked": "six"}}
        self.assertTrue(self.errors(bad))

    def test_requete_valeur_texte_ou_nombre(self):
        schema = SPEC["components"]["schemas"]["DiagnosisRequest"]
        ok = {"request_id": "r", "diagnosis_state": "a.b", "answer": {"question_id": "q", "value": "oui"}}
        self.assertEqual(check(SPEC, schema, ok), [])
        ok["answer"]["value"] = 3
        self.assertEqual(check(SPEC, schema, ok), [])
        ok["answer"]["value"] = [1]
        self.assertTrue(check(SPEC, schema, ok))


if __name__ == "__main__":
    unittest.main()