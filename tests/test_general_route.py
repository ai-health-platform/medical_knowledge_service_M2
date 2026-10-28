"""ROLE : Route A avec LLM simulé : réponse non vide, sources vides, prompt transmis, hors domaine → fallback, pas de diagnostic ni prescription, LLM indisponible → 503, délai → 504.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import json
import os
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from knowledge.rag.generator import LLMTimeout, LLMUnavailable
from knowledge.rag.prompts import SYSTEM_PROMPT

URL = "/v1/questions/general"
GRIPPE = "Quels sont les symptômes de la grippe ?"


class GeneralRouteTests(SimpleTestCase):
    def setUp(self):
        os.environ["INTERNAL_TOKEN"] = "test-token"
        os.environ["LLM_BACKEND"] = "stub"

    def post(self, body, token="test-token"):
        headers = {"HTTP_X_INTERNAL_TOKEN": token} if token is not None else {}
        return self.client.post(URL, data=json.dumps(body), content_type="application/json", **headers)

    def fake(self, text="Information générale sur la grippe."):
        g = MagicMock()
        g.generate.return_value = text
        return g

    def test_question_generale(self):
        r = self.post({"request_id": "req-9", "question": GRIPPE})
        self.assertEqual(r.status_code, 200)
        b = r.json()
        self.assertEqual(b["status"], "success")
        self.assertEqual(b["request_id"], "req-9")
        self.assertTrue(b["data"]["answer"])
        self.assertEqual(b["data"]["sources"], [])
        self.assertFalse(b["data"]["fallback"])
        self.assertFalse(b["data"]["disclaimer_required"])

    def test_prevention(self):
        r = self.post({"question": "Comment prévenir l'hypertension ?"})
        self.assertFalse(r.json()["data"]["fallback"])

    def test_sante_personnelle_avertissement(self):
        r = self.post({"question": "J'ai de la fièvre depuis deux jours, que faire ?"})
        self.assertTrue(r.json()["data"]["disclaimer_required"])

    def test_prompt_systeme_transmis(self):
        g = self.fake()
        with patch("knowledge.views.get_generator", return_value=g):
            self.post({"question": GRIPPE})
        g.generate.assert_called_once_with(SYSTEM_PROMPT, GRIPPE)

    def test_hors_domaine_repli_sans_appel_llm(self):
        g = self.fake()
        with patch("knowledge.views.get_generator", return_value=g):
            r = self.post({"question": "Quelle est la capitale de la France ?"})
        d = r.json()["data"]
        self.assertTrue(d["fallback"])
        self.assertEqual(d["sources"], [])
        g.generate.assert_not_called()

    def test_demande_de_diagnostic_refusee(self):
        g = self.fake()
        with patch("knowledge.views.get_generator", return_value=g):
            r = self.post({"question": "Est-ce que j'ai la grippe ?"})
        d = r.json()["data"]
        self.assertTrue(d["fallback"])
        self.assertTrue(d["disclaimer_required"])
        g.generate.assert_not_called()

    def test_reponse_avec_diagnostic_remplacee(self):
        g = self.fake("Vous avez la grippe, prenez 500 mg de paracétamol.")
        with patch("knowledge.views.get_generator", return_value=g):
            r = self.post({"question": GRIPPE})
        d = r.json()["data"]
        self.assertTrue(d["fallback"])
        self.assertNotIn("Vous avez la grippe", d["answer"])

    def test_urgence(self):
        g = self.fake()
        with patch("knowledge.views.get_generator", return_value=g):
            r = self.post({"question": "J'ai une douleur thoracique intense qui irradie dans le bras gauche"})
        d = r.json()["data"]
        self.assertIn("urgence", d["answer"].lower())
        self.assertTrue(d["disclaimer_required"])
        g.generate.assert_not_called()

    def test_llm_indisponible(self):
        g = MagicMock()
        g.generate.side_effect = LLMUnavailable()
        with patch("knowledge.views.get_generator", return_value=g):
            r = self.post({"question": GRIPPE})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()["error"]["code"], "SERVICE_UNAVAILABLE")
        self.assertTrue(r.json()["error"]["retryable"])

    def test_delai_depasse(self):
        g = MagicMock()
        g.generate.side_effect = LLMTimeout()
        with patch("knowledge.views.get_generator", return_value=g):
            r = self.post({"question": GRIPPE})
        self.assertEqual(r.status_code, 504)
        self.assertEqual(r.json()["error"]["code"], "SERVICE_TIMEOUT")

    def test_question_vide(self):
        self.assertEqual(self.post({"question": "   "}).status_code, 400)

    def test_question_trop_longue(self):
        self.assertEqual(self.post({"question": "a" * 2001}).status_code, 400)

    def test_jeton_invalide(self):
        self.assertEqual(self.post({"question": GRIPPE}, token="faux").status_code, 401)