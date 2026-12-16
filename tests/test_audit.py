import json
from unittest.mock import patch
from django.test import SimpleTestCase
from knowledge.retrieval.text import tokenize
from knowledge.rag.generator import OpenAICompatibleGenerator
from knowledge.rag.pipeline import answer


class Audit(SimpleTestCase):
    def test_cough_forms(self):
        self.assertEqual(tokenize("Je tousse depuis 3 jours"), tokenize("J’ai une toux depuis 3 jours"))

    @patch.dict("os.environ", LLM_BASE_URL="http://localhost:11434/v1", LLM_MAX_TOKENS="80")
    @patch("urllib.request.urlopen")
    def test_incomplete_answer_falls_back(self, request):
        request.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices":[{"finish_reason":"length","message":{"content":"Phrase incomplète"}}]
        }).encode()
        result = answer("Qu'est-ce que la grippe ?", OpenAICompatibleGenerator())
        self.assertTrue(result["fallback"])
        self.assertNotIn("Phrase incomplète",result["answer"])
