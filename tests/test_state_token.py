"""ROLE : Jeton signé : altération, expiration, version, taille, aucun contenu sensible.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import os
import unittest

from knowledge.diagnosis import state
from knowledge.diagnosis.state import StateError, encode_state, decode_state


class StateTokenTests(unittest.TestCase):
    def setUp(self):
        os.environ["DIAGNOSIS_STATE_SECRET"] = "test-secret"
        os.environ["DIAGNOSIS_STATE_TTL_S"] = "3600"
        os.environ["MAX_STATE_CHARS"] = "4096"
        os.environ["DIAG_MAX_QUESTIONS"] = "8"
        self.cands = [["grippe", 0.5], ["rhume", 0.3]]

    def test_aller_retour(self):
        t = encode_state("fièvre", self.cands, [{"question_id": "q1", "value": "oui"}], "q2", now=1000)
        p = decode_state(t, now=1001)
        self.assertEqual(p["symptom"], "fièvre")
        self.assertEqual(p["answers"][0]["value"], "oui")
        self.assertEqual(p["pending"], "q2")

    def test_deterministe(self):
        a = encode_state("toux", self.cands, now=1000)
        b = encode_state("toux", self.cands, now=1000)
        self.assertEqual(a, b)

    def test_jeton_altere(self):
        t = encode_state("toux", self.cands, now=1000)
        bad = t[:-2] + ("AA" if t[-2:] != "AA" else "BB")
        with self.assertRaises(StateError) as c:
            decode_state(bad, now=1001)
        self.assertEqual(c.exception.reason, "INVALID_STATE")

    def test_corps_altere(self):
        t = encode_state("toux", self.cands, now=1000)
        body, sig = t.split(".")
        with self.assertRaises(StateError):
            decode_state("x" + body + "." + sig, now=1001)

    def test_expire(self):
        t = encode_state("toux", self.cands, now=1000)
        with self.assertRaises(StateError) as c:
            decode_state(t, now=1000 + 3601)
        self.assertEqual(c.exception.reason, "INVALID_STATE")

    def test_autre_version(self):
        import json
        raw = json.dumps({"v": 2, "exp": 99999, "symptom": "x", "candidates": [], "answers": [], "pending": None},
                         sort_keys=True, separators=(",", ":"))
        body = state._b64e(raw.encode("ascii"))
        with self.assertRaises(StateError):
            decode_state(body + "." + state._sign(body), now=1)

    def test_trop_grand(self):
        with self.assertRaises(StateError) as c:
            encode_state("x" * 5000, self.cands, now=1000)
        self.assertEqual(c.exception.reason, "STATE_TOO_LARGE")

    def test_trop_de_reponses(self):
        answers = [{"question_id": "q%d" % i, "value": "oui"} for i in range(9)]
        with self.assertRaises(StateError) as c:
            encode_state("toux", self.cands, answers, now=1000)
        self.assertEqual(c.exception.reason, "STATE_TOO_LARGE")

    def test_secret_different(self):
        t = encode_state("toux", self.cands, now=1000)
        os.environ["DIAGNOSIS_STATE_SECRET"] = "autre"
        with self.assertRaises(StateError):
            decode_state(t, now=1001)