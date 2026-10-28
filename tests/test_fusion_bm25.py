"""ROLE : RRF et BM25 sur de petits exemples calculés à la main.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
import unittest

from knowledge.retrieval.bm25 import BM25
from knowledge.retrieval.fusion import rrf
from knowledge.retrieval.search import HybridSearch
from knowledge.retrieval.text import tokenize


class FusionTests(unittest.TestCase):
    def test_rrf_calcule_a_la_main(self):
        # a : 1/61 + 1/61 ; b : 1/62 ; c : 1/62
        fused = rrf([["a", "b"], ["a", "c"]])
        self.assertEqual([d for d, _ in fused], ["a", "b", "c"])
        self.assertAlmostEqual(fused[0][1], 2 / 61)
        self.assertAlmostEqual(fused[1][1], 1 / 62)

    def test_rrf_document_present_dans_une_seule_liste(self):
        fused = dict(rrf([["a"], ["b"]]))
        self.assertAlmostEqual(fused["a"], 1 / 61)
        self.assertAlmostEqual(fused["b"], 1 / 61)

    def test_rrf_sans_doublon(self):
        fused = rrf([["a", "b", "c"], ["c", "b", "a"]])
        self.assertEqual(len(fused), 3)


class Bm25Tests(unittest.TestCase):
    def setUp(self):
        self.bm25 = BM25().build([["fievre", "toux"], ["gorge"], ["toux"]])

    def test_scores_calcules_a_la_main(self):
        # idf("toux") = ln(1,6) ; document court mieux classé
        result = self.bm25.search(["toux"], 5)
        self.assertEqual([i for i, _ in result], [2, 0])
        self.assertAlmostEqual(result[0][1], 0.5296, places=3)
        self.assertAlmostEqual(result[1][1], 0.3837, places=3)

    def test_terme_inconnu(self):
        self.assertEqual(self.bm25.search(["inconnu"], 5), [])


class TextTests(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(tokenize("Fièvre et TOUX, depuis 2 jours !"), ["fievre", "toux"])


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.search = HybridSearch().build([
            "fievre toux courbatures", "gorge mal douleur", "nez coule eternuements",
        ])

    def test_trouve_le_bon_document(self):
        hits = self.search.search("mal de gorge", 3)
        self.assertEqual(hits[0]["id"], 1)

    def test_hybride_porte_les_deux_rangs(self):
        hit = self.search.search("fievre toux", 3)[0]
        self.assertEqual(hit["id"], 0)
        self.assertEqual(hit["bm25_rank"], 1)
        self.assertEqual(hit["vector_rank"], 1)

    def test_deterministe(self):
        self.assertEqual(self.search.search("toux", 3), self.search.search("toux", 3))


if __name__ == "__main__":
    unittest.main()