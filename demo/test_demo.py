import unittest

import numpy as np
import pandas as pd

from engine import NBModel, answer_value, norm, parse_conversation, run_adaptive
from rag import CaseRAG, clean_text
from urgence import RED_FLAGS, severe_in_text

CONV = ("Medecin : Habitez-vous avec 4 personnes ou plus?Patient : Oui."
        "Médecin : Avez-vous de la fièvre?Patient : Non."
        "Medecin : Quelle est l'intensité de la douleur?Patient : 5."
        "Medecin : Avez-vous toussé?Patient : Je ne sais pas.")


def guide_model():
    """Exemple chiffré du guide : grippe 0,5 / bronchite 0,3 / rhume 0,2."""
    questions = [{"id": "fievre", "text": "Fièvre ?", "count": 1},
                 {"id": "toux_seche", "text": "Toux sèche ?", "count": 1}]
    p_yes = [[0.9, 0.4, 0.2], [0.3, 0.8, 0.5]]  # lignes : questions ; colonnes : grippe, bronchite, rhume
    return NBModel(["grippe", "bronchite", "rhume"], [0.5, 0.3, 0.2], p_yes, questions)


class ParsingTests(unittest.TestCase):
    def test_decoupage_en_couples(self):
        pairs = parse_conversation(CONV)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs[0], ("Habitez-vous avec 4 personnes ou plus?", "Oui."))

    def test_accents_et_majuscules_du_mot_medecin(self):
        self.assertEqual(len(parse_conversation("MÉDECIN : A?patient : Oui.médecin : B?Patient : Non.")), 2)

    def test_conversation_illisible(self):
        self.assertEqual(parse_conversation("texte sans format"), [])

    def test_valeurs_des_reponses(self):
        self.assertEqual(answer_value("Oui."), 1)
        self.assertEqual(answer_value(" non "), 0)
        self.assertIsNone(answer_value("5."))
        self.assertIsNone(answer_value("Je ne sais pas."))

    def test_normalisation_des_questions(self):
        self.assertEqual(norm("  Avez-vous de la FIÈVRE ? "), "avez-vous de la fievre")


class ModelTests(unittest.TestCase):
    def test_mise_a_jour_exemple_du_guide(self):
        p = guide_model().posterior({"fievre": 1})
        self.assertAlmostEqual(p[0], 0.738, places=3)
        self.assertAlmostEqual(p[1], 0.197, places=3)
        self.assertAlmostEqual(p[2], 0.066, places=3)

    def test_fievre_non(self):
        p = guide_model().posterior({"fievre": 0})
        self.assertAlmostEqual(p[0], 0.128, places=3)
        self.assertAlmostEqual(p[1], 0.462, places=3)

    def test_gain_d_information_exemple_du_guide(self):
        m = guide_model()
        gains = m.gains(m.posterior({}))
        self.assertAlmostEqual(gains[0], 0.295, delta=0.005)
        self.assertAlmostEqual(gains[1], 0.142, delta=0.005)

    def test_choisit_la_meilleure_question_sans_repetition(self):
        m = guide_model()
        probs = m.posterior({})
        self.assertEqual(m.next_question(probs, [])[0], "fievre")
        self.assertEqual(m.next_question(probs, ["fievre"])[0], "toux_seche")
        self.assertIsNone(m.next_question(probs, ["fievre", "toux_seche"]))

    def test_somme_egale_un(self):
        self.assertAlmostEqual(guide_model().posterior({"fievre": 1, "toux_seche": 0}).sum(), 1.0)

    def test_serialisation(self):
        m = guide_model()
        copy = NBModel.from_dict(m.to_dict())
        np.testing.assert_allclose(copy.posterior({"fievre": 1}), m.posterior({"fievre": 1}))

    def test_probabilites_de_depart_personnalisees(self):
        m = guide_model()
        start = m.posterior({}, base=[0.1, 0.8, 0.1])
        np.testing.assert_allclose(start, [0.1, 0.8, 0.1])

    def test_boucle_adaptative_ne_pose_que_les_questions_du_dossier(self):
        m = guide_model()
        probs, steps, reason = run_adaptive(m, {"toux_seche": 1}, min_questions=0)
        self.assertEqual([s["question_id"] for s in steps], ["toux_seche"])
        self.assertTrue(reason)

    def test_boucle_adaptative_exclut_les_symptomes_deja_donnes(self):
        m = guide_model()
        _, steps, _ = run_adaptive(m, {"fievre": 1, "toux_seche": 1}, min_questions=0, exclude=["fievre"])
        self.assertEqual([s["question_id"] for s in steps], ["toux_seche"])


class UrgenceTests(unittest.TestCase):
    def test_liste_des_signes_du_formulaire(self):
        self.assertGreaterEqual(len(RED_FLAGS), 5)

    def test_question_grave_detectee(self):
        self.assertTrue(severe_in_text("Avez-vous une douleur thoracique ?"))
        self.assertTrue(severe_in_text("Avez-vous déjà eu une perte de conscience ?"))

    def test_question_banale_non_detectee(self):
        self.assertFalse(severe_in_text("Avez-vous de la fièvre ?"))


def small_rag():
    """Mini jeu : 3 maladies, 3 symptômes."""
    questions = [{"id": "fievre", "text": "Avez-vous de la fièvre ?", "count": 30},
                 {"id": "gorge", "text": "Avez-vous mal à la gorge ?", "count": 30},
                 {"id": "nez", "text": "Avez-vous le nez qui coule ?", "count": 30}]
    p_yes = [[0.9, 0.5, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9]]
    model = NBModel(["grippe", "angine", "rhume"], [1 / 3] * 3, p_yes, questions)
    rows = []
    profiles = {"grippe": {"fievre": 1}, "angine": {"gorge": 1, "fievre": 1}, "rhume": {"nez": 1}}
    for disease, ev in profiles.items():
        for _ in range(10):
            rows.append({"maladie": disease, "split": "train", "evidence": dict(ev)})
    return model, CaseRAG(model, pd.DataFrame(rows))


class RagTests(unittest.TestCase):
    def test_nettoyage_des_mots_generiques(self):
        self.assertEqual(clean_text("Avez-vous mal à la gorge ?"), "mal gorge")

    def test_la_recherche_trouve_la_bonne_maladie(self):
        model, rag = small_rag()
        result = rag.retrieve(["nez"])
        self.assertEqual(model.top(result["presel"], 1)[0][0], "rhume")
        result = rag.retrieve(["gorge"])
        self.assertEqual(model.top(result["presel"], 1)[0][0], "angine")

    def test_probabilites_de_depart_somme_un_et_aucune_maladie_exclue(self):
        model, rag = small_rag()
        base = rag.retrieve(["nez"])["base"]
        self.assertAlmostEqual(base.sum(), 1.0)
        self.assertTrue((base > 0).all())

    def test_detail_de_la_recherche_pour_l_affichage(self):
        _, rag = small_rag()
        result = rag.retrieve(["gorge"])
        self.assertTrue(result["hits"])
        self.assertEqual(set(result["hits"][0]), {"Cas", "Maladie", "Rang BM25", "Rang vectoriel", "Score RRF"})

    def test_requete_sans_mot_utile(self):
        _, rag = small_rag()
        self.assertIsNone(rag.retrieve([]))

    def test_deterministe(self):
        _, rag = small_rag()
        a, b = rag.retrieve(["fievre"]), rag.retrieve(["fievre"])
        np.testing.assert_allclose(a["base"], b["base"])


if __name__ == "__main__":
    unittest.main()