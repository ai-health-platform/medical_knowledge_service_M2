"""ROLE : Douleur thoracique → emergency dès le 1er appel.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""

import unittest

from knowledge.diagnosis.emergency import EMERGENCY_MESSAGE, is_emergency


class EmergencyTests(unittest.TestCase):
    def test_douleur_thoracique_bras_gauche(self):
        self.assertTrue(is_emergency("J'ai une douleur thoracique intense qui irradie dans le bras gauche"))

    def test_douleur_thoracique_essoufflement(self):
        self.assertTrue(is_emergency("douleur thoracique avec essoufflement"))

    def test_accents_et_majuscules(self):
        self.assertTrue(is_emergency("DOULEUR THORACIQUE ET ESSOUFFLÉ"))

    def test_symptome_banal(self):
        self.assertFalse(is_emergency("fièvre et toux depuis 2 jours"))

    def test_preuve_grave_dans_une_reponse(self):
        answers = [{"question_id": "perte_connaissance", "value": "oui"}]
        self.assertTrue(is_emergency("malaise", answers, severe_evidence={"perte_connaissance"}))

    def test_reponse_non_ne_declenche_pas(self):
        answers = [{"question_id": "perte_connaissance", "value": "non"}]
        self.assertFalse(is_emergency("malaise", answers, severe_evidence={"perte_connaissance"}))

    def test_message_present(self):
        self.assertTrue(EMERGENCY_MESSAGE)


if __name__ == "__main__":
    unittest.main()