"""Modèle du diagnostic construit sur les cas synthétiques : présélection hybride + statistiques."""
import os
from functools import lru_cache

from knowledge.diagnosis import calibration
from knowledge.diagnosis import cases as case_module
from knowledge.diagnosis.preselect import preselect
from knowledge.diagnosis.stats import compute_stats
from knowledge.retrieval import index_store
from knowledge.retrieval.text import tokenize

OPTIONS = ["oui", "non", "ne_sait_pas"]

# mot discriminant d'une preuve : s'il figure dans le symptôme, la preuve est déjà connue
MARKERS = {
    "fievre": {"fievre"}, "toux_seche": {"seche"}, "toux_grasse": {"crachats", "grasse"},
    "douleur_gorge": {"gorge"}, "courbatures": {"courbatures"}, "nez_qui_coule": {"nez"},
    "essoufflement": {"essoufflement", "souffle", "respirer"},
    "eternuements": {"eternuements", "eternue"}, "fatigue": {"fatigue"},
    "frissons": {"frissons"}, "maux_tete": {"tete", "maux", "migraine"},
}


class CaseModel:
    def __init__(self, all_cases=None):
        all_cases = all_cases or case_module.generate_cases()
        self.train, self.validation, self.test = case_module.split_cases(all_cases)
        self.evidence_ids = sorted(case_module.EVIDENCE)
        self.stats = compute_stats(self.train, self.evidence_ids)
        self.data_version = case_module.DATA_VERSION
        # index publié (build_index) s'il correspond exactement aux cas, sinon construit en mémoire
        texts = [case_module.case_text(c) for c in self.train]
        self.search, self.index_manifest, self.index_source = index_store.load_or_build(texts, self.data_version)
        self.temperature = 1.0
        self.calibration_report = None
        forced = os.environ.get("DIAG_CALIBRATION_T")
        if forced not in (None, ""):
            self.temperature = float(forced)
        else:  # température réglée sur la validation uniquement
            samples = calibration.collect_samples(self)
            self.temperature = calibration.fit_temperature(samples)
            self.calibration_report = calibration.report(samples, self.temperature)

    def calibrate(self, probs):
        return calibration.apply_temperature(probs, self.temperature)

    def preselect(self, symptom):
        probs = preselect(symptom, self.search, self.train)
        if not probs:  # symptôme hors du jeu de cas : fréquences de maladies (a priori)
            probs = dict(self.stats["prior"])
        return probs

    def mentioned(self, symptom):
        """Preuves déjà citées dans le symptôme : on ne les redemande pas."""
        tokens = set(tokenize(symptom))
        if case_module.DATA_FILE:  # tous les mots de la question doivent être dans le symptôme
            return [e for e in self.evidence_ids if set(case_module.EVIDENCE[e][1]) <= tokens]
        return [e for e in self.evidence_ids if tokens & MARKERS[e]]

    def question_ids(self):
        return list(self.evidence_ids)

    def question(self, question_id):
        return {
            "question_id": question_id,
            "text": case_module.EVIDENCE[question_id][0],
            "answer_type": "boolean",
            "options": list(OPTIONS),
        }

    def p_yes(self, question_id, diseases):
        table = self.stats["p_yes"][question_id]
        return {d: table.get(d, 0.5) for d in diseases}


@lru_cache(maxsize=1)
def get_model():
    return CaseModel()