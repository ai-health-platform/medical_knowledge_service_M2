"""Moteur du démo : lecture des conversations, modèle bayésien et choix de la question par gain d'information."""
import re
import unicodedata

import numpy as np

# corrections de fautes fréquentes de saisie ou d'encodage dans les données
FIXES = {"déià": "déjà", "Medecir": "Medecin"}

YES = {"oui", "yes", "o"}
NO = {"non", "no", "n"}
UNKNOWN_PREFIXES = ("je ne sais", "ne sait", "ne sais")


def strip_accents(text):
    text = unicodedata.normalize("NFD", str(text))
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def norm(text):
    """Minuscules, sans accents, sans ponctuation finale, espaces simples."""
    text = strip_accents(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" ?.!:;,")


def parse_conversation(text):
    """'Medecin : Q ?Patient : Oui.Medecin : ...' -> [(question, réponse), ...]."""
    text = str(text)
    for wrong, right in FIXES.items():
        text = text.replace(wrong, right)
    pairs = []
    for piece in re.split(r"(?i)m[ée]decin\s*:", text):
        parts = re.split(r"(?i)\bpatient\s*:", piece, maxsplit=1)
        if len(parts) != 2:
            continue
        question = parts[0].strip(" \n\t")
        answer = parts[1].strip(" \n\t")
        if question and answer:
            pairs.append((question, answer))
    return pairs


def answer_value(answer):
    """1 = oui, 0 = non, None = autre réponse (ignorée par ce modèle simple)."""
    a = norm(answer)
    if a in YES:
        return 1
    if a in NO:
        return 0
    return None


def is_unknown(answer):
    return norm(answer).startswith(UNKNOWN_PREFIXES)


def entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(axis=-1)


class NBModel:
    """Naïve Bayes sur preuves oui/non, estimée par comptage avec lissage de Laplace.

    p_yes[q, d] = (oui + 1) / (oui + non + 2), calculé sur les cas où la question a été posée.
    """

    def __init__(self, diseases, prior, p_yes, questions):
        self.diseases = list(diseases)
        self.prior = np.asarray(prior, dtype=float)          # (n_d,)
        self.p_yes = np.asarray(p_yes, dtype=float)          # (n_q, n_d)
        self.questions = list(questions)                      # [{"id", "text", "count"}]
        self.index = {q["id"]: i for i, q in enumerate(self.questions)}

    # ---- probabilités
    def posterior(self, evidence, base=None):
        """evidence : {id_question: 0 ou 1}. `base` : probabilités de départ (sinon la fréquence des maladies)."""
        start = self.prior if base is None else np.asarray(base, dtype=float)
        log_p = np.log(np.clip(start, 1e-12, 1.0))
        for qid, value in evidence.items():
            row = self.p_yes[self.index[qid]]
            log_p = log_p + np.log(np.clip(row if value == 1 else 1 - row, 1e-12, 1.0))
        log_p -= log_p.max()
        p = np.exp(log_p)
        return p / p.sum()

    def top(self, probs, k=5):
        order = np.argsort(-probs, kind="stable")[:k]
        return [(self.diseases[i], float(probs[i])) for i in order]

    # ---- choix de la question
    def gains(self, probs):
        """Gain d'information attendu (en bits) de chaque question."""
        p_yes_total = self.p_yes @ probs                                   # (n_q,)
        post_yes = self.p_yes * probs / np.clip(p_yes_total[:, None], 1e-12, None)
        post_no = (1 - self.p_yes) * probs / np.clip((1 - p_yes_total)[:, None], 1e-12, None)
        expected = p_yes_total * entropy(post_yes) + (1 - p_yes_total) * entropy(post_no)
        return entropy(probs) - expected

    def next_question(self, probs, asked, allowed=None):
        """(id, gain) de la meilleure question non posée, ou None. `allowed` limite le choix."""
        gains = self.gains(probs)
        best = None
        for i, q in enumerate(self.questions):
            if q["id"] in asked or (allowed is not None and q["id"] not in allowed):
                continue
            if best is None or gains[i] > best[1] + 1e-12:
                best = (q["id"], float(gains[i]))
        return best

    # ---- sérialisation
    def to_dict(self):
        return {"diseases": self.diseases, "prior": self.prior.tolist(),
                "p_yes": self.p_yes.tolist(), "questions": self.questions}

    @classmethod
    def from_dict(cls, d):
        return cls(d["diseases"], d["prior"], d["p_yes"], d["questions"])


def run_adaptive(model, case_evidence, confidence=0.75, max_questions=8, min_questions=2, min_gain=0.01,
                 base=None, exclude=()):
    """Boucle adaptative : on ne peut poser que les questions auxquelles le dossier a répondu.

    `base` : probabilités de départ (par exemple celles du RAG) ; `exclude` : questions déjà connues.
    Retourne (probabilités finales, étapes, raison d'arrêt).
    """
    probs = model.posterior({}, base)
    asked, steps, evidence = [], [], {}
    excluded = set(exclude)
    while True:
        top_p = float(probs.max())
        if len(asked) >= min_questions and top_p >= confidence:
            reason = "confiance atteinte"
            break
        if len(asked) >= max_questions:
            reason = "nombre maximal de questions"
            break
        best = model.next_question(probs, asked, allowed=set(case_evidence) - excluded)
        if best is None:
            reason = "plus de question disponible"
            break
        if best[1] < min_gain and len(asked) >= min_questions:
            reason = "gain d'information trop faible"
            break
        qid = best[0]
        asked.append(qid)
        evidence[qid] = case_evidence[qid]
        probs = model.posterior(evidence, base)
        name, p = model.top(probs, 1)[0]
        steps.append({"question_id": qid, "answer": case_evidence[qid], "top": name, "probability": p})
    return probs, steps, reason