"""Référence 2 : classifieur supervisé (régression logistique multiclasse, numpy seul).

Entrée : les réponses connues. Pour chaque preuve, deux indicateurs : « oui » et « non » (inconnu = 0 et 0).
L'entraînement utilise aussi des versions masquées des dossiers (seules quelques preuves révélées), car pendant
le diagnostic on ne connaît qu'une partie des réponses.
"""
import random

import numpy as np


class SoftmaxClassifier:
    def __init__(self, evidence_ids, diseases, l2=1.0, lr=0.5, epochs=300, masks_per_case=6, seed=7):
        self.evidence_ids = list(evidence_ids)
        self.diseases = list(diseases)
        self.index = {e: i for i, e in enumerate(self.evidence_ids)}
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.masks_per_case, self.seed = masks_per_case, seed
        n = len(self.evidence_ids)
        self.W = np.zeros((2 * n, len(self.diseases)))
        self.b = np.zeros(len(self.diseases))

    def features(self, evidence):
        """evidence : {preuve: 0 ou 1} (les preuves absentes sont inconnues)."""
        n = len(self.evidence_ids)
        x = np.zeros(2 * n)
        for e, value in evidence.items():
            i = self.index[e]
            x[i if value == 1 else n + i] = 1.0
        return x

    def _dataset(self, cases):
        rng = random.Random(self.seed)
        d_index = {d: i for i, d in enumerate(self.diseases)}
        rows, labels = [], []
        for case in cases:
            ev = case["evidence"]
            variants = [dict(ev)]
            keys = sorted(ev)
            for _ in range(self.masks_per_case):
                revealed = rng.sample(keys, rng.randint(1, len(keys)))
                variants.append({k: ev[k] for k in revealed})
            for variant in variants:
                rows.append(self.features(variant))
                labels.append(d_index[case["disease"]])
        return np.array(rows), np.array(labels)

    def fit(self, cases):
        X, y = self._dataset(cases)
        Y = np.eye(len(self.diseases))[y]
        n = len(X)
        for _ in range(self.epochs):
            P = self._softmax(X @ self.W + self.b)
            grad = (P - Y)
            self.W -= self.lr * (X.T @ grad / n + self.l2 * self.W / n)
            self.b -= self.lr * grad.mean(axis=0)
        return self

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    def predict_proba(self, evidence):
        return self._softmax(self.features(evidence) @ self.W + self.b)

    def top(self, evidence, k=5):
        p = self.predict_proba(evidence)
        order = np.argsort(-p, kind="stable")[:k]
        return [{"disease": self.diseases[i], "probability": float(p[i])} for i in order]