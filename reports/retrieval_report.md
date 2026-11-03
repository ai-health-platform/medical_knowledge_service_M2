# Évaluation de la recherche de cas (US6)

- Jeu de cas : synthetic-v1 (synthétique), requêtes : 108 (held_out), index entraînement : 252 cas
- Recherche vectorielle : faiss, embeddings par hachage
- Classement des maladies : somme de 1/(60 + rang) des 30 meilleurs cas retrouvés

| Méthode | Top-1 | Top-3 | Recall@6 | MRR |
|---|---|---|---|---|
| BM25 seul | 0.593 | 0.917 | 0.981 | 0.758 |
| Vectoriel seul | 0.620 | 0.917 | 0.954 | 0.765 |
| Hybride (RRF) | 0.611 | 0.917 | 0.963 | 0.762 |
