# Évaluation du diagnostic (US10, partielle)

- Jeu de cas : synthetic-v1 (synthétique), patients simulés : 36 (test)
- Le patient simulé répond selon les preuves du cas ; symptôme initial : 1 à 3 preuves du cas
- Mêmes règles d'arrêt, mêmes statistiques et même choix de question pour les deux méthodes
- Calibration : température T = 1.3 réglée sur la validation uniquement (erreur de calibration sur la validation : 0.110 avant, 0.057 après)
- Non faite : classifieur supervisé (référence 2)

| Méthode | Top-1 | Top-3 | Top-5 | Questions (moy.) | Erreur de calibration |
|---|---|---|---|---|---|
| Hybride + Bayes, sans calibration | 0.556 | 0.917 | 0.944 | 3.39 | 0.275 |
| Hybride + Bayes, calibrée (T=1.3) | 0.556 | 0.917 | 0.944 | 3.92 | 0.239 |
| Naïve Bayes complète (réf. 1) | 0.722 | 0.944 | 1.000 | 4.56 | 0.060 |
