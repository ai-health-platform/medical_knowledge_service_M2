# Rapport d'évaluation et de calibration : module M2

Date : 2026-11-30 · jeu de cas : synthetic-v1 (synthétique) · cas : 252 entraînement, 72 validation, 36 test · recherche vectorielle : faiss

## 1. Protocole

- Patients simulés : pour chaque cas hors entraînement, 1 à 3 preuves présentes sont tirées au hasard (graine fixe) et donnent le symptôme initial ; le patient répond ensuite selon les preuves du cas.
- Recherche : 108 cas hors entraînement (validation et test). Diagnostic : 36 cas du jeu de test figé.
- Mêmes statistiques, mêmes règles d'arrêt et même choix de question (gain d'information) pour toutes les méthodes de diagnostic ; seule la façon d'obtenir les probabilités ou la décision finale change.
- Le jeu de test n'a servi ni à régler les seuils ni à calibrer : la température est réglée sur la validation uniquement.

## 2. Recherche de cas (US6)

| Méthode | Top-1 | Top-3 | Recall@6 | MRR |
|---|---|---|---|---|
| BM25 seul | 59.3 % | 91.7 % | 98.1 % | 0.758 |
| Vectoriel seul | 62.0 % | 91.7 % | 95.4 % | 0.765 |
| Hybride (RRF) | 61.1 % | 91.7 % | 96.3 % | 0.762 |

**Lecture :** l'hybride obtient 61.1 % en Top-1, contre 62.0 % pour la meilleure recherche seule (Vectoriel seul) : écart de -0.9 point(s), pour une incertitude d'environ ±9.2 point(s) à 95 % (écart non significatif).

## 3. Diagnostic différentiel (US10)

| Méthode | Top-1 | Top-3 | Top-5 | Questions (moy.) | Erreur de calibration |
|---|---|---|---|---|---|
| Hybride + Bayes, sans calibration | 55.6 % | 91.7 % | 94.4 % | 3.39 | 0.275 |
| Hybride + Bayes, calibrée (T=1.3) | 55.6 % | 91.7 % | 94.4 % | 3.92 | 0.239 |
| Naïve Bayes complète (réf. 1) | 72.2 % | 94.4 % | 100.0 % | 4.56 | 0.060 |
| Classifieur supervisé (réf. 2) | 69.4 % | 94.4 % | 100.0 % | 4.56 | 0.070 |

**Lecture :** la meilleure précision Top-1 est obtenue par « Naïve Bayes complète (réf. 1) » (72.2 %, incertitude d'environ ±14.6 point(s) pour 36 cas) ; le moins de questions est posé par « Hybride + Bayes, sans calibration » (3.39 en moyenne).

## 4. Calibration (US8-7)

- Température T = 1.3, réglée sur 72 patients simulés de validation (p proportionnelle à p^(1/T)).
- Validation : erreur de calibration 0.110 avant, 0.057 après ; log-vraisemblance négative 1.306 avant, 1.282 après.
- Test : erreur de calibration 0.275 sans calibration, 0.239 avec ; questions en moyenne 3.39 contre 3.92 ; Top-1 55.6 % contre 55.6 %.

## 5. Seuils retenus (DV-09)

| Paramètre | Valeur | Statut |
|---|---|---|
| Confiance d'arrêt (calibrée) | 0.75 | valeur de départ |
| Écart minimal avec la 2e maladie | 0.10 | valeur de départ |
| Questions minimales avant arrêt sur confiance | 2 | ajout non prévu par le guide |
| Questions maximales | 8 | valeur de départ |
| Gain d'information minimal | 0.01 bit | valeur de départ |
| Cas retenus avant regroupement (N) | 30 | valeur de départ |
| Maladies candidates (K) | 6 | valeur de départ |
| Température du softmax de présélection | 0.1 | non réglée sur la validation |
| Température de calibration | 1.3 | réglée sur la validation |

Ces valeurs sont à valider avec le professeur : aucune n'a été optimisée sur le jeu de test.

## 6. Limites

- Données synthétiques : les profils de maladies sont inventés ; les probabilités n'ont aucune valeur médicale.
- Peu de maladies (6) et des cas simulés : les scores sont plus élevés que sur de vrais dossiers.
- Embeddings par hachage (hors ligne), pas un modèle sémantique : le gain de la recherche vectorielle est sous-estimé.
- Jeu de test de 36 cas : l'incertitude est de l'ordre de ±15 points sur le Top-1.
- La liste des signes graves (urgence) est provisoire et à valider (DV-11).

## 7. Conclusion

- Recherche : l'hybride est au moins équivalent aux recherches seules.
- Diagnostic : la calibration réduit l'erreur de calibration sur le test (0.239 contre 0.275).
- Référence supervisée : 69.4 % en Top-1 contre 55.6 % pour la méthode retenue calibrée.
- Méthode retenue contre naïve Bayes complète : Top-1 55.6 % contre 72.2 % (écart de -16.7 point(s), au-delà de l'incertitude d'environ ±16.2 point(s)) ; moins de questions (3.92 contre 4.56).
- La méthode retenue est conservée seulement si elle apporte un avantage mesuré ou si l'explicabilité justifie son coût (guide, section 10) : lire ces chiffres avec le professeur.
