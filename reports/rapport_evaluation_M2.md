# Rapport d'évaluation et de calibration : module M2

Date : 2026-12-13 · jeu de cas : dataset-f0f68828 · cas : 3213 entraînement, 917 validation, 458 test · recherche vectorielle : faiss

## 1\. Protocole

* Patients simulés : pour chaque cas hors entraînement, 1 à 3 preuves présentes sont tirées au hasard (graine fixe) et donnent le symptôme initial ; le patient répond ensuite selon les preuves du cas.
* Recherche : 1375 cas hors entraînement (validation et test). Diagnostic : 458 cas du jeu de test figé.
* Mêmes statistiques, mêmes règles d'arrêt et même choix de question (gain d'information) pour toutes les méthodes de diagnostic ; seule la façon d'obtenir les probabilités ou la décision finale change.
* Le jeu de test n'a servi ni à régler les seuils ni à calibrer : la température est réglée sur la validation uniquement.

## 2\. Recherche de cas (US6)

|Méthode|Top-1|Top-3|Recall@6|MRR|
|-|-|-|-|-|
|BM25 seul|84.6 %|96.5 %|98.2 %|0.907|
|Vectoriel seul|79.1 %|94.0 %|96.4 %|0.864|
|Hybride (RRF)|84.4 %|96.4 %|98.0 %|0.904|

**Lecture :** l'hybride obtient 84.4 % en Top-1, contre 84.6 % pour la meilleure recherche seule (BM25 seul) : écart de -0.2 point(s), pour une incertitude d'environ ±1.9 point(s) à 95 % (écart non significatif).

## 3\. Diagnostic différentiel (US10)

|Méthode|Top-1|Top-3|Top-5|Questions (moy.)|Erreur de calibration|
|-|-|-|-|-|-|
|Hybride + Bayes, sans calibration|87.8 %|96.9 %|98.0 %|1.23|0.071|
|Hybride + Bayes, calibrée (T=1.7)|88.0 %|97.4 %|98.0 %|1.74|0.038|
|Naïve Bayes complète (réf. 1)|85.2 %|97.8 %|98.9 %|8.00|0.613|
|Classifieur supervisé (réf. 2)|92.6 %|98.7 %|98.9 %|8.00|0.524|

**Lecture :** la meilleure précision Top-1 est obtenue par « Classifieur supervisé (réf. 2) » (92.6 %, incertitude d'environ ±2.4 point(s) pour 458 cas) ; le moins de questions est posé par « Hybride + Bayes, sans calibration » (1.23 en moyenne).

## 4\. Calibration (US8-7)

* Température T = 1.7, réglée sur 917 patients simulés de validation (p proportionnelle à p^(1/T)).
* Validation : erreur de calibration 0.072 avant, 0.027 après ; log-vraisemblance négative 0.949 avant, 0.899 après.
* Test : erreur de calibration 0.071 sans calibration, 0.038 avec ; questions en moyenne 1.23 contre 1.74 ; Top-1 87.8 % contre 88.0 %.

## 5\. Seuils retenus (DV-09)

|Paramètre|Valeur|Statut|
|-|-|-|
|Confiance d'arrêt (calibrée)|0.75|valeur de départ|
|Écart minimal avec la 2e maladie|0.10|valeur de départ|
|Questions minimales avant arrêt sur confiance|2|ajout non prévu par le guide|
|Questions maximales|8|valeur de départ|
|Gain d'information minimal|0.01 bit|valeur de départ|
|Cas retenus avant regroupement (N)|30|valeur de départ|
|Maladies candidates (K)|6|valeur de départ|
|Température du softmax de présélection|0.1|non réglée sur la validation|
|Température de calibration|1.7|réglée sur la validation|

Ces valeurs sont à valider avec le professeur : aucune n'a été optimisée sur le jeu de test.

## 6\. Limites

* Données du fichier dataset-f0f68828 : conversations médecin-patient en français construites à partir du jeu DDXPlus (Fansi Tchango et al., NeurIPS 2022, licence CC-BY 4.0), dont le jeu d'entraînement compte environ 1 025 600 patients synthétiques et 49 pathologies. Ce sont des patients simulés, jamais de vrais dossiers. Après nettoyage (doublons retirés), le modèle utilise un échantillon d'au plus 100 cas par maladie, et seules les réponses Oui/Non sont exploitées. Les probabilités n'ont aucune valeur médicale.
* Nombre limité de maladies (49) et patients simulés : les scores sont plus élevés que sur de vrais dossiers.
* Embeddings par hachage (hors ligne), pas un modèle sémantique : le gain de la recherche vectorielle est sous-estimé.
* Jeu de test de 458 cas : l'incertitude est de l'ordre de ±4 points sur le Top-1.
* La liste des signes graves (urgence) est provisoire et à valider (DV-11).
* Les deux références (naïve Bayes complète et classifieur supervisé) posent systématiquement le maximum de 8 questions, probablement parce que leur confiance, non calibrée, n'atteint pas le seuil d'arrêt (cause non vérifiée). La comparaison du nombre de questions avec la méthode retenue est donc à lire avec prudence.

## 7\. Conclusion

* Recherche : l'hybride est équivalent à BM25 seul (écart non significatif) et meilleur que la recherche vectorielle seule.
* Diagnostic : la calibration réduit l'erreur de calibration sur le test (0.038 contre 0.071).
* Référence supervisée : 92.6 % en Top-1 contre 88.0 % pour la méthode retenue calibrée.
* Méthode retenue contre naïve Bayes complète : Top-1 88.0 % contre 85.2 % (écart de +2.8 point(s), dans la limite de l'incertitude d'environ ±3.0 point(s)).
* La méthode retenue est conservée seulement si elle apporte un avantage mesuré ou si l'explicabilité justifie son coût (guide, section 10) : lire ces chiffres avec le professeur.

