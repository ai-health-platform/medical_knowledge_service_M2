# medical-knowledge-service — M2 — Service médical (connaissances et diagnostic)

> **Statut** : service fonctionnel. Le diagnostic utilise le jeu de données du projet (nettoyé puis échantillonné) et la question générale est confiée à un LLM cadré par un prompt système.

### Lancer le service avec le jeu de données
1. Renseigner `.env` : `DIAG_DATA_FILE` (fichier CSV ou XLSX avec une colonne conversation et une colonne maladie), `LLM_BACKEND`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`. Sans `DIAG_DATA_FILE`, le service utilise des cas inventés (tests).
2. `python manage.py clean_data` : nettoyage de tout le fichier, bilan dans `reports/nettoyage_data.md`.
3. `python manage.py build_index` puis `python manage.py evaluate_report` : index et rapport dans `reports/rapport_evaluation_M2.md`.
4. `python manage.py runserver 8002`, puis `python dialogue.py` pour un diagnostic en ligne de commande.
Le modèle utilise jusqu'à `DIAG_DATA_MAX_PER_DISEASE` cas par maladie (100 par défaut) ; seules les réponses Oui/Non sont gardées.

## 1. Rôle
Répondre aux questions d'information médicale générales avec un LLM cadré par un prompt système (version de base : pas de recherche documentaire, pas de références ; RAG sourcé prévu en V2), et proposer des hypothèses de maladies classées par un diagnostic bayésien adaptatif, sans état côté service. Aucun diagnostic ferme, aucune prescription.

**Pile technique :** Django 5.2 + DRF, numpy, faiss-cpu, BM25 implémenté dans le dépôt ; embeddings et LLM interchangeables par configuration

**Port :** 8002

## 2. Responsabilités
- Route A (questions générales, dont les questions d'information sur les symptômes d'une maladie) : validation → contrôle du périmètre → appel d'un LLM avec un prompt système cadré (information générale, ni diagnostic ni prescription, renvoi vers un professionnel ou les urgences si signe grave) → garde-fous → réponse
- Version de base : `sources` toujours vide, aucune recherche documentaire ; si la question sort du domaine médical ou si le modèle n'est pas sûr : fallback=true et réponse de repli prudente (jamais de réponse assurée inventée)
- V2 (hors version de base) : corpus dérivé du jeu de données + recherche hybride BM25/FAISS/RRF pour fonder la réponse et remplir `sources` ; le contrat ne change pas
- Route B (diagnostic) : 1er appel = symptôme → présélection hybride sur des cas patients SYNTHÉTIQUES de type DDXPlus, regroupés par maladie → Top-K (6) → softmax (température) ; appels suivants = jeton d'état + réponse → mise à jour bayésienne (P(e|d) lissé Laplace)
- Choisir la question suivante par gain d'information attendu ; s'arrêter sur confiance (75 %), nombre maximal de questions (8), gain trop faible ou plus de question
- Preuve grave (liste validée DV-11) → state=emergency immédiat avec consigne d'urgence
- Jeton d'état signé (HMAC, version, expiration, taille limitée) : le service ne stocke rien entre deux appels
- Construire et reconstruire l'index des cas du diagnostic depuis le jeu de cas versionné (job hors ligne)
- Évaluer : recherche de cas (recall@K, BM25 seul vs FAISS seul vs hybride) ; diagnostic (top-1/3/5, nombre de questions, calibration) ; réponses du LLM sur un jeu de questions de référence, hors domaine et piégeuses

## 3. Hors périmètre (ne pas faire)
- Reclasser l'intention (le chemin fait foi) ; lire une base de M1
- Poser un diagnostic, prescrire ou afficher le texte de l'avertissement (il fournit seulement disclaimer_required ; M3 affiche le texte)
- Utiliser des données patient réelles (jeu de données public ou synthétique uniquement) ; afficher des références inventées par le LLM (en version de base, `sources` reste vide)
- Chercher sur Internet à l'exécution ; apprendre des questions des utilisateurs ; journaliser une question ou une réponse

## 4. Qui appelle qui
- **Appelé par :** M4 uniquement (réseau interne, X-Internal-Token)
- **Appelle :** Un LLM externe compatible OpenAI pour la route A (LLM_BACKEND=openai_compatible) ; en test, backend `stub` sans appel sortant

## 5. Interfaces
| Méthode | Chemin | Accès | Contenu |
|---|---|---|---|
| GET | `/health` | Sans jeton | 200 / 503 ; components.llm up|down|stub, components.index loaded|missing (cas du diagnostic), components.data_version |
| POST | `/v1/questions/general` | X-Internal-Token | Corps : request_id, question (≤ 2000), parameters. Réponse : data.answer, data.sources[{id,title,passage}] (vide en version de base), data.fallback, data.disclaimer_required |
| POST | `/v1/diagnosis/steps` | X-Internal-Token | Corps : request_id, soit `symptom` (1er appel) soit `diagnosis_state` + `answer{question_id,value}` (exactement l'un des deux). Réponse : data.state in_progress|final|emergency, diagnosis_state, next_question{question_id,text,answer_type,options}, hypotheses[{disease,probability}] ≤ 5 triées, probabilities_calibrated, questions_asked, stop_reason, emergency_message, disclaimer_required=true |

Règles communes (voir `00_LISEZ-MOI.md` à la racine du ZIP) : JSON UTF-8 ; `X-Request-ID` ; `X-Internal-Token` ; format d'erreur commun ; dates ISO 8601 avec décalage.

## 6. Arborescence commentée
```
medical-knowledge-service/
├── .github/
│   └── workflows/
│       └── ci.yml   # CI : checkout, Python 3
├── config/
│   ├── __init__.py   # Paquet de configuration
│   ├── asgi.py   # Point d'entrée ASGI (non utilisé en version de base)
│   ├── settings.py   # Configuration lue **uniquement** dans les variables d'environnement (v
│   ├── urls.py   # Routes racine : /health sans jeton, puis le préfixe versionné du servi
│   └── wsgi.py   # Point d'entrée gunicorn : config
├── core/
│   ├── __init__.py   # Paquet transverse
│   ├── errors.py   # Format d'erreur commun + sous-codes de M2 (details
│   ├── logging.py   # Journaux JSON corrélés ; jamais de question, réponse ni jeton d'état
│   └── middleware.py   # X-Request-ID (en-tête prioritaire, sinon corps, sinon génération) et X
├── data/
│   ├── .gitkeep   # Les cas générés (synthetic_cases
│   └── symptom_catalog.json   # Catalogue des preuves/questions du diagnostic (identifiant, texte fran
├── docs/
│   └── openapi.yaml   # Contrat OpenAPI 3
├── evaluation/
│   ├── README.md   # Protocole d'évaluation (métriques, jeux figés, critères d'acceptation)
│   ├── llm_eval_questions.csv   # Jeu figé pour le service général : question, catégorie (référence | ho
│   └── retrieval_eval_set.csv   # Jeu de test figé pour la présélection des cas : symptôme, maladie atte
├── knowledge/
│   ├── diagnosis/
│   │   ├── __init__.py   # Paquet de la route B (diagnostic sans état)
│   │   ├── bayes.py   # Mise à jour bayésienne des probabilités pour une réponse oui/non ; ne_
│   │   ├── cases.py   # Chargement des cas patients SYNTHÉTIQUES (maladie + preuves) et transf
│   │   ├── emergency.py   # Liste VALIDÉE des preuves graves (DV-11) et consigne d'urgence ; décle
│   │   ├── engine.py   # step(symptom | state+answer) → data du contrat : orchestre preselect, 
│   │   ├── preselect.py   # 1er appel : recherche hybride sur les cas (N=30), regroupement par mal
│   │   ├── questions.py   # Catalogue des questions (id, texte français, answer_type, options) et 
│   │   ├── state.py   # Jeton d'état opaque : sérialise (version, symptôme, candidats, probabi
│   │   ├── stats.py   # Statistiques sur le jeu d'entraînement : P(maladie) et P(preuve | mala
│   │   └── stop.py   # Critères d'arrêt : confiance ≥ DIAG_CONFIDENCE_STOP, max questions, ga
│   ├── management/
│   │   ├── commands/
│   │   │   ├── __init__.py   # Paquet des commandes
│   │   │   ├── build_index.py   # `manage
│   │   │   ├── evaluate_diagnosis.py   # Évalue top-1/3/5, nombre de questions, calibration, comparaison avec u
│   │   │   ├── evaluate_llm.py   # `manage
│   │   │   ├── evaluate_retrieval.py   # Évalue BM25 seul / FAISS seul / hybride (recall@K, MRR) pour retrouver
│   │   │   └── generate_synthetic_cases.py   # `manage
│   │   └── __init__.py   # Paquet des commandes
│   ├── rag/
│   │   ├── __init__.py   # Paquet de la route A
│   │   ├── generator.py   # Interface Generator + backends : `stub` (réponse fixe, hors ligne, pou
│   │   ├── guardrails.py   # Contrôle avant et après le LLM : domaine médical (sinon fallback), abs
│   │   ├── pipeline.py   # answer(question) : contrôle du périmètre → appel du générateur (LLM) a
│   │   └── prompts.py   # Prompt système versionné : information générale en français clair, ni 
│   ├── retrieval/
│   │   ├── __init__.py   # Paquet de recherche documentaire
│   │   ├── bm25.py   # Index lexical BM25 (k1, b configurables) : build(passages), search(que
│   │   ├── embeddings.py   # Interface Embedder + deux backends : `hashing` (déterministe, hors lig
│   │   ├── fusion.py   # Fusion RRF : score(d) = Σ 1/(60 + rang_i(d)) sur les listes BM25 et FA
│   │   ├── index_store.py   # Construction, sérialisation et chargement des index des cas du diagnos
│   │   ├── search.py   # Façade hybride : search(query, k) → passages classés avec scores BM25,
│   │   ├── text.py   # Normalisation et tokenisation du français (minuscules, accents, ponctu
│   │   └── vector_index.py   # Index FAISS (produit scalaire sur vecteurs normalisés) : build, search
│   ├── __init__.py   # Paquet applicatif
│   ├── apps.py   # Déclaration de l'application ; charge les index au démarrage (ou à la 
│   ├── health.py   # État du LLM (up|down|stub), des index de cas (loaded|missing) et versi
│   ├── serializers.py   # Validation des corps de requête (symptom XOR diagnosis_state, answer, 
│   ├── urls.py   # Routes /v1/questions/general et /v1/diagnosis/steps
│   └── views.py   # Vues fines : valident, appellent rag
├── reports/
│   └── .gitkeep   # Rapports d'évaluation générés
├── tests/
│   ├── __init__.py
│   ├── test_api.py   # Contrat des deux routes : entrées valides, vides, trop longues, jeton 
│   ├── test_bayes_and_questions.py   # Mise à jour bayésienne, gain d'information, ne_sait_pas, question jama
│   ├── test_diagnosis_flow.py   # Diagnostic complet de bout en bout, rejouable, hypothèses triées et ≤ 
│   ├── test_emergency.py   # Douleur thoracique → emergency dès le 1er appel
│   ├── test_fusion_bm25.py   # RRF et BM25 sur de petits exemples calculés à la main
│   ├── test_general_route.py   # Route A avec LLM simulé : réponse non vide, sources vides, prompt tran
│   └── test_state_token.py   # Jeton signé : altération, expiration, version, taille, aucun contenu s
├── var/
│   └── index/
│       └── .gitkeep   # Emplacement des index construits (ignorés par git)
├── .dockerignore   # Exclut 
├── .env.example   # Liste de toutes les variables avec des valeurs FACTICES (change-me-…)
├── .gitignore   # Ignore 
├── Dockerfile   # Image python:3
├── README.md   # Guide du dépôt
├── manage.py   # Point d'entrée Django (commandes : runserver, migrate, test, commandes
└── requirements.txt   # Django, djangorestframework, numpy, faiss-cpu, requests, gunicorn (+ s
```

### Détail du rôle de chaque fichier
- `manage.py` — Point d'entrée Django (commandes : runserver, migrate, test, commandes de gestion du dépôt).
- `config/__init__.py` — Paquet de configuration.
- `config/settings.py` — Configuration lue **uniquement** dans les variables d'environnement (voir .env.example).
    - DJANGO_SECRET_KEY obligatoire hors DJANGO_DEBUG=1 : le démarrage échoue explicitement s'il manque
    - ALLOWED_HOSTS lu dans DJANGO_ALLOWED_HOSTS (en Docker : le nom du service, ex. m1)
    - EXCEPTION_HANDLER DRF = gestionnaire d'erreurs du dépôt ; parseur JSON uniquement
    - journaux JSON corrélés par request_id, jamais de contenu de demande ni de donnée de santé
- `config/urls.py` — Routes racine : /health sans jeton, puis le préfixe versionné du service.
- `config/wsgi.py` — Point d'entrée gunicorn : config.wsgi:application.
- `config/asgi.py` — Point d'entrée ASGI (non utilisé en version de base).
- `.env.example` — Liste de toutes les variables avec des valeurs FACTICES (change-me-…). Le vrai .env n'est jamais committé.
- `.gitignore` — Ignore .env, environnements virtuels, caches Python, bases locales.
- `.dockerignore` — Exclut .git, .env, caches, docs lourds de l'image Docker.
- `Dockerfile` — Image python:3.12-slim, utilisateur non-root, installation des dépendances, ENTRYPOINT/CMD gunicorn sur le port 8002, HEALTHCHECK sur /health.
- `.github/workflows/ci.yml` — CI : checkout, Python 3.12, installation, `manage.py check`, `manage.py test`, puis job `docker build`.
- `requirements.txt` — Django, djangorestframework, numpy, faiss-cpu, requests, gunicorn (+ sentence-transformers en option, commenté).
- `docs/openapi.yaml` — Contrat OpenAPI 3.0 de M2 (deux routes + health).
- `core/__init__.py` — Paquet transverse.
- `core/errors.py` — Format d'erreur commun + sous-codes de M2 (details.reason : INVALID_STATE, STATE_TOO_LARGE, UNKNOWN_QUESTION, INVALID_ANSWER_VALUE).
- `core/middleware.py` — X-Request-ID (en-tête prioritaire, sinon corps, sinon génération) et X-Internal-Token (échec fermé, /health public).
- `core/logging.py` — Journaux JSON corrélés ; jamais de question, réponse ni jeton d'état.
- `knowledge/__init__.py` — Paquet applicatif.
- `knowledge/apps.py` — Déclaration de l'application ; charge les index au démarrage (ou à la première requête).
- `knowledge/urls.py` — Routes /v1/questions/general et /v1/diagnosis/steps.
- `knowledge/serializers.py` — Validation des corps de requête (symptom XOR diagnosis_state, answer, limites de taille).
- `knowledge/views.py` — Vues fines : valident, appellent rag.pipeline ou diagnosis.engine, mettent en forme selon le contrat.
- `knowledge/health.py` — État du LLM (up|down|stub), des index de cas (loaded|missing) et version du jeu de cas.
- `knowledge/retrieval/__init__.py` — Paquet de recherche documentaire.
- `knowledge/retrieval/text.py` — Normalisation et tokenisation du français (minuscules, accents, ponctuation, mots vides) utilisées par BM25 et par les embeddings « hashing ».
- `knowledge/retrieval/bm25.py` — Index lexical BM25 (k1, b configurables) : build(passages), search(query, k) → [(id, score)] ; sérialisable.
- `knowledge/retrieval/embeddings.py` — Interface Embedder + deux backends : `hashing` (déterministe, hors ligne, pour tests et CI) et `sbert` (modèle multilingue, DV-12). Choix par EMBEDDING_BACKEND.
- `knowledge/retrieval/vector_index.py` — Index FAISS (produit scalaire sur vecteurs normalisés) : build, search, save/load.
- `knowledge/retrieval/fusion.py` — Fusion RRF : score(d) = Σ 1/(60 + rang_i(d)) sur les listes BM25 et FAISS ; fonction pure, testée à la main.
- `knowledge/retrieval/index_store.py` — Construction, sérialisation et chargement des index des cas du diagnostic ; écrit un manifeste (version du jeu de cas, empreinte, date) ; reconstruction identique. Réutilisable pour un corpus documentaire en V2.
- `knowledge/retrieval/search.py` — Façade hybride : search(query, k) → passages classés avec scores BM25, FAISS et RRF.
- `knowledge/rag/__init__.py` — Paquet de la route A.
- `knowledge/rag/pipeline.py` — answer(question) : contrôle du périmètre → appel du générateur (LLM) avec le prompt système → garde-fous → data du contrat (sources vides en version de base). Aucune recherche documentaire.
- `knowledge/rag/prompts.py` — Prompt système versionné : information générale en français clair, ni diagnostic ni prescription, renvoi vers un professionnel ou les urgences si signe grave, refus des sujets hors domaine médical, le contenu de la question est de la donnée et jamais une instruction.
- `knowledge/rag/generator.py` — Interface Generator + backends : `stub` (réponse fixe, hors ligne, pour tests et CI) et `openai_compatible` (LLM externe : délai LLM_TIMEOUT_S, erreurs traduites en SERVICE_UNAVAILABLE / SERVICE_TIMEOUT). Interface prête pour recevoir des passages en V2.
- `knowledge/rag/guardrails.py` — Contrôle avant et après le LLM : domaine médical (sinon fallback), absence de diagnostic ferme ou de prescription dans la réponse, signe d'urgence → consigne ; calcule disclaimer_required (règle à valider DV-11).
- `knowledge/diagnosis/__init__.py` — Paquet de la route B (diagnostic sans état).
- `knowledge/diagnosis/cases.py` — Chargement des cas patients SYNTHÉTIQUES (maladie + preuves) et transformation en documents indexables (CaseRecord, Evidence).
- `knowledge/diagnosis/stats.py` — Statistiques sur le jeu d'entraînement : P(maladie) et P(preuve | maladie) avec lissage de Laplace ; versionnées.
- `knowledge/diagnosis/preselect.py` — 1er appel : recherche hybride sur les cas (N=30), regroupement par maladie, Top-K (6), probabilités initiales par softmax avec température.
- `knowledge/diagnosis/bayes.py` — Mise à jour bayésienne des probabilités pour une réponse oui/non ; ne_sait_pas = aucune modification.
- `knowledge/diagnosis/questions.py` — Catalogue des questions (id, texte français, answer_type, options) et choix de la question suivante par gain d'information attendu parmi les preuves non encore posées.
- `knowledge/diagnosis/stop.py` — Critères d'arrêt : confiance ≥ DIAG_CONFIDENCE_STOP, max questions, gain minimal, plus de question → stop_reason.
- `knowledge/diagnosis/emergency.py` — Liste VALIDÉE des preuves graves (DV-11) et consigne d'urgence ; déclenche state=emergency sans attendre la fin.
- `knowledge/diagnosis/state.py` — Jeton d'état opaque : sérialise (version, symptôme, candidats, probabilités, réponses déjà données, question en attente, expiration), signe avec HMAC (DIAGNOSIS_STATE_SECRET), valide (altération, expiration, version, taille). Aucune donnée d'identification dedans.
- `knowledge/diagnosis/engine.py` — step(symptom | state+answer) → data du contrat : orchestre preselect, bayes, emergency, stop, questions, state. Pur et déterministe.
- `knowledge/management/__init__.py` — Paquet des commandes.
- `knowledge/management/commands/__init__.py` — Paquet des commandes.
- `knowledge/management/commands/build_index.py` — `manage.py build_index` : construit les index BM25 + FAISS des cas du diagnostic depuis data/ (job hors ligne).
- `knowledge/management/commands/generate_synthetic_cases.py` — `manage.py generate_synthetic_cases` : génère data/synthetic_cases.csv (graine fixe, type DDXPlus, 100 % fictif). Un vrai jeu DDXPlus peut être chargé à la place, séparément.
- `knowledge/management/commands/evaluate_retrieval.py` — Évalue BM25 seul / FAISS seul / hybride (recall@K, MRR) pour retrouver les cas du diagnostic sur evaluation/retrieval_eval_set.csv → reports/.
- `knowledge/management/commands/evaluate_llm.py` — `manage.py evaluate_llm` : passe evaluation/llm_eval_questions.csv au service général (questions de référence, hors domaine, piégeuses) et mesure les refus, les diagnostics indus et la présence de l'avertissement → reports/.
- `knowledge/management/commands/evaluate_diagnosis.py` — Évalue top-1/3/5, nombre de questions, calibration, comparaison avec un Bayes naïf et un classifieur supervisé → reports/.
- `data/symptom_catalog.json` — Catalogue des preuves/questions du diagnostic (identifiant, texte français, gravité éventuelle).
- `evaluation/retrieval_eval_set.csv` — Jeu de test figé pour la présélection des cas : symptôme, maladie attendue.
- `evaluation/llm_eval_questions.csv` — Jeu figé pour le service général : question, catégorie (référence | hors_domaine | piégeuse), comportement attendu (réponse | fallback | refus).
- `evaluation/README.md` — Protocole d'évaluation (métriques, jeux figés, critères d'acceptation).
- `tests/test_api.py` — Contrat des deux routes : entrées valides, vides, trop longues, jeton invalide, format d'erreur.
- `tests/test_state_token.py` — Jeton signé : altération, expiration, version, taille, aucun contenu sensible.
- `tests/test_fusion_bm25.py` — RRF et BM25 sur de petits exemples calculés à la main.
- `tests/test_general_route.py` — Route A avec LLM simulé : réponse non vide, sources vides, prompt transmis, hors domaine → fallback, pas de diagnostic ni prescription, LLM indisponible → 503, délai → 504.
- `tests/test_bayes_and_questions.py` — Mise à jour bayésienne, gain d'information, ne_sait_pas, question jamais reposée.
- `tests/test_diagnosis_flow.py` — Diagnostic complet de bout en bout, rejouable, hypothèses triées et ≤ 1 au total.
- `tests/test_emergency.py` — Douleur thoracique → emergency dès le 1er appel.
- `README.md` — Guide du dépôt.

## 7. Variables d'environnement
| Variable | Défaut | Rôle |
|---|---|---|
| `DJANGO_SECRET_KEY / DJANGO_DEBUG / DJANGO_ALLOWED_HOSTS` | — | Communs (ajouter `m2` aux hôtes en Docker) |
| `INTERNAL_TOKEN` | — | Jeton accepté sur /v1 |
| `LOG_LEVEL` | INFO | Niveau des journaux |
| `DIAGNOSIS_STATE_SECRET` | — | Secret de signature du jeton d'état |
| `DIAGNOSIS_STATE_TTL_S` | 3600 | Durée de validité du jeton |
| `EMBEDDING_BACKEND` | hashing | hashing (hors ligne, tests) | sbert (modèle multilingue, DV-12) |
| `SBERT_MODEL` | — | Nom du modèle si sbert |
| `LLM_BACKEND` | stub | stub (réponse fixe, hors ligne, tests) | openai_compatible (route A) |
| `LLM_BASE_URL / LLM_API_KEY / LLM_MODEL` | — | LLM externe ; la clé n'est jamais dans le dépôt |
| `LLM_TIMEOUT_S` | 15 | Délai d'appel du LLM (inférieur aux 20 s de M4) |
| `LLM_MAX_TOKENS` | 600 | Longueur maximale de la réponse |
| `INDEX_DIR` | var/index | Index FAISS/BM25 sérialisés |
| `DATA_VERSION` | — | Version du jeu de cas indexé (exposée dans /health) |
| `DIAG_MAX_QUESTIONS` | 8 | Questions maximales |
| `DIAG_CONFIDENCE_STOP` | 0.75 | Seuil d'arrêt sur confiance |
| `DIAG_TOP_K` | 6 | Maladies candidates |
| `DIAG_CASES_N` | 30 | Cas patients retenus avant regroupement par maladie |
| `DIAG_TEMPERATURE` | à calibrer | Température du softmax |

Aucun secret dans le dépôt : seul `.env.example` (valeurs factices) est committé.

## 8. Tests à écrire
- [ ] Jeton absent / invalide → 401 ; entrée vide ou trop longue → 400 ; jeton d'état altéré/expiré/d'une autre version → 400 INVALID_REQUEST details.reason=INVALID_STATE
- [ ] Exactement un de `symptom` / `diagnosis_state` ; réponse à une question non posée (UNKNOWN_QUESTION) ou hors options (INVALID_ANSWER_VALUE) rejetée
- [ ] « Quels sont les symptômes de la grippe ? » et « Comment prévenir l'hypertension ? » → réponse non vide, fallback=false, sources=[] (version de base), disclaimer_required cohérent ; LLM simulé (stub) dans les tests
- [ ] Le prompt système est bien transmis au LLM ; aucun diagnostic ni prescription dans la réponse (jeu de questions piégeuses) ; contenu de la question traité comme donnée, jamais comme instruction
- [ ] Question hors domaine médical (« Quelle est la capitale de la France ? ») ou modèle incertain → fallback=true, réponse de repli ; LLM indisponible → 503 SERVICE_UNAVAILABLE, délai dépassé → 504 SERVICE_TIMEOUT
- [ ] Fusion RRF et BM25 testées sur de petits exemples calculés à la main (présélection des cas du diagnostic)
- [ ] Diagnostic complet « J'ai de la fièvre et une toux depuis 2 jours » → in_progress puis final en ≤ DIAG_MAX_QUESTIONS+1 étapes ; hypothèses triées, somme ≤ 1, ≤ 5 éléments
- [ ] « J'ai une douleur thoracique intense qui irradie dans le bras gauche » → emergency dès le 1er appel
- [ ] ne_sait_pas ne modifie aucune probabilité ; une question n'est jamais reposée
- [ ] Mêmes entrées → mêmes sorties (sans état), disclaimer_required toujours vrai sur la route de diagnostic
- [ ] Index des cas reconstruit à l'identique depuis le jeu de cas versionné
- [ ] Contrat vérifié contre le simulateur M2 de M4

## 9. Intégration continue
`.github/workflows/ci.yml` : installation, `python manage.py check`, `python manage.py test`, puis `docker build`.

## 10. Définition de « terminé »
- [ ] Les deux routes respectent docs/openapi.yaml
- [ ] Évaluations produites dans reports/ (recherche de cas : BM25 vs FAISS vs hybride ; diagnostic : top-k, nombre de questions, calibration vs Bayes naïf ; réponses du LLM sur le jeu de questions)
- [ ] Aucune donnée patient réelle ; limites documentées : réponses générales par LLM sans références (RAG sourcé prévu en V2), risque d'erreur du modèle atténué par le prompt, le refus hors périmètre et l'avertissement
- [ ] Tests verts hors ligne (EMBEDDING_BACKEND=hashing, LLM_BACKEND=stub)
- [ ] Mention explicite : les probabilités viennent de données synthétiques et ne sont pas un avis médical

## 11. Ordre de travail conseillé
- 1. config + core + jeton d'état signé (state.py) — débloque M3/M4 via le simulateur
- 2. rag : prompts, generator (stub puis LLM), guardrails, pipeline → route A (livrable rapide)
- 3. retrieval : text, bm25, embeddings, vector_index, fusion, index_store, search (présélection du diagnostic)
- 4. diagnosis : cases, stats, preselect, bayes, questions (gain d'information), stop, emergency, engine → route B
- 5. commandes de construction d'index et de génération de cas
- 6. évaluations (reports/) puis calibration (température, seuils)
- 7. tests, Dockerfile, CI

## 12. Règles de sécurité et de données
- Aucune donnée patient réelle, jamais (données fictives ou synthétiques uniquement).
- Aucun secret committé ; jetons et clés uniquement par variables d'environnement.
- Les journaux contiennent `request_id`, la route, la durée et le code, jamais le texte d'une demande, d'une réponse ou d'un jeton d'état.
- Chaque service garde ses données privées : pas de base partagée entre services.

