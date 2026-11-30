"""Démo Streamlit : formulaire patient à cocher, RAG hybride, questions adaptatives et contrôle d'urgence.

Lancer :  streamlit run demo/app.py   (après  python demo/prepare_data.py ...)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import NBModel  # noqa: E402
from rag import CaseRAG  # noqa: E402
from urgence import EMERGENCY_MESSAGE, EMERGENCY_NUMBERS, RED_FLAGS, severe_in_text  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
CONFIDENCE, MIN_QUESTIONS, MAX_QUESTIONS = 0.75, 2, 8
MAX_OPTIONS = 60   # nombre de symptômes proposés dans le formulaire (les plus fréquents)

st.set_page_config(page_title="Démo : diagnostic différentiel", layout="wide")
st.title("Diagnostic différentiel à partir de conversations médecin-patient")
st.warning("Démonstration pédagogique sur des données de type DDXPlus. "
           "Les résultats sont des hypothèses estimées : ils ne remplacent pas un avis médical.")

if not (OUT / "model.json").exists():
    st.error("Les fichiers du modèle sont absents. Lance d'abord : "
             "`python demo/prepare_data.py --input <ton fichier>`")
    st.stop()


@st.cache_resource
def load_model():
    return NBModel.from_dict(json.loads((OUT / "model.json").read_text(encoding="utf-8")))


@st.cache_data
def load_report():
    return json.loads((OUT / "report.json").read_text(encoding="utf-8"))


@st.cache_data
def load_cases():
    df = pd.read_csv(OUT / "cases.csv", index_col="id")
    df["evidence"] = df["evidence"].apply(json.loads)
    return df


@st.cache_resource
def load_rag():
    return CaseRAG(load_model(), load_cases())


model, report, cases, rag = load_model(), load_report(), load_cases(), load_rag()
question_text = {q["id"]: q["text"] for q in model.questions}
symptom_ids = [q["id"] for q in sorted(model.questions, key=lambda q: -q["count"])[:MAX_OPTIONS]]
sub = report["sous_echantillon"]

if "stage" not in st.session_state:
    st.session_state.stage = "form"


def probability_chart(probs):
    """Barres horizontales triées : la maladie la plus probable est en haut."""
    chart = pd.DataFrame(model.top(probs, len(model.diseases)), columns=["Maladie", "Probabilite"])
    chart["Probabilite"] = 100 * chart["Probabilite"]
    try:
        st.bar_chart(chart, x="Maladie", y="Probabilite", horizontal=True, sort="-Probabilite")
    except TypeError:  # anciennes versions de Streamlit
        st.bar_chart(chart.set_index("Maladie")["Probabilite"])


def restart():
    st.session_state.stage = "form"


def start():
    """Validation du formulaire : urgence immédiate, sinon recherche hybride puis questions."""
    flagged = [RED_FLAGS[i] for i in range(len(RED_FLAGS)) if st.session_state.get("flag%d" % i)]
    selected = list(st.session_state.get("symptoms", []))
    if flagged:
        st.session_state.update(stage="emergency", reasons=flagged)
        st.rerun()
    if not selected:
        st.warning("Choisis au moins un symptôme dans la liste.")
        return
    result = rag.retrieve(selected)
    base = result["base"] if result else model.prior
    st.session_state.update(stage="questions", selected=selected, rag=result, base=base,
                            evidence={}, asked=[], history=[])
    st.rerun()


tab_patient, tab_data = st.tabs(["1. Formulaire patient", "2. Données et nettoyage"])

# ------------------------------------------------------------------ 1. formulaire patient
with tab_patient:
    stage = st.session_state.stage

    if stage == "form":
        st.write("Réponds en **cochant** : il n'y a rien à écrire.")
        with st.form("intake"):
            st.subheader("1. Signes d'urgence")
            st.caption("Coche si l'un de ces signes te concerne maintenant.")
            for i, label in enumerate(RED_FLAGS):
                st.checkbox(label, key="flag%d" % i)
            st.subheader("2. Symptômes et antécédents")
            st.caption("Choisis dans la liste ce qui te concerne (tu peux taper un mot pour chercher).")
            st.multiselect("Symptômes et antécédents", options=symptom_ids, key="symptoms",
                           format_func=lambda q: question_text[q], label_visibility="collapsed")
            submitted = st.form_submit_button("Analyser")
        if submitted:
            start()

    elif stage == "emergency":
        st.error("## URGENCE\n\n" + EMERGENCY_MESSAGE + "\n\n**" + EMERGENCY_NUMBERS + "**")
        st.write("Signe concerné :")
        for reason in st.session_state.get("reasons", []):
            st.write("- " + reason)
        st.caption("Aucune analyse n'est faite dans ce cas : seule une prise en charge médicale compte.")
        st.button("Recommencer", on_click=restart)

    else:
        selected = st.session_state.selected
        evidence, asked = st.session_state.evidence, st.session_state.asked
        probs = model.posterior(evidence, st.session_state.base)
        best = model.next_question(probs, asked + selected)
        done = ((len(asked) >= MIN_QUESTIONS and probs.max() >= CONFIDENCE)
                or len(asked) >= MAX_QUESTIONS or best is None)

        def answer(value):
            qid = st.session_state.current
            st.session_state.asked.append(qid)
            label = {1: "Oui", 0: "Non", None: "Je ne sais pas"}[value]
            st.session_state.history.append({"Question": question_text[qid], "Réponse": label})
            if value is not None:
                st.session_state.evidence[qid] = value
            if value == 1 and severe_in_text(question_text[qid]):
                st.session_state.update(stage="emergency", reasons=[question_text[qid]])

        st.write("**Symptômes indiqués :** " + " · ".join(question_text[q].rstrip(" ?") for q in selected))
        left, right = st.columns([1, 1])
        with left:
            st.write("Questions posées : **%d**" % len(asked))
            if not done:
                st.session_state.current = best[0]
                st.subheader(question_text[best[0]])
                st.caption("Gain d'information de cette question : %.2f bit" % best[1])
                with st.expander("Pourquoi cette question ?"):
                    st.write("Le système compare toutes les questions pas encore posées et choisit celle qui "
                             "réduit le plus l'incertitude entre les maladies encore possibles (gain le plus élevé).")
                    gains = model.gains(probs)
                    ranked = sorted(((question_text[q["id"]], round(float(g), 3))
                                     for q, g in zip(model.questions, gains)
                                     if q["id"] not in asked and q["id"] not in selected),
                                    key=lambda item: -item[1])[:5]
                    st.dataframe(pd.DataFrame(ranked, columns=["Question", "Gain (bits)"]))
                c = st.columns(4)
                c[0].button("Oui", on_click=answer, args=(1,))
                c[1].button("Non", on_click=answer, args=(0,))
                c[2].button("Je ne sais pas", on_click=answer, args=(None,))
                c[3].button("Recommencer", on_click=restart)
            else:
                top_name, top_p = model.top(probs, 1)[0]
                st.success("Hypothèse en tête : **%s** (%.0f %%)" % (top_name, 100 * top_p))
                st.button("Recommencer", on_click=restart)
            if st.session_state.history:
                st.caption("Réponses données")
                st.dataframe(pd.DataFrame(st.session_state.history))
        with right:
            st.caption("Probabilité de chaque maladie (%)")
            probability_chart(probs)

        with st.expander("Comment le RAG hybride a trouvé les maladies de départ"):
            result = st.session_state.rag
            if result is None:
                st.write("Aucun cas proche trouvé : le système part de la fréquence de chaque maladie.")
            else:
                st.write("**Requête** construite avec tes choix : `%s`" % result["query"])
                st.write("Deux recherches tournent en parallèle sur les cas du jeu d'entraînement : "
                         "**BM25** (mots exacts) et la **recherche vectorielle** (formulations proches). "
                         "Leurs classements sont fusionnés par **RRF**, puis les %d meilleurs cas sont regroupés "
                         "par maladie. Voici les 10 premiers :" % result["n_hits"])
                st.dataframe(pd.DataFrame(result["hits"]))
                st.caption("Probabilités de départ obtenues à partir de ces cas, avant toute question")
                probability_chart(result["presel"])

# ------------------------------------------------------------------ 2. données
with tab_data:
    c = st.columns(4)
    c[0].metric("Lignes lues", report["lignes_lues"])
    c[1].metric("Conversations gardées", report["conversations_gardees"])
    kept = report["reponses_oui_non_gardees"] / max(1, report["reponses_totales"])
    c[2].metric("Réponses oui/non gardées", "%.0f %%" % (100 * kept))
    c[3].metric("Cas du sous-échantillon", sub["cas"])

    st.subheader("Étapes de nettoyage")
    steps = pd.DataFrame({
        "Étape": ["Lignes lues", "Après suppression des lignes vides", "Après suppression des doublons",
                  "Après suppression des conversations illisibles", "Conversations gardées"],
        "Lignes": [report["lignes_lues"], report["apres_suppression_des_vides"],
                   report["apres_suppression_des_doublons"],
                   report["apres_suppression_des_conversations_illisibles"],
                   report["conversations_gardees"]],
    })
    st.table(steps.set_index("Étape"))
    st.caption("Chaque conversation est découpée en couples (question du médecin, réponse du patient). "
               "Seules les réponses Oui/Non sont gardées par ce modèle simple ; les autres sont comptées puis ignorées.")

    st.subheader("Sous-échantillon utilisé (%d maladies les plus fréquentes)" % len(sub["maladies"]))
    st.bar_chart(pd.Series(sub["par_maladie"], name="cas"))
    st.write("Séparation fixe : entraînement %d · validation %d · test %d. "
             "Les statistiques sont calculées sur l'entraînement seulement." % (
                 sub["separation"]["train"], sub["separation"]["validation"], sub["separation"]["test"]))

    st.subheader("Exemple d'une conversation nettoyée")
    case_id = st.selectbox("Numéro de cas", list(cases.index[:200]), key="example_case")
    row = cases.loc[case_id]
    st.write("**Maladie :** %s" % row["maladie"])
    with st.expander("Texte brut"):
        st.text(row["conversation"])
    st.dataframe(pd.DataFrame(
        [{"Question": question_text[q], "Réponse": "Oui" if v == 1 else "Non"}
         for q, v in row["evidence"].items()]))