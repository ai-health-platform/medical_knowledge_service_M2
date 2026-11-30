"""Nettoyage, sous-échantillon, séparation, entraînement et évaluation.

Usage :
    python demo/prepare_data.py --input demo/data/raw.xlsx --top-diseases 10 --max-per-disease 300
Sorties dans demo/output/ : model.json, report.json, cases.csv
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from engine import NBModel, answer_value, is_unknown, norm, parse_conversation, run_adaptive

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


# ------------------------------------------------------------------ 1. lecture
def read_table(path, rows=None, skip=0):
    """Lit seulement `rows` lignes (à partir de la ligne `skip`) : le fichier complet n'est jamais chargé."""
    path = Path(path)
    skiprows = range(1, skip + 1) if skip else None   # on garde la ligne d'en-tête
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=rows, skiprows=skiprows)
    return pd.read_csv(path, sep=None, engine="python", nrows=rows, skiprows=skiprows)


def pick_columns(df, conv=None, dis=None):
    """Trouve la colonne des conversations et celle des maladies (par nom, sinon par forme)."""
    cols = list(df.columns)
    lower = {c: str(c).lower() for c in cols}
    conv = conv or next((c for c in cols if "conversation" in lower[c]), None)
    dis = dis or next((c for c in cols if any(k in lower[c] for k in ("maladie", "disease", "pathologie"))), None)
    text_cols = [c for c in cols if pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])]
    if conv is None:
        conv = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())
    if dis is None:
        dis = min((c for c in text_cols if c != conv), key=lambda c: df[c].nunique())
    return conv, dis


# ------------------------------------------------------------------ 2. nettoyage
def clean(df, conv, dis):
    report = {"lignes_lues": int(len(df))}
    data = df[[conv, dis]].rename(columns={conv: "conversation", dis: "maladie"})

    data = data.dropna()
    data["conversation"] = data["conversation"].astype(str).str.strip()
    data["maladie"] = data["maladie"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    data = data[(data["conversation"] != "") & (data["maladie"] != "")]
    report["apres_suppression_des_vides"] = int(len(data))

    data = data.drop_duplicates()
    report["apres_suppression_des_doublons"] = int(len(data))

    parsed = data["conversation"].apply(parse_conversation)
    data = data.assign(pairs=parsed)
    data = data[data["pairs"].apply(len) > 0]
    report["apres_suppression_des_conversations_illisibles"] = int(len(data))

    total_answers, kept, unknown = 0, 0, 0
    evidences = []
    for pairs in data["pairs"]:
        ev = {}
        for question, answer in pairs:
            total_answers += 1
            value = answer_value(answer)
            if value is None:
                unknown += is_unknown(answer)
                continue
            ev[norm(question)] = (value, question)
            kept += 1
        evidences.append(ev)
    data = data.assign(evidence_raw=evidences)
    data = data[data["evidence_raw"].apply(len) > 0].drop(columns="pairs")
    report["reponses_totales"] = total_answers
    report["reponses_oui_non_gardees"] = kept
    report["reponses_ignorees_autres_que_oui_non"] = total_answers - kept
    report["dont_je_ne_sais_pas"] = unknown
    report["conversations_gardees"] = int(len(data))
    return data.reset_index(drop=True), report


# ------------------------------------------------------------------ 3. sous-échantillon
def subset(data, top_diseases, max_per_disease, seed):
    counts = data["maladie"].value_counts()
    keep = list(counts.index[:top_diseases])
    rng = random.Random(seed)
    rows = []
    for disease in keep:
        idx = list(data.index[data["maladie"] == disease])
        rng.shuffle(idx)
        rows.extend(idx[:max_per_disease])
    return data.loc[sorted(rows)].reset_index(drop=True), counts.to_dict()


def build_catalog(data, min_count):
    """Questions assez fréquentes : identifiant court et texte d'affichage (variante la plus courante)."""
    count, variants = Counter(), defaultdict(Counter)
    for ev in data["evidence_raw"]:
        for key, (_, raw) in ev.items():
            count[key] += 1
            variants[key][raw.strip(" ?.")] += 1
    keys = [k for k, c in count.most_common() if c >= min_count]
    questions = []
    for i, key in enumerate(keys, start=1):
        text = variants[key].most_common(1)[0][0] + " ?"
        questions.append({"id": "q%03d" % i, "key": key, "text": text, "count": count[key]})
    return questions


# ------------------------------------------------------------------ 4. séparation et entraînement
def split(data, seed):
    """70 % entraînement, 15 % validation, 15 % test, par maladie (séparation unique et figée)."""
    rng = random.Random(seed)
    labels = pd.Series("train", index=data.index)
    for disease in data["maladie"].unique():
        idx = list(data.index[data["maladie"] == disease])
        rng.shuffle(idx)
        n_test = max(1, round(0.15 * len(idx)))
        n_val = max(1, round(0.15 * len(idx)))
        for i in idx[:n_test]:
            labels[i] = "test"
        for i in idx[n_test:n_test + n_val]:
            labels[i] = "validation"
    return labels


def train(cases, questions, diseases):
    """P(maladie) et P(oui | maladie) avec lissage de Laplace, calculés sur l'entraînement seulement."""
    d_index = {d: i for i, d in enumerate(diseases)}
    q_index = {q["id"]: i for i, q in enumerate(questions)}
    yes = np.zeros((len(questions), len(diseases)))
    no = np.zeros_like(yes)
    prior = np.zeros(len(diseases))
    for disease, ev in cases:
        d = d_index[disease]
        prior[d] += 1
        for qid, value in ev.items():
            (yes if value == 1 else no)[q_index[qid], d] += 1
    prior = (prior + 1) / (prior.sum() + len(diseases))
    p_yes = (yes + 1) / (yes + no + 2)
    return NBModel(diseases, prior, p_yes, [{k: q[k] for k in ("id", "text", "count")} for q in questions])


# ------------------------------------------------------------------ 5. évaluation
def evaluate(model, cases):
    """Prédiction avec toutes les réponses du dossier + boucle adaptative."""
    top1 = top3 = top5 = 0
    per_disease = defaultdict(lambda: [0, 0])
    adaptive_top1, adaptive_questions = 0, []
    for disease, ev in cases:
        ranking = [d for d, _ in model.top(model.posterior(ev), 5)]
        top1 += ranking[:1] == [disease]
        top3 += disease in ranking[:3]
        top5 += disease in ranking[:5]
        per_disease[disease][0] += ranking[:1] == [disease]
        per_disease[disease][1] += 1
        probs, steps, _ = run_adaptive(model, ev)
        adaptive_top1 += model.top(probs, 1)[0][0] == disease
        adaptive_questions.append(len(steps))
    n = len(cases)
    return {
        "n": n, "top1": top1 / n, "top3": top3 / n, "top5": top5 / n,
        "adaptatif_top1": adaptive_top1 / n,
        "adaptatif_questions_moyennes": sum(adaptive_questions) / n,
        "par_maladie": {d: {"top1": v[0] / v[1], "n": v[1]} for d, v in sorted(per_disease.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="fichier .xlsx ou .csv")
    parser.add_argument("--rows", type=int, default=5000,help="nombre de lignes lues dans le fichier (défaut 5000 ; le reste n'est pas chargé)")
    parser.add_argument("--skip", type=int, default=0,help="nombre de lignes à sauter après l'en-tête (pour prendre un autre bloc)")
    parser.add_argument("--conv-col", default=None)
    parser.add_argument("--disease-col", default=None)
    parser.add_argument("--top-diseases", type=int, default=10)
    parser.add_argument("--max-per-disease", type=int, default=300)
    parser.add_argument("--min-question-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = read_table(args.input, args.rows, args.skip)
    print("Lignes lues dans le fichier : %d (début à la ligne %d)" % (len(df), args.skip + 1))
    conv, dis = pick_columns(df, args.conv_col, args.disease_col)
    print("Colonnes utilisées : conversation = %r, maladie = %r" % (conv, dis))

    data, report = clean(df, conv, dis)
    all_counts = data["maladie"].value_counts().to_dict()
    report["maladies_distinctes_avant_sous_echantillon"] = len(all_counts)

    data, _ = subset(data, args.top_diseases, args.max_per_disease, args.seed)
    questions = build_catalog(data, args.min_question_count)
    q_by_key = {q["key"]: q["id"] for q in questions}
    data["evidence"] = data["evidence_raw"].apply(
        lambda ev: {q_by_key[k]: v for k, (v, _) in ev.items() if k in q_by_key})
    data = data[data["evidence"].apply(len) > 0].reset_index(drop=True)
    data["split"] = split(data, args.seed)

    diseases = sorted(data["maladie"].unique())
    by_split = {s: [(r.maladie, r.evidence) for r in data[data["split"] == s].itertuples()]
                for s in ("train", "validation", "test")}
    model = train(by_split["train"], questions, diseases)

    majority = data[data["split"] == "train"]["maladie"].value_counts().index[0]
    test_cases = by_split["test"]
    report.update({
        "sous_echantillon": {"maladies": diseases, "cas": int(len(data)),
                             "par_maladie": data["maladie"].value_counts().to_dict(),
                             "questions_retenues": len(questions),
                             "separation": {s: len(v) for s, v in by_split.items()}},
        "validation": evaluate(model, by_split["validation"]),
        "test": evaluate(model, test_cases),
        "reference_maladie_la_plus_frequente": {
            "maladie": majority,
            "top1_test": sum(1 for d, _ in test_cases if d == majority) / len(test_cases)},
        "reference_hasard_top1": 1 / len(diseases),
    })

    OUT.mkdir(exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(model.to_dict(), ensure_ascii=False), encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    export = data[["maladie", "split", "conversation"]].copy()
    export["evidence"] = data["evidence"].apply(json.dumps)
    export.to_csv(OUT / "cases.csv", index_label="id", encoding="utf-8")

    t = report["test"]
    print("\n--- Nettoyage ---")
    for key in ("lignes_lues", "apres_suppression_des_vides", "apres_suppression_des_doublons",
                "apres_suppression_des_conversations_illisibles", "conversations_gardees",
                "reponses_totales", "reponses_oui_non_gardees", "reponses_ignorees_autres_que_oui_non"):
        print("%-50s %s" % (key, report[key]))
    print("\n--- Sous-échantillon ---")
    print("maladies :", ", ".join(diseases))
    print("cas : %d  | séparation : %s | questions retenues : %d" % (
        len(data), report["sous_echantillon"]["separation"], len(questions)))
    print("\n--- Test (%d cas) ---" % t["n"])
    print("Top-1 %.3f | Top-3 %.3f | Top-5 %.3f" % (t["top1"], t["top3"], t["top5"]))
    print("Adaptatif : Top-1 %.3f avec %.1f questions en moyenne" % (
        t["adaptatif_top1"], t["adaptatif_questions_moyennes"]))
    print("Références : maladie la plus fréquente %.3f | hasard %.3f" % (
        report["reference_maladie_la_plus_frequente"]["top1_test"], report["reference_hasard_top1"]))
    print("\nFichiers écrits dans", OUT)


if __name__ == "__main__":
    main()