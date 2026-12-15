"""Lecture d'un jeu de conversations médecin-patient (CSV ou XLSX) et transformation en cas structurés.

Colonnes attendues : une contenant « conversation », une contenant « maladie » (ou disease / pathologie).
Format d'une conversation : "Medecin : question ?Patient : Oui.Medecin : ..."
Seules les réponses Oui / Non sont gardées ; une question non posée reste inconnue (ni oui, ni non).
"""
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from knowledge.retrieval.text import tokenize

# mots des questions sans valeur pour la recherche
GENERIC = {"avez", "etes", "eu", "ete", "connu", "deja", "quelque", "part", "lien", "raison", "consultation"}
FIXES = {"déià": "déjà", "Medecir": "Medecin"}
VALUES = {"oui": 1, "non": 0}


def _norm(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text).strip(" ?.!:;,")


def keywords(question):
    return [t for t in tokenize(question) if t not in GENERIC]


def parse_conversation(text):
    for wrong, right in FIXES.items():
        text = text.replace(wrong, right)
    pairs = []
    for piece in re.split(r"(?i)m[ée]decin\s*:", text):
        parts = re.split(r"(?i)\bpatient\s*:", piece, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            pairs.append((parts[0].strip(), parts[1].strip()))
    return pairs


def _iter_rows(path):
    """Parcourt tout le fichier ligne par ligne, sans le charger en mémoire."""
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook  # pip install openpyxl
        book = load_workbook(path, read_only=True, data_only=True)
        for sheet in book.worksheets:
            yield from sheet.iter_rows(values_only=True)
        book.close()
        return
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as handle:
        first = handle.readline()
        handle.seek(0)
        delimiter = max(("\t", ";", ","), key=first.count)
        yield from csv.reader(handle, delimiter=delimiter)


def _columns(row):
    """(colonne conversation, colonne maladie, la ligne est-elle un en-tête ?)"""
    cells = ["" if c is None else str(c) for c in row]
    titles = [c.lower() for c in cells]
    conv = next((i for i, c in enumerate(titles) if "conversation" in c), None)
    disease = next((i for i, c in enumerate(titles) if c in ("maladie", "disease", "pathologie", "pathology")), None)
    if conv is not None and disease is not None:
        return conv, disease, True
    # sans en-tête reconnu : on regarde le contenu
    conv = max(range(len(cells)), key=lambda i: (cells[i].lower().count("patient"), len(cells[i])))
    others = [i for i in range(len(cells))
              if i != conv and cells[i].strip() and not cells[i].strip().replace(".", "").isdigit()]
    if not others:
        raise ValueError("Colonne maladie introuvable. Première ligne : %s" % [c[:40] for c in cells])
    return conv, others[-1], "patient" not in cells[conv].lower()


def _sample(path, per_disease, seed):
    """Tirage au hasard de `per_disease` lignes par maladie sur TOUT le fichier (échantillonnage par réservoir)."""
    rng = random.Random(seed)
    rows = _iter_rows(path)
    first = next(rows)
    conv_col, disease_col, has_header = _columns(first)
    seen, sample, total = Counter(), defaultdict(list), 0

    def add(line):
        if len(line) <= max(conv_col, disease_col) or not line[conv_col] or not line[disease_col]:
            return
        disease = re.sub(r"\s+", " ", str(line[disease_col])).strip()
        seen[disease] += 1
        if len(sample[disease]) < per_disease:
            sample[disease].append(str(line[conv_col]).strip())
        else:
            j = rng.randrange(seen[disease])
            if j < per_disease:
                sample[disease][j] = str(line[conv_col]).strip()

    if not has_header:
        add(first)
    for line in rows:
        total += 1
        add(line)
        if total % 100000 == 0:
            print("  %d lignes lues..." % total, file=sys.stderr, flush=True)
    return sample, seen


def load(path, top_diseases=0, max_per_disease=100, min_count=20, seed=42, cache_dir="var"):
    """Retourne (EVIDENCE, cas, version). Le premier appel lit tout le fichier, les suivants lisent le cache."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("DIAG_DATA_FILE introuvable : %s" % path)
    stat = path.stat()
    key = repr((path.name, stat.st_size, int(stat.st_mtime), top_diseases, max_per_disease, min_count, seed))
    version = "dataset-" + hashlib.sha256(key.encode()).hexdigest()[:8]
    cache = Path(cache_dir) / ("dataset_cache_%s.json" % version)
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        return saved["evidence"], saved["cases"], version

    print("Lecture complète du fichier de données (une seule fois)...", file=sys.stderr, flush=True)
    sample, seen_counts = _sample(path, max_per_disease, seed)
    kept = sorted(sample, key=lambda d: (-seen_counts[d], d))
    if top_diseases:
        kept = kept[:top_diseases]

    rng = random.Random(seed)
    selected = []
    for disease in kept:
        for conversation in dict.fromkeys(sample[disease]):  # sans doublons
            answers = {}
            for question, answer in parse_conversation(conversation):
                value = VALUES.get(_norm(answer))
                if value is not None and keywords(question):
                    answers[_norm(question)] = (value, question.rstrip(" ?.") + " ?")
            if answers:
                selected.append((disease, answers))

    counts, texts = Counter(), {}
    for _, answers in selected:
        for k, (_, raw) in answers.items():
            counts[k] += 1
            texts.setdefault(k, raw)
    frequent = [k for k, c in counts.most_common() if c >= min_count]
    ids = {k: "q%03d" % i for i, k in enumerate(frequent, start=1)}
    evidence = {ids[k]: [texts[k], keywords(texts[k])] for k in frequent}

    cases = []
    for disease, answers in selected:
        values = {ids[k]: v for k, (v, _) in answers.items() if k in ids}
        if values:
            cases.append({"disease": disease, "evidence": values})
    if len({c["disease"] for c in cases}) < 2:
        raise ValueError("Pas assez de données exploitables : vérifie les colonnes du fichier")
    rng.shuffle(cases)
    for i, case in enumerate(cases):
        case["id"] = i

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"evidence": evidence, "cases": cases}, ensure_ascii=False), encoding="utf-8")
    print("%d maladies, %d cas, %d questions" % (len({c["disease"] for c in cases}), len(cases), len(evidence)),
          file=sys.stderr, flush=True)
    return evidence, cases, version
