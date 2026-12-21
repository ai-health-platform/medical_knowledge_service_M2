"""ROLE : Normalisation et tokenisation du français (minuscules, accents, ponctuation, mots vides) utilisées par BM25 et par les embeddings « hashing ».
"""
import re
import unicodedata

STOPWORDS = {
    "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du", "elle", "en", "et",
    "est", "il", "je", "j", "la", "le", "les", "leur", "lui", "ma", "mais", "me", "mes",
    "mon", "ne", "pas", "par", "pour", "qu", "que", "qui", "sa", "se", "ses", "son", "sur",
    "ta", "te", "tes", "ton", "tu", "un", "une", "vos", "votre", "vous", "depuis", "ai",
    "avoir", "suis", "ont", "y", "d", "l", "s", "c", "n", "m", "t", "jours", "jour",
}


def normalize(text):
    """Minuscules, sans accents, ponctuation remplacée par des espaces."""
    text = unicodedata.normalize("NFD", str(text).lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def tokenize(text):
    forms = {"tousse", "tousses", "toussent", "toussez", "toussons", "tousser"}
    return ["toux" if t in forms else t for t in normalize(text).split()
            if t not in STOPWORDS and len(t) > 1]