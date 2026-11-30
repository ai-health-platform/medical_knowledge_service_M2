"""Signes d'urgence du formulaire et règle d'urgence pendant les questions.

LISTE PROVISOIRE, à faire valider (professeur ou professionnel de santé) avant tout usage réel.
"""
import unicodedata

# cases à cocher du formulaire : si une seule est cochée, on affiche l'urgence sans autre question
RED_FLAGS = [
    "Douleur intense ou oppression dans la poitrine",
    "Grande difficulté à respirer, même au repos",
    "Perte de connaissance ou évanouissement",
    "Faiblesse soudaine d'un côté du corps, visage qui s'affaisse ou difficulté à parler",
    "Saignement abondant impossible à arrêter",
    "Gonflement du visage, de la langue ou de la gorge avec difficulté à avaler ou à respirer",
    "Confusion soudaine ou grande difficulté à rester éveillé",
]

# numéros à vérifier et adapter à ton pays
EMERGENCY_NUMBERS = "Maroc : SAMU 141 · Protection civile 15"
EMERGENCY_MESSAGE = ("Ces signes peuvent être graves. Appelle immédiatement les secours ou rends-toi aux "
                     "urgences les plus proches, sans attendre de résultat de cette application.")

# si le patient répond « Oui » à une question qui contient une de ces expressions : urgence
SEVERE_PHRASES = ("douleur thoracique", "douleur a la poitrine", "oppression", "perte de conscience",
                  "evanoui", "paralysie", "saignement abondant", "difficulte a parler")


def _norm(text):
    text = unicodedata.normalize("NFD", str(text).lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def severe_in_text(text):
    t = _norm(text)
    return any(p in t for p in SEVERE_PHRASES)