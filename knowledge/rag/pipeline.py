"""ROLE : answer(question) : contrôle du périmètre → appel du générateur (LLM) avec le prompt système → garde-fous → data du contrat (sources vides en version de base). Aucune recherche documentaire.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from knowledge.diagnosis.emergency import EMERGENCY_MESSAGE
from knowledge.rag import guardrails
from knowledge.rag.prompts import SYSTEM_PROMPT

FALLBACK_ANSWER = (
    "Je ne peux pas répondre de façon fiable à cette question : elle sort du domaine de "
    "l'information médicale générale, ou je ne suis pas sûr de la réponse. "
    "Pour un avis médical, consultez un professionnel de santé."
)
DIAGNOSIS_REDIRECT = (
    "Je ne peux pas poser de diagnostic. Pour une évaluation de vos symptômes, utilisez "
    "l'étape de diagnostic, et consultez un professionnel de santé."
)


def _data(answer, fallback, disclaimer):
    return {
        "answer": answer,
        "sources": [],  # version de base : pas de recherche documentaire (RAG sourcé en V2)
        "fallback": fallback,
        "disclaimer_required": disclaimer,
    }


def answer(question, generator):
    """Contrôle du périmètre -> LLM avec prompt système -> garde-fous -> data du contrat."""
    disclaimer = guardrails.disclaimer_needed(question)

    if guardrails.emergency_in(question):
        return _data(EMERGENCY_MESSAGE, False, True)
    if not guardrails.is_medical(question):
        return _data(FALLBACK_ANSWER, True, False)
    if guardrails.asks_diagnosis(question):
        return _data(DIAGNOSIS_REDIRECT, True, True)

    text = generator.generate(SYSTEM_PROMPT, question)
    if not text or guardrails.violates_scope(text):
        return _data(FALLBACK_ANSWER, True, disclaimer)
    return _data(text, False, disclaimer)