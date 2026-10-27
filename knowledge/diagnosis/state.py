"""ROLE : Jeton d'état opaque : sérialise (version, symptôme, candidats, probabilités, réponses déjà données, question en attente, expiration), signe avec HMAC (DIAGNOSIS_STATE_SECRET), valide (altération, expiration, version, taille). Aucune donnée d'identification dedans.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
