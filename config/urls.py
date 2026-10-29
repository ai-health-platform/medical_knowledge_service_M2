"""ROLE : Routes racine : /health sans jeton, puis le préfixe versionné du service.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from django.urls import include, path

from knowledge.views import HealthView

urlpatterns = [
    path("health", HealthView.as_view()),
    path("v1/", include("knowledge.urls")),
]