"""ROLE : Routes /v1/questions/general et /v1/diagnosis/steps.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from django.urls import path

from knowledge.views import DiagnosisStepView

urlpatterns = [
    path("diagnosis/steps", DiagnosisStepView.as_view()),
]