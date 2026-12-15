"""ROLE : Routes /v1/questions/general et /v1/diagnosis/steps.
"""
from django.urls import path

from knowledge.views import DiagnosisStepView, GeneralQuestionView

urlpatterns = [
    path("diagnosis/steps", DiagnosisStepView.as_view()),
    path("questions/general", GeneralQuestionView.as_view()),
]