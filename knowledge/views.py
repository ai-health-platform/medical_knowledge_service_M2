"""ROLE : Vues fines : valident, appellent rag.pipeline ou diagnosis.engine, mettent en forme selon le contrat.

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from rest_framework.response import Response
from rest_framework.views import APIView

from core.errors import ApiError
from knowledge.diagnosis import engine
from knowledge.diagnosis.engine import AnswerError
from knowledge.diagnosis.state import StateError
from knowledge.serializers import DiagnosisStepSerializer


class HealthView(APIView):
    def get(self, request):
        # Modèle fictif temporaire : à remplacer par l'état réel des index (knowledge/health.py).
        return Response({
            "status": "ok",
            "components": {"llm": "stub", "index": "loaded", "data_version": "demo-model"},
        })


class DiagnosisStepView(APIView):
    def post(self, request):
        serializer = DiagnosisStepSerializer(data=request.data)
        if not serializer.is_valid():
            raise ApiError(
                "INVALID_REQUEST", "Requête invalide.", 400,
                details={"fields": sorted(serializer.errors.keys())},
            )
        v = serializer.validated_data
        try:
            data = engine.step(
                symptom=v.get("symptom"),
                state=v.get("diagnosis_state"),
                answer=v.get("answer"),
            )
        except (StateError, AnswerError) as e:
            raise ApiError("INVALID_REQUEST", "Requête invalide.", 400, details={"reason": e.reason})
        return Response({"status": "success", "request_id": request.request_id, "data": data})