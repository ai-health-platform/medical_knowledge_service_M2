from rest_framework.response import Response
from rest_framework.views import APIView


import os

import logging
from knowledge.diagnosis.model import get_model
from core.errors import ApiError
from knowledge.diagnosis import engine
from knowledge.diagnosis.engine import AnswerError
from knowledge.diagnosis.state import StateError
from knowledge.rag import pipeline
from knowledge.rag.generator import LLMTimeout, LLMUnavailable, get_generator
from knowledge.serializers import DiagnosisStepSerializer, GeneralQuestionSerializer

logger = logging.getLogger("m2")

class HealthView(APIView):
    def get(self, request):
        backend = os.environ.get("LLM_BACKEND") or "stub"
        llm = "stub" if backend == "stub" else "up"
        try:
            model = get_model()
        except Exception as e:  # modèle ou index impossible à charger : service dégradé
            logger.error("health request_id=%s error=%s", getattr(request, "request_id", None), type(e).__name__)
            return Response(
                {"status": "degraded", "components": {"llm": llm, "index": "missing", "data_version": "unknown"}},
                status=503)
        return Response({
            "status": "ok",
            "components": {
                "llm": llm,
                "index": "loaded",
                "data_version": model.data_version,
                "index_fingerprint": model.index_manifest["fingerprint"][:16],
                "index_source": model.index_source,
            },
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


class GeneralQuestionView(APIView):
    def post(self, request):
        serializer = GeneralQuestionSerializer(data=request.data)
        if not serializer.is_valid():
            raise ApiError(
                "INVALID_REQUEST", "Requête invalide.", 400,
                details={"fields": sorted(serializer.errors.keys())},
            )
        question = serializer.validated_data["question"]
        try:
            data = pipeline.answer(question, get_generator())
        except LLMTimeout:
            raise ApiError("SERVICE_TIMEOUT", "Le service n'a pas répondu dans le délai imparti.", 504, retryable=True)
        except LLMUnavailable:
            raise ApiError("SERVICE_UNAVAILABLE", "Le modèle est indisponible.", 503, retryable=True)
        return Response({"status": "success", "request_id": request.request_id, "data": data})