"""ROLE : Validation des corps de requête (symptom XOR diagnosis_state, answer, limites de taille).

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
from rest_framework import serializers


class AnswerSerializer(serializers.Serializer):
    question_id = serializers.CharField(max_length=100)
    value = serializers.JSONField()

    def validate_value(self, value):
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise serializers.ValidationError("chaîne ou nombre attendu")
        return value


class DiagnosisStepSerializer(serializers.Serializer):
    request_id = serializers.CharField(required=False, max_length=100)
    symptom = serializers.CharField(required=False, max_length=500)
    diagnosis_state = serializers.CharField(required=False, trim_whitespace=False)
    answer = AnswerSerializer(required=False)
    parameters = serializers.DictField(required=False)

    def validate(self, attrs):
        has_symptom = "symptom" in attrs
        has_state = "diagnosis_state" in attrs
        if has_symptom == has_state:
            raise serializers.ValidationError("exactement un de symptom ou diagnosis_state")
        if has_state and "answer" not in attrs:
            raise serializers.ValidationError("answer obligatoire avec diagnosis_state")
        if has_symptom and "answer" in attrs:
            raise serializers.ValidationError("answer interdit avec symptom")
        return attrs


class GeneralQuestionSerializer(serializers.Serializer):
    request_id = serializers.CharField(required=False, max_length=100)
    question = serializers.CharField(max_length=2000)
    parameters = serializers.DictField(required=False)