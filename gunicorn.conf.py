"""Réglages gunicorn : le modèle (index + calibration) est construit AVANT l'ouverture du port,
pour que la première requête et /health soient rapides."""
bind = "0.0.0.0:8002"
workers = 1
threads = 4
timeout = 120
preload_app = True


def on_starting(server):
    from knowledge.diagnosis.model import get_model
    get_model()
