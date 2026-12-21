# Image du service M2 (connaissances médicales et diagnostic différentiel)
ARG PYTHON_BASE=python:3.12-slim
FROM ${PYTHON_BASE}

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --retries 10 --timeout 120 -r requirements.txt

COPY . .

# utilisateur non-root ; /app/var reçoit l'index et le cache des données
RUN useradd --create-home app && mkdir -p /app/var/index /app/data && chown -R app:app /app/var /app/data
USER app

EXPOSE 8002

# démarrage lent possible la première fois (lecture complète du fichier de données)
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=4).status == 200 else 1)"

# 1) construit (ou recharge) l'index, 2) lance le serveur
CMD ["sh", "-c", "python manage.py build_index && exec gunicorn config.wsgi:application -c gunicorn.conf.py"]
