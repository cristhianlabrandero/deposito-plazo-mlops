# Imagen del servicio de inferencia: API + interfaz web + modelo exportado del registro
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_TELEMETRY=true

WORKDIR /app

# Primero las librerías: Docker reutiliza esta capa mientras no cambien
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Después el código, el modelo (exportado de models:/deposito-plazo@produccion) y la página web
COPY src/app.py src/app.py
COPY modelo/ modelo/
COPY frontend/ frontend/

# El servicio no se ejecuta como root
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
