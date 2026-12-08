"""Servicio de inferencia: predice si un cliente contratará un depósito a plazo.

Uso local:  uvicorn app:app --app-dir src --port 8000
Endpoints:
  GET  /             -> interfaz web (frontend/index.html)
  GET  /health       -> estado del servicio (lo usan las probes de Kubernetes)
  GET  /api/modelo   -> versión del Model Registry y run de MLflow que se está sirviendo
  POST /api/predecir -> probabilidad de contratación + nombre del pod que respondió

Origen del modelo (variable de entorno MODEL_URI):
  - Por defecto, la exportación de models:/deposito-plazo@produccion en modelo/
    (la que va dentro de la imagen Docker; ver src/exportar_modelo.py).
  - Si MODEL_URI es una referencia del registro (models:/deposito-plazo@produccion)
    y MLFLOW_TRACKING_URI apunta al registro, se carga directamente desde MLflow.
"""
import json
import os
import socket
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_MODELO = RAIZ / "modelo"
MODEL_URI = os.getenv("MODEL_URI", str(CARPETA_MODELO / "mlflow_model"))
POD = os.getenv("POD_NAME", socket.gethostname())   # en Kubernetes el hostname es el nombre del pod


def cargar_modelo():
    """Carga el modelo y la información de trazabilidad (versión y run)."""
    if MODEL_URI.startswith("models:/"):
        cliente = mlflow.MlflowClient()
        nombre, alias = MODEL_URI.removeprefix("models:/").split("@")
        version = cliente.get_model_version_by_alias(nombre, alias)
        run = cliente.get_run(version.run_id)
        info = {"referencia": MODEL_URI, "nombre": nombre, "alias": alias, "version": int(version.version),
                "run_id": version.run_id, "run_name": run.info.run_name,
                "metricas": {k: round(v, 4) for k, v in run.data.metrics.items()}}
    else:
        info = json.loads((CARPETA_MODELO / "registro.json").read_text(encoding="utf-8"))
    return mlflow.sklearn.load_model(MODEL_URI), info


MODELO, INFO_MODELO = cargar_modelo()   # se carga una sola vez al arrancar

app = FastAPI(
    title="Depósito a plazo: modelo de propensión",
    description="Predice la probabilidad de que un cliente contrate un depósito a plazo tras una campaña telefónica.",
    version="1.0.0",
)


class Cliente(BaseModel):
    """Contrato de entrada: las 19 variables con las que se entrenó el modelo."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
        "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may",
        "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0, "poutcome": "nonexistent",
        "emp_var_rate": -1.8, "cons_price_idx": 92.893, "cons_conf_idx": -46.2,
        "euribor3m": 1.299, "nr_employed": 5099.1,
    }]})

    age: int = Field(ge=17, le=100, description="Edad en años")
    job: Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                 "self-employed", "services", "student", "technician", "unemployed", "unknown"]
    marital: Literal["divorced", "married", "single", "unknown"]
    education: Literal["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                       "professional.course", "university.degree", "unknown"]
    default: Literal["no", "yes", "unknown"] = Field(description="¿Tiene crédito en mora?")
    housing: Literal["no", "yes", "unknown"] = Field(description="¿Tiene crédito de vivienda?")
    loan: Literal["no", "yes", "unknown"] = Field(description="¿Tiene crédito personal?")
    contact: Literal["cellular", "telephone"]
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"]
    campaign: int = Field(ge=1, le=100, description="Contactos en esta campaña")
    pdays: int = Field(ge=0, le=999, description="Días desde el último contacto (999 = nunca)")
    previous: int = Field(ge=0, le=50, description="Contactos en campañas anteriores")
    poutcome: Literal["failure", "nonexistent", "success"]
    emp_var_rate: float = Field(ge=-5, le=5, description="Tasa de variación del empleo")
    cons_price_idx: float = Field(ge=85, le=100, description="Índice de precios al consumidor")
    cons_conf_idx: float = Field(ge=-60, le=0, description="Índice de confianza del consumidor")
    euribor3m: float = Field(ge=0, le=10, description="Tasa Euribor a 3 meses")
    nr_employed: float = Field(ge=4500, le=5500, description="Número de empleados (miles)")


class Prediccion(BaseModel):
    probabilidad: float = Field(description="Probabilidad de que contrate el depósito")
    contrata: int = Field(description="1 si la probabilidad es al menos 0,5")
    pod: str = Field(description="Réplica de Kubernetes que atendió la petición")
    modelo_version: int


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(RAIZ / "frontend" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "pod": POD}


@app.get("/api/modelo")
def modelo():
    """Trazabilidad: qué versión del registro y qué run de MLflow se está sirviendo."""
    return {**INFO_MODELO, "pod": POD}


@app.post("/api/predecir", response_model=Prediccion)
def predecir(cliente: Cliente):
    datos = pd.DataFrame([cliente.model_dump()])
    probabilidad = float(MODELO.predict_proba(datos)[0, 1])
    return Prediccion(probabilidad=round(probabilidad, 4), contrata=int(probabilidad >= 0.5),
                      pod=POD, modelo_version=INFO_MODELO["version"])
