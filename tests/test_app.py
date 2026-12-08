"""Pruebas del servicio de inferencia."""
from fastapi.testclient import TestClient

from app import app

cliente = TestClient(app)

CLIENTE = {
    "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
    "default": "no", "housing": "yes", "loan": "no", "contact": "cellular", "month": "may",
    "day_of_week": "thu", "campaign": 1, "pdays": 999, "previous": 0, "poutcome": "nonexistent",
    "emp_var_rate": -1.8, "cons_price_idx": 92.893, "cons_conf_idx": -46.2,
    "euribor3m": 1.299, "nr_employed": 5099.1,
}


def test_health():
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200 and respuesta.json()["status"] == "ok"


def test_sirve_el_frontend():
    assert "Depósito a plazo" in cliente.get("/").text


def test_predice_una_probabilidad_e_informa_el_pod():
    r = cliente.post("/api/predecir", json=CLIENTE).json()
    assert 0 <= r["probabilidad"] <= 1
    assert r["contrata"] in (0, 1)
    assert r["pod"]


def test_mas_probable_si_la_campana_anterior_fue_exitosa():
    base = cliente.post("/api/predecir", json=CLIENTE).json()["probabilidad"]
    exito = cliente.post("/api/predecir", json={**CLIENTE, "poutcome": "success", "pdays": 5, "previous": 2}).json()
    assert exito["probabilidad"] > base


def test_rechaza_datos_invalidos():
    assert cliente.post("/api/predecir", json={**CLIENTE, "age": -5}).status_code == 422
    assert cliente.post("/api/predecir", json={**CLIENTE, "job": "astronauta"}).status_code == 422
    falta = {k: v for k, v in CLIENTE.items() if k != "euribor3m"}
    assert cliente.post("/api/predecir", json=falta).status_code == 422


def test_informa_la_version_del_registro():
    m = cliente.get("/api/modelo").json()
    assert m["referencia"] == "models:/deposito-plazo@produccion"
    assert {"version", "run_id", "metricas"} <= m.keys()
