"""Pruebas de detección de drift.

Verde con datos del mismo origen que el entrenamiento; rojo cuando se inyecta
drift de forma deliberada.
"""
import pandas as pd
import pytest

import config
from concept_drift import cargar_modelo_produccion, evaluar_lotes
from data_drift import estado_lote, psi, revisar
from simular_lotes import lote_derivado, lote_normal, lotes_concepto


@pytest.fixture(scope="module")
def referencia():
    return pd.read_csv(config.DATOS_REFERENCIA)


@pytest.fixture(scope="module")
def produccion():
    modelo, registro = cargar_modelo_produccion()
    return modelo, registro["metricas"][config.METRICA_PRINCIPAL]


# --- Data drift ----------------------------------------------------------------

@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_data_drift_verde_con_datos_del_mismo_origen(referencia, semilla):
    assert estado_lote(revisar(referencia, lote_normal(semilla=semilla))) == "VERDE"


@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_data_drift_rojo_con_datos_derivados(referencia, semilla):
    tabla = revisar(referencia, lote_derivado(semilla=semilla))
    assert estado_lote(tabla) == "ROJO"
    con_drift = set(tabla.loc[tabla["estado"] == "rojo", "variable"])
    assert {"euribor3m", "age", "job", "contact"} <= con_drift   # las variables que se alteraron


def test_psi_es_cero_con_la_misma_distribucion():
    serie = pd.Series(["a", "b", "b", "c"] * 50)
    assert psi(serie, serie) == pytest.approx(0, abs=1e-9)


# --- Concept drift -------------------------------------------------------------

def test_concept_drift_sin_alarma_cuando_la_relacion_no_cambia(produccion):
    modelo, auc_referencia = produccion
    _, _, alarma_en = evaluar_lotes(modelo, lotes_concepto(inicio=None), auc_referencia)
    assert alarma_en is None


def test_concept_drift_alarma_cuando_cambia_la_relacion(produccion):
    modelo, auc_referencia = produccion
    tabla, _, alarma_en = evaluar_lotes(modelo, lotes_concepto(inicio=5), auc_referencia)
    assert alarma_en is not None and alarma_en >= 5        # no alarma antes del cambio
    assert tabla["roc_auc"].iloc[-1] < auc_referencia - config.CAIDA_AUC_MAXIMA


def test_el_concept_drift_no_se_ve_en_las_entradas(referencia):
    """Las entradas del lote con concept drift son del mismo origen: el data drift sigue en verde."""
    lote = lotes_concepto(inicio=5)[-1]
    assert estado_lote(revisar(referencia, lote)) == "VERDE"
