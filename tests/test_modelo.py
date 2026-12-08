"""Pruebas del modelo exportado desde el Model Registry."""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from concept_drift import cargar_modelo_produccion


def test_el_modelo_exportado_viene_del_registro():
    registro = json.loads((config.CARPETA_MODELO / "registro.json").read_text(encoding="utf-8"))
    assert registro["referencia"] == f"models:/{config.NOMBRE_MODELO}@{config.ALIAS_PRODUCCION}"
    assert registro["version"] >= 2                        # hay más de una versión registrada
    assert len(registro["run_id"]) == 32


def test_el_modelo_pasa_la_puerta_de_calidad():
    modelo, _ = cargar_modelo_produccion()
    prueba = pd.read_csv(config.DATOS_PRUEBA)
    auc = roc_auc_score(prueba[config.OBJETIVO], modelo.predict_proba(prueba[config.VARIABLES])[:, 1])
    assert auc >= config.AUC_MINIMO


def test_las_probabilidades_estan_entre_0_y_1():
    modelo, _ = cargar_modelo_produccion()
    prueba = pd.read_csv(config.DATOS_PRUEBA).head(200)
    probabilidad = modelo.predict_proba(prueba[config.VARIABLES])[:, 1]
    assert ((probabilidad >= 0) & (probabilidad <= 1)).all()
