"""Pruebas de la preparación y validación de datos."""
import pandas as pd

import config
from preparar_datos import preparar
from validar_datos import validar


def test_los_datos_de_referencia_son_validos():
    assert validar(pd.read_csv(config.DATOS_REFERENCIA)) == []


def test_la_division_es_reproducible_y_estratificada():
    original = pd.read_csv(config.DATOS_ORIGINALES)
    ref_1, prueba_1 = preparar(original)
    ref_2, _ = preparar(original)
    assert ref_1.index.equals(ref_2.index)                     # misma semilla, misma división
    assert abs(ref_1["y"].mean() - prueba_1["y"].mean()) < 0.005
    assert "duration" not in ref_1.columns                    # variable con fuga de información


def test_detecta_columnas_faltantes():
    datos = pd.read_csv(config.DATOS_REFERENCIA).drop(columns=["age"])
    assert "faltan las columnas" in validar(datos)[0]


def test_detecta_celdas_vacias_y_edades_imposibles():
    datos = pd.read_csv(config.DATOS_REFERENCIA).head(500).copy()
    datos.loc[:4, "job"] = None
    datos.loc[5:9, "age"] = 150
    problemas = validar(datos)
    assert any("celdas vacías" in p for p in problemas)
    assert any("edades" in p for p in problemas)
