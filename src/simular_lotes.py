"""Simula los lotes de datos que llegan a producción.

En la realidad vendrían de las nuevas campañas del banco. Aquí se toman de
prueba.csv (datos del mismo origen que el entrenamiento, que el modelo no vio)
y, según el escenario, se alteran de forma deliberada.

Uso: python src/simular_lotes.py <escenario> <archivo_salida.csv>
Escenarios:
  normal    -> mismo origen que el entrenamiento (sin drift)
  derivado  -> cambia la distribución de las entradas (data drift)
"""
import sys

import numpy as np
import pandas as pd

import config


def lote_normal(tamano=config.TAMANO_LOTE, semilla=None):
    """Un lote del mismo origen que el entrenamiento."""
    prueba = pd.read_csv(config.DATOS_PRUEBA)
    return prueba.sample(n=tamano, random_state=semilla).reset_index(drop=True)


def lote_derivado(tamano=config.TAMANO_LOTE, semilla=None):
    """Un lote con las entradas desplazadas: cambio de contexto económico y de público.

    - Las tasas de interés bajan (euribor3m y emp_var_rate menores).
    - La campaña llega a clientes de mayor edad y con más jubilados.
    - Más contactos por teléfono fijo que por celular.
    """
    rng = np.random.default_rng(semilla)
    lote = lote_normal(tamano, semilla)
    lote["euribor3m"] = (lote["euribor3m"] - 2.5).clip(lower=0.634).round(3)
    lote["emp_var_rate"] = (lote["emp_var_rate"] - 1.5).clip(lower=-3.4).round(1)
    lote["age"] = (lote["age"] + 12).clip(upper=98)
    jubilados = rng.random(tamano) < 0.30
    lote.loc[jubilados, "job"] = "retired"
    telefono = rng.random(tamano) < 0.50
    lote.loc[telefono, "contact"] = "telephone"
    return lote


def lotes_concepto(n_lotes=10, tamano=config.TAMANO_LOTE_CONCEPTO, inicio=5, semilla=0):
    """Lotes sucesivos (por ejemplo, semanas) para simular concept drift.

    Las entradas de todos los lotes salen del mismo origen; lo que cambia es la
    relación entre entradas y salida. Desde el lote 'inicio' una fracción creciente
    de clientes responde al revés de lo que respondía antes (por ejemplo, porque un
    competidor lanzó una tasa más atractiva): quienes contrataban dejan de hacerlo
    y parte de quienes no contrataban ahora sí lo hacen. Con inicio=None no hay cambio.
    """
    rng = np.random.default_rng(semilla)
    prueba = pd.read_csv(config.DATOS_PRUEBA).sample(frac=1, random_state=semilla).reset_index(drop=True)
    lotes = []
    for numero in range(1, n_lotes + 1):
        lote = prueba.iloc[(numero - 1) * tamano: numero * tamano].copy().reset_index(drop=True)
        fraccion = 0.0
        if inicio is not None and numero >= inicio:
            fraccion = 0.02 * (numero - inicio + 1)   # 2 %, 4 %, 6 %... crece en cada lote
            cambian = rng.random(len(lote)) < fraccion
            lote.loc[cambian, config.OBJETIVO] = 1 - lote.loc[cambian, config.OBJETIVO]
        lote.attrs["fraccion_cambiada"] = fraccion
        lotes.append(lote)
    return lotes


if __name__ == "__main__":
    escenario = sys.argv[1] if len(sys.argv) > 1 else "normal"
    archivo = sys.argv[2] if len(sys.argv) > 2 else f"datos/lotes/lote_{escenario}.csv"
    generadores = {"normal": lote_normal, "derivado": lote_derivado}
    if escenario not in generadores:
        raise SystemExit(f"Escenario desconocido: {escenario}. Opciones: {list(generadores)}")
    lote = generadores[escenario](semilla=7)
    from pathlib import Path
    Path(archivo).parent.mkdir(parents=True, exist_ok=True)
    lote.to_csv(archivo, index=False)
    print(f"Escenario '{escenario}': {len(lote)} registros guardados en {archivo}")
