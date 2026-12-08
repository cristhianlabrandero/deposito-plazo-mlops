"""Detecta data drift: compara cada variable de un lote nuevo con el baseline de entrenamiento.

Uso: python src/data_drift.py <lote.csv | normal | derivado>
- Variables numéricas: prueba de Kolmogorov-Smirnov de dos muestras.
- Variables categóricas: índice de estabilidad poblacional (PSI).
Estado del lote: VERDE si ninguna variable supera su umbral, ROJO si alguna lo supera.
Termina con código 1 cuando el estado es ROJO, para que un pipeline (CI o CT) se detenga.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import config

EPSILON = 1e-4   # evita log(0) cuando una categoría no aparece en alguno de los dos conjuntos


def psi(referencia, actual):
    """Índice de estabilidad poblacional entre dos variables categóricas."""
    categorias = sorted(set(referencia.unique()) | set(actual.unique()))
    p_ref = referencia.value_counts(normalize=True).reindex(categorias, fill_value=0).to_numpy() + EPSILON
    p_act = actual.value_counts(normalize=True).reindex(categorias, fill_value=0).to_numpy() + EPSILON
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def revisar(referencia, lote):
    """Devuelve una tabla con la prueba, el estadístico y el estado de cada variable."""
    filas = []
    for variable in config.VARIABLES_NUMERICAS:
        resultado = ks_2samp(referencia[variable], lote[variable])
        estado = "rojo" if resultado.pvalue < config.ALFA_KS else "verde"
        filas.append({"variable": variable, "tipo": "numérica", "prueba": "KS",
                      "estadistico": round(float(resultado.statistic), 4),
                      "p_valor": float(resultado.pvalue), "umbral": f"p < {config.ALFA_KS:.4f}",
                      "estado": estado})
    for variable in config.VARIABLES_CATEGORICAS:
        valor = psi(referencia[variable], lote[variable])
        estado = "rojo" if valor > config.PSI_ALERTA else "amarillo" if valor > config.PSI_AVISO else "verde"
        filas.append({"variable": variable, "tipo": "categórica", "prueba": "PSI",
                      "estadistico": round(valor, 4), "p_valor": None,
                      "umbral": f"PSI > {config.PSI_ALERTA}", "estado": estado})
    return pd.DataFrame(filas)


def estado_lote(tabla):
    return "ROJO" if (tabla["estado"] == "rojo").any() else "VERDE"


def registrar_en_mlflow(tabla, estado, nombre_lote, archivo_informe):
    """Guarda el resultado como un run del experimento de monitoreo (trazabilidad)."""
    import mlflow
    from entrenar import preparar_experimento
    preparar_experimento(config.EXPERIMENTO_MONITOREO)
    with mlflow.start_run(run_name=f"data-drift-{nombre_lote}"):
        mlflow.set_tags({"tipo": "data_drift", "estado": estado})
        mlflow.log_params({"lote": nombre_lote, "alfa_ks": config.ALFA_KS, "psi_alerta": config.PSI_ALERTA})
        mlflow.log_metric("variables_con_drift", int((tabla["estado"] == "rojo").sum()))
        for fila in tabla.itertuples():
            mlflow.log_metric(f"{fila.prueba.lower()}_{fila.variable}", fila.estadistico)
        mlflow.log_artifact(archivo_informe)


if __name__ == "__main__":
    from simular_lotes import lote_derivado, lote_normal

    entrada = sys.argv[1] if len(sys.argv) > 1 else "normal"
    if entrada == "normal":
        lote, nombre = lote_normal(semilla=7), "normal"
    elif entrada == "derivado":
        lote, nombre = lote_derivado(semilla=7), "derivado"
    else:
        lote, nombre = pd.read_csv(entrada), entrada.replace("\\", "/").split("/")[-1].removesuffix(".csv")

    referencia = pd.read_csv(config.DATOS_REFERENCIA)
    tabla = revisar(referencia, lote)
    estado = estado_lote(tabla)

    pd.set_option("display.width", 140)
    mostrar = tabla.assign(p_valor=tabla["p_valor"].map(lambda p: "" if pd.isna(p) else f"{p:.2e}"))
    print(mostrar.to_string(index=False))
    print(f"\nLote '{nombre}' ({len(lote)} registros): {int((tabla['estado'] == 'rojo').sum())} "
          f"variables con drift -> ESTADO {estado}")

    config.RAIZ.joinpath("reportes").mkdir(exist_ok=True)
    archivo = config.RAIZ / "reportes" / f"data_drift_{nombre}.csv"
    tabla.to_csv(archivo, index=False)
    registrar_en_mlflow(tabla, estado, nombre, str(archivo))
    sys.exit(1 if estado == "ROJO" else 0)
