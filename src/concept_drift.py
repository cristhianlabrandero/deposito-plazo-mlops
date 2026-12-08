"""Detecta concept drift: mide la métrica principal del modelo en lotes sucesivos.

Uso: python src/concept_drift.py [con_cambio | sin_cambio]
- Toma 10 lotes sucesivos (por ejemplo, semanas) con su etiqueta real.
- En el escenario 'con_cambio', desde el lote 5 cambia la relación entre entradas y salida.
- Calcula el ROC AUC del modelo de producción en cada lote y lo grafica.

Criterio de reentrenamiento: la alarma se dispara cuando el ROC AUC queda por
debajo de (AUC de referencia - 0,05) durante 2 lotes consecutivos.
Termina con código 1 cuando hay alarma (señal de reentrenar para un pipeline de CT).
"""
import json
import sys

import matplotlib
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from simular_lotes import lotes_concepto

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def cargar_modelo_produccion():
    """El mismo modelo que sirve la API: la exportación de models:/deposito-plazo@produccion."""
    registro = json.loads((config.CARPETA_MODELO / "registro.json").read_text(encoding="utf-8"))
    modelo = mlflow.sklearn.load_model(str(config.CARPETA_MODELO / "mlflow_model"))
    return modelo, registro


def evaluar_lotes(modelo, lotes, auc_referencia):
    """ROC AUC por lote y evaluación del criterio de alarma."""
    umbral = auc_referencia - config.CAIDA_AUC_MAXIMA
    filas, seguidos, alarma_en = [], 0, None
    for numero, lote in enumerate(lotes, start=1):
        probabilidad = modelo.predict_proba(lote[config.VARIABLES])[:, 1]
        auc = roc_auc_score(lote[config.OBJETIVO], probabilidad)
        seguidos = seguidos + 1 if auc < umbral else 0
        if seguidos >= config.LOTES_CONSECUTIVOS and alarma_en is None:
            alarma_en = numero
        filas.append({"lote": numero, "roc_auc": round(auc, 4),
                      "fraccion_cambiada": lote.attrs.get("fraccion_cambiada", 0.0),
                      "bajo_umbral": auc < umbral, "alarma": alarma_en is not None})
    return pd.DataFrame(filas), umbral, alarma_en


def graficar(tabla, auc_referencia, umbral, alarma_en, titulo, archivo):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(tabla["lote"], tabla["roc_auc"], marker="o", color="#1f4e79", linewidth=2, label="ROC AUC del lote")
    ax.axhline(auc_referencia, color="#52606d", linestyle="--", linewidth=1,
               label=f"Referencia (prueba) = {auc_referencia:.3f}")
    ax.axhline(umbral, color="#c0392b", linestyle=":", linewidth=1.5,
               label=f"Umbral de alarma = {umbral:.3f}")
    cambio = tabla.loc[tabla["fraccion_cambiada"] > 0, "lote"]
    if not cambio.empty:
        ax.axvspan(cambio.min() - 0.5, tabla["lote"].max() + 0.5, color="#f5b7b1", alpha=0.25,
                   label="Cambio en la relación entrada-salida")
    if alarma_en is not None:
        ax.scatter([alarma_en], tabla.loc[tabla["lote"] == alarma_en, "roc_auc"], s=160,
                   facecolors="none", edgecolors="#c0392b", linewidths=2, zorder=5,
                   label=f"Alarma: reentrenar (lote {alarma_en})")
    ax.set_xticks(tabla["lote"])
    ax.set_xlabel("Lote (semana de producción)")
    ax.set_ylabel("ROC AUC")
    ax.set_title(titulo)
    ax.set_ylim(min(0.4, tabla["roc_auc"].min() - 0.05), 1.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(archivo, dpi=150)
    plt.close(fig)


def registrar_en_mlflow(tabla, escenario, registro, alarma_en, archivo_grafico, archivo_tabla):
    import mlflow
    from entrenar import preparar_experimento
    preparar_experimento(config.EXPERIMENTO_MONITOREO)
    with mlflow.start_run(run_name=f"concept-drift-{escenario}"):
        mlflow.set_tags({"tipo": "concept_drift", "estado": "ALARMA" if alarma_en else "OK",
                         "modelo_version": registro["version"], "modelo_run_id": registro["run_id"]})
        mlflow.log_params({"escenario": escenario, "caida_auc_maxima": config.CAIDA_AUC_MAXIMA,
                           "lotes_consecutivos": config.LOTES_CONSECUTIVOS})
        for fila in tabla.itertuples():
            mlflow.log_metric("roc_auc_lote", fila.roc_auc, step=fila.lote)
        mlflow.log_artifact(archivo_grafico)
        mlflow.log_artifact(archivo_tabla)


if __name__ == "__main__":
    escenario = sys.argv[1] if len(sys.argv) > 1 else "con_cambio"
    if escenario not in ("con_cambio", "sin_cambio"):
        raise SystemExit("Escenarios: con_cambio | sin_cambio")

    modelo, registro = cargar_modelo_produccion()
    auc_referencia = registro["metricas"][config.METRICA_PRINCIPAL]
    lotes = lotes_concepto(inicio=5 if escenario == "con_cambio" else None)
    tabla, umbral, alarma_en = evaluar_lotes(modelo, lotes, auc_referencia)

    print(f"Modelo: {registro['referencia']} (versión {registro['version']}) · AUC de referencia {auc_referencia}")
    print(f"Umbral: AUC < {umbral:.4f} durante {config.LOTES_CONSECUTIVOS} lotes consecutivos\n")
    print(tabla.to_string(index=False))
    decision = f"ALARMA en el lote {alarma_en}: REENTRENAR" if alarma_en else "Sin alarma: el modelo sigue sirviendo"
    print(f"\n{decision}")

    carpeta = config.RAIZ / "reportes"
    carpeta.mkdir(exist_ok=True)
    archivo_grafico = carpeta / f"concept_drift_{escenario}.png"
    archivo_tabla = carpeta / f"concept_drift_{escenario}.csv"
    titulo = ("Concept drift: ROC AUC por lote (cambio desde el lote 5)" if escenario == "con_cambio"
              else "Lotes del mismo origen: ROC AUC por lote")
    graficar(tabla, auc_referencia, umbral, alarma_en, titulo, archivo_grafico)
    tabla.to_csv(archivo_tabla, index=False)
    registrar_en_mlflow(tabla, escenario, registro, alarma_en, str(archivo_grafico), str(archivo_tabla))
    print(f"Gráfica: {archivo_grafico}")
    sys.exit(1 if alarma_en else 0)
