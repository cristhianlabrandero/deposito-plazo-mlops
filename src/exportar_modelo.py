"""Exporta la versión de producción del Model Registry para empaquetarla en la imagen.

Uso: python src/exportar_modelo.py
Resuelve la referencia models:/deposito-plazo@produccion, descarga ese modelo
en la carpeta modelo/ y escribe modelo/registro.json con la versión, el run y
las métricas. Así la imagen no depende de un servidor de MLflow para arrancar,
pero el servicio sabe exactamente qué versión del registro está sirviendo.
"""
import json
import shutil
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient

import config


def exportar():
    mlflow.set_tracking_uri(config.TRACKING_URI)
    cliente = MlflowClient()
    referencia = f"models:/{config.NOMBRE_MODELO}@{config.ALIAS_PRODUCCION}"
    version = cliente.get_model_version_by_alias(config.NOMBRE_MODELO, config.ALIAS_PRODUCCION)
    run = cliente.get_run(version.run_id)

    destino = config.CARPETA_MODELO / "mlflow_model"
    if destino.exists():
        shutil.rmtree(destino)
    destino.parent.mkdir(exist_ok=True)
    mlflow.artifacts.download_artifacts(artifact_uri=referencia, dst_path=str(destino))

    registro = {
        "referencia": referencia,
        "nombre": config.NOMBRE_MODELO,
        "alias": config.ALIAS_PRODUCCION,
        "version": int(version.version),
        "run_id": version.run_id,
        "run_name": run.info.run_name,
        "experimento": config.EXPERIMENTO,
        "metricas": {k: round(v, 4) for k, v in run.data.metrics.items()},
        "exportado": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    (config.CARPETA_MODELO / "registro.json").write_text(json.dumps(registro, indent=2, ensure_ascii=False))
    return registro


if __name__ == "__main__":
    r = exportar()
    print(f"OK: {r['referencia']} -> versión {r['version']} (run {r['run_name']}, {r['run_id'][:8]})")
    print(f"ROC AUC: {r['metricas'][config.METRICA_PRINCIPAL]} · exportado en {config.CARPETA_MODELO}")
