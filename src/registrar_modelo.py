"""Registra los mejores runs en el Model Registry y marca la versión de producción.

Uso: python src/registrar_modelo.py [--top 2] [--version N]
- Registra los 'top' runs con mayor ROC AUC (si superan la puerta de calidad)
  bajo el nombre estable del proyecto. Se registran del peor al mejor, de modo
  que la versión más alta es la mejor.
- Asigna el alias 'produccion' a la versión con mayor ROC AUC, o a la versión
  indicada con --version (por ejemplo, para volver a una versión anterior).
"""
import argparse

import mlflow
from mlflow import MlflowClient

import config


def registrar(top):
    """Registra los mejores runs que aún no estén registrados. Devuelve el cliente."""
    mlflow.set_tracking_uri(config.TRACKING_URI)
    cliente = MlflowClient()
    experimento = cliente.get_experiment_by_name(config.EXPERIMENTO)
    runs = cliente.search_runs(
        [experimento.experiment_id],
        filter_string=f"metrics.{config.METRICA_PRINCIPAL} >= {config.AUC_MINIMO}",
        order_by=[f"metrics.{config.METRICA_PRINCIPAL} DESC"],
        max_results=top,
    )
    if not runs:
        raise SystemExit(f"ERROR: ningún run supera ROC AUC >= {config.AUC_MINIMO}")

    ya_registrados = {v.run_id for v in cliente.search_model_versions(f"name='{config.NOMBRE_MODELO}'")}
    for run in reversed(runs):   # del peor al mejor: la versión más alta es la mejor
        if run.info.run_id in ya_registrados:
            continue
        # En MLflow 3 cada modelo registrado en un run es un LoggedModel con su propio id.
        modelo = cliente.search_logged_models(
            [experimento.experiment_id], filter_string=f"source_run_id = '{run.info.run_id}'", max_results=1)[0]
        version = mlflow.register_model(f"models:/{modelo.model_id}", config.NOMBRE_MODELO)
        cliente.set_model_version_tag(config.NOMBRE_MODELO, version.version, "run_name", run.info.run_name)
        cliente.set_model_version_tag(config.NOMBRE_MODELO, version.version, config.METRICA_PRINCIPAL,
                                      f"{run.data.metrics[config.METRICA_PRINCIPAL]:.4f}")
    return cliente


def promover(cliente, version=None):
    """Asigna el alias de producción a la versión indicada o a la de mayor ROC AUC."""
    versiones = cliente.search_model_versions(f"name='{config.NOMBRE_MODELO}'")
    if version is None:
        version = max(versiones, key=lambda v: float(v.tags[config.METRICA_PRINCIPAL])).version
    cliente.set_registered_model_alias(config.NOMBRE_MODELO, config.ALIAS_PRODUCCION, str(version))
    return cliente.get_model_version_by_alias(config.NOMBRE_MODELO, config.ALIAS_PRODUCCION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=2, help="cuántos runs registrar (los mejores)")
    parser.add_argument("--version", type=int, help="versión a marcar como producción")
    args = parser.parse_args()

    cliente = registrar(args.top)
    produccion = promover(cliente, args.version)
    for v in sorted(cliente.search_model_versions(f"name='{config.NOMBRE_MODELO}'"), key=lambda v: int(v.version)):
        marca = f"  <- @{config.ALIAS_PRODUCCION}" if v.version == produccion.version else ""
        print(f"{config.NOMBRE_MODELO} v{v.version}: run {v.tags.get('run_name')} "
              f"({v.run_id[:8]}), ROC AUC {v.tags.get(config.METRICA_PRINCIPAL)}{marca}")
    print("Siguiente paso: python src/exportar_modelo.py")
