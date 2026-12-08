"""Entrena varias configuraciones del modelo y registra cada una como un run de MLflow.

Uso: python src/entrenar.py
Cada run guarda sus hiperparámetros, sus métricas sobre el conjunto de prueba,
el dataset utilizado y el modelo (pipeline completo de scikit-learn).
"""
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

warnings.filterwarnings("ignore", category=UserWarning)

# MLflow guarda los modelos de scikit-learn con skops, que solo carga tipos declarados
# como confiables. Los árboles internos de los bosques y del boosting se declaran
# aquí porque los modelos se entrenan en este mismo proyecto.
TIPOS_CONFIABLES = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn._loss.link.LogitLink",
    "sklearn._loss.link.Interval",
    "sklearn._loss.loss.HalfBinomialLoss",
    "sklearn._loss._loss.CyHalfBinomialLoss",
]

# Las configuraciones que se comparan en el experimento (al menos 5).
CONFIGURACIONES = [
    {"nombre": "logistica-C0.1", "algoritmo": "logistic_regression", "C": 0.1},
    {"nombre": "logistica-C1", "algoritmo": "logistic_regression", "C": 1.0},
    {"nombre": "bosque-200-p8", "algoritmo": "random_forest", "n_estimators": 200, "max_depth": 8, "min_samples_leaf": 1},
    {"nombre": "bosque-300-p12", "algoritmo": "random_forest", "n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5},
    {"nombre": "boosting-lr0.1", "algoritmo": "hist_gradient_boosting", "learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 31},
    {"nombre": "boosting-lr0.05", "algoritmo": "hist_gradient_boosting", "learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15},
]


def crear_modelo(cfg):
    """Pipeline completo: preprocesamiento + clasificador."""
    preprocesamiento = ColumnTransformer([
        ("numericas", StandardScaler(), config.VARIABLES_NUMERICAS),
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), config.VARIABLES_CATEGORICAS),
    ])
    if cfg["algoritmo"] == "logistic_regression":
        clasificador = LogisticRegression(C=cfg["C"], max_iter=2000, random_state=config.SEMILLA)
    elif cfg["algoritmo"] == "random_forest":
        clasificador = RandomForestClassifier(
            n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"], n_jobs=-1, random_state=config.SEMILLA)
    else:
        clasificador = HistGradientBoostingClassifier(
            learning_rate=cfg["learning_rate"], max_iter=cfg["max_iter"],
            max_leaf_nodes=cfg["max_leaf_nodes"], random_state=config.SEMILLA)
        preprocesamiento.set_params(categoricas=OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return Pipeline([("preprocesamiento", preprocesamiento), ("clasificador", clasificador)])


def evaluar(modelo, X, y):
    """Métricas sobre el conjunto de prueba. La principal es ROC AUC (clases desbalanceadas)."""
    probabilidad = modelo.predict_proba(X)[:, 1]
    prediccion = (probabilidad >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, probabilidad),
        "pr_auc": average_precision_score(y, probabilidad),
        "accuracy": accuracy_score(y, prediccion),
        "precision": precision_score(y, prediccion, zero_division=0),
        "recall": recall_score(y, prediccion),
        "f1": f1_score(y, prediccion),
    }


def preparar_experimento(nombre):
    """Usa el registro local de MLflow (SQLite) y crea el experimento si no existe."""
    mlflow.set_tracking_uri(config.TRACKING_URI)
    if mlflow.get_experiment_by_name(nombre) is None:
        config.CARPETA_ARTEFACTOS.mkdir(exist_ok=True)
        mlflow.create_experiment(nombre, artifact_location=(config.CARPETA_ARTEFACTOS / nombre).as_uri())
    mlflow.set_experiment(nombre)


if __name__ == "__main__":
    referencia = pd.read_csv(config.DATOS_REFERENCIA)
    prueba = pd.read_csv(config.DATOS_PRUEBA)
    X_entreno, y_entreno = referencia[config.VARIABLES], referencia[config.OBJETIVO]
    X_prueba, y_prueba = prueba[config.VARIABLES], prueba[config.OBJETIVO]

    preparar_experimento(config.EXPERIMENTO)
    dataset_entreno = mlflow.data.from_pandas(referencia, source=str(config.DATOS_REFERENCIA), name="referencia", targets=config.OBJETIVO)
    dataset_prueba = mlflow.data.from_pandas(prueba, source=str(config.DATOS_PRUEBA), name="prueba", targets=config.OBJETIVO)

    print(f"{'Run':<18}{'ROC AUC':>9}{'PR AUC':>9}{'F1':>8}")
    for cfg in CONFIGURACIONES:
        with mlflow.start_run(run_name=cfg["nombre"]):
            mlflow.log_input(dataset_entreno, context="entrenamiento")
            mlflow.log_input(dataset_prueba, context="evaluacion")
            mlflow.log_params({k: v for k, v in cfg.items() if k != "nombre"})
            mlflow.log_params({"semilla": config.SEMILLA, "proporcion_prueba": config.PROPORCION_PRUEBA,
                               "variables": len(config.VARIABLES)})
            mlflow.set_tags({"proyecto": "deposito-plazo-mlops", "dataset": "Bank Marketing (UCI)"})

            modelo = crear_modelo(cfg).fit(X_entreno, y_entreno)
            metricas = evaluar(modelo, X_prueba, y_prueba)
            mlflow.log_metrics(metricas)
            mlflow.sklearn.log_model(
                modelo, name="modelo",
                skops_trusted_types=TIPOS_CONFIABLES,
                signature=infer_signature(X_prueba.head(), modelo.predict_proba(X_prueba.head())),
                input_example=X_prueba.head(3),
            )
            print(f"{cfg['nombre']:<18}{metricas['roc_auc']:>9.4f}{metricas['pr_auc']:>9.4f}{metricas['f1']:>8.4f}")

    print(f"\nOK: {len(CONFIGURACIONES)} runs registrados en el experimento '{config.EXPERIMENTO}'")
    print("Siguiente paso: python src/registrar_modelo.py")
