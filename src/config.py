"""Configuración compartida por todos los scripts del proyecto.

Aquí están, en un solo lugar, las columnas del modelo, la semilla, los nombres
de MLflow y los umbrales de calidad y de drift. Así ningún número queda
escrito a mano en varios archivos.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# --- Datos -------------------------------------------------------------------
DATOS_ORIGINALES = RAIZ / "datos" / "bank_marketing.csv"   # Bank Marketing (UCI / Kaggle)
DATOS_REFERENCIA = RAIZ / "datos" / "referencia.csv"       # 80 %: entrenamiento y baseline de drift
DATOS_PRUEBA = RAIZ / "datos" / "prueba.csv"               # 20 %: evaluación y lotes simulados

SEMILLA = 42
PROPORCION_PRUEBA = 0.20
OBJETIVO = "y"   # 1 = el cliente contrata el depósito a plazo, 0 = no lo contrata

# 'duration' (duración de la llamada) se excluye: solo se conoce después de llamar
# al cliente, por lo que no está disponible al momento de decidir a quién contactar.
COLUMNAS_EXCLUIDAS = ["duration"]

VARIABLES_NUMERICAS = [
    "age", "campaign", "pdays", "previous",
    "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed",
]
VARIABLES_CATEGORICAS = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
VARIABLES = VARIABLES_NUMERICAS + VARIABLES_CATEGORICAS

# --- MLflow ------------------------------------------------------------------
TRACKING_URI = f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}"
CARPETA_ARTEFACTOS = RAIZ / "mlartifacts"
EXPERIMENTO = "deposito-plazo"
EXPERIMENTO_MONITOREO = "deposito-plazo-monitoreo"
NOMBRE_MODELO = "deposito-plazo"   # nombre estable en el Model Registry
ALIAS_PRODUCCION = "produccion"    # alias que consume el servicio
METRICA_PRINCIPAL = "roc_auc"

# --- Modelo exportado para el contenedor -------------------------------------
CARPETA_MODELO = RAIZ / "modelo"

# --- Puerta de calidad -------------------------------------------------------
AUC_MINIMO = 0.75   # un modelo con ROC AUC menor en el conjunto de prueba no se registra

# --- Data drift ---------------------------------------------------------------
TAMANO_LOTE = 2000
# Numéricas: prueba de Kolmogorov-Smirnov. Se usa alfa = 0,01 con corrección de
# Bonferroni por las 9 variables, para que la tasa de falsas alarmas del lote
# completo quede cerca del 1 % (ver src/calibrar_umbrales.py).
ALFA_KS = 0.01 / len(VARIABLES_NUMERICAS)
# Categóricas: índice de estabilidad poblacional (PSI). Convención de riesgo
# crediticio: < 0,10 estable, 0,10-0,25 cambio moderado, > 0,25 cambio significativo.
PSI_AVISO = 0.10
PSI_ALERTA = 0.25

# --- Concept drift ------------------------------------------------------------
TAMANO_LOTE_CONCEPTO = 800
CAIDA_AUC_MAXIMA = 0.05   # caída tolerada respecto del AUC de referencia
LOTES_CONSECUTIVOS = 2    # lotes seguidos bajo el umbral para disparar la alarma
