"""Justifica los umbrales de drift con datos: ¿cuántas falsas alarmas producen?

Uso: python src/calibrar_umbrales.py
Genera muchos lotes del MISMO origen que el entrenamiento (donde no hay drift)
y mide con qué frecuencia cada umbral daría una alarma. Un buen umbral casi no
alarma con estos lotes y sí alarma con los lotes derivados.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

import config
from concept_drift import cargar_modelo_produccion
from data_drift import psi, revisar
from simular_lotes import lote_derivado

REPETICIONES = 200


def calibrar_data_drift(referencia, prueba):
    rng = np.random.default_rng(config.SEMILLA)
    alarmas_sin_correccion = alarmas_bonferroni = alarmas_psi = 0
    psi_maximos = []
    for _ in range(REPETICIONES):
        lote = prueba.sample(n=config.TAMANO_LOTE, random_state=int(rng.integers(1e9)))
        p_valores = [ks_2samp(referencia[v], lote[v]).pvalue for v in config.VARIABLES_NUMERICAS]
        psis = [psi(referencia[v], lote[v]) for v in config.VARIABLES_CATEGORICAS]
        alarmas_sin_correccion += min(p_valores) < 0.05
        alarmas_bonferroni += min(p_valores) < config.ALFA_KS
        alarmas_psi += max(psis) > config.PSI_ALERTA
        psi_maximos.append(max(psis))
    derivados = [revisar(referencia, lote_derivado(semilla=s)) for s in range(20)]
    detectados = sum((t["estado"] == "rojo").any() for t in derivados)
    return {
        "falsas_alarmas_ks_alfa_0.05_sin_correccion": alarmas_sin_correccion / REPETICIONES,
        f"falsas_alarmas_ks_bonferroni_{config.ALFA_KS:.4f}": alarmas_bonferroni / REPETICIONES,
        f"falsas_alarmas_psi_{config.PSI_ALERTA}": alarmas_psi / REPETICIONES,
        "psi_maximo_observado_mismo_origen": max(psi_maximos),
        "lotes_derivados_detectados": f"{detectados}/20",
    }


def calibrar_concept_drift(prueba, modelo, auc_referencia):
    rng = np.random.default_rng(config.SEMILLA)
    aucs = []
    for _ in range(REPETICIONES):
        lote = prueba.sample(n=config.TAMANO_LOTE_CONCEPTO, random_state=int(rng.integers(1e9)))
        aucs.append(roc_auc_score(lote[config.OBJETIVO], modelo.predict_proba(lote[config.VARIABLES])[:, 1]))
    aucs = np.array(aucs)
    umbral = auc_referencia - config.CAIDA_AUC_MAXIMA
    p_un_lote = float((aucs < umbral).mean())
    return {
        "auc_medio_lotes_mismo_origen": float(aucs.mean()),
        "desvio_estandar_auc": float(aucs.std()),
        "caida_tolerada_en_desvios": config.CAIDA_AUC_MAXIMA / float(aucs.std()),
        "prob_un_lote_bajo_umbral": p_un_lote,
        "prob_aprox_2_lotes_seguidos": p_un_lote ** 2,
    }


if __name__ == "__main__":
    referencia = pd.read_csv(config.DATOS_REFERENCIA)
    prueba = pd.read_csv(config.DATOS_PRUEBA)
    modelo, registro = cargar_modelo_produccion()

    lineas = ["# Calibración de umbrales", "", f"Lotes del mismo origen simulados: {REPETICIONES}", "",
              "## Data drift", "", "| Indicador | Valor |", "|---|---|"]
    for clave, valor in calibrar_data_drift(referencia, prueba).items():
        lineas.append(f"| {clave} | {valor:.4f} |" if isinstance(valor, float) else f"| {clave} | {valor} |")
    lineas += ["", "## Concept drift", "", "| Indicador | Valor |", "|---|---|"]
    for clave, valor in calibrar_concept_drift(prueba, modelo, registro["metricas"]["roc_auc"]).items():
        lineas.append(f"| {clave} | {valor:.4f} |")

    texto = "\n".join(lineas)
    print(texto)
    config.RAIZ.joinpath("reportes").mkdir(exist_ok=True)
    (config.RAIZ / "reportes" / "calibracion_umbrales.md").write_text(texto + "\n", encoding="utf-8")
