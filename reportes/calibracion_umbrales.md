# Calibración de umbrales

Lotes del mismo origen simulados: 200

## Data drift

| Indicador | Valor |
|---|---|
| falsas_alarmas_ks_alfa_0.05_sin_correccion | 0.0850 |
| falsas_alarmas_ks_bonferroni_0.0011 | 0.0000 |
| falsas_alarmas_psi_0.25 | 0.0000 |
| psi_maximo_observado_mismo_origen | 0.0119 |
| lotes_derivados_detectados | 20/20 |

## Concept drift

| Indicador | Valor |
|---|---|
| auc_medio_lotes_mismo_origen | 0.8013 |
| desvio_estandar_auc | 0.0257 |
| caida_tolerada_en_desvios | 1.9452 |
| prob_un_lote_bajo_umbral | 0.0300 |
| prob_aprox_2_lotes_seguidos | 0.0009 |
