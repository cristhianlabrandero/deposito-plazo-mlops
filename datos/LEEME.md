# Datos

Los archivos CSV de esta carpeta están versionados con **DVC**, no con Git.
En Git solo quedan los punteros (`bank_marketing.csv.dvc` y `dvc.lock`).

| Archivo | Origen |
|---|---|
| `bank_marketing.csv` | Dataset Bank Marketing (Moro, Cortez y Rita, 2014; UCI y Kaggle), versión `bank-additional-full` con 41.188 registros. Se importa con `dvc import-url`, que registra la URL de origen y su checksum. |
| `referencia.csv` | Etapa `preparar` de `dvc.yaml`: 80 % estratificado, semilla 42. Entrenamiento y baseline de drift. |
| `prueba.csv` | Etapa `preparar` de `dvc.yaml`: 20 % estratificado, semilla 42. Evaluación y lotes simulados. |

Para obtenerlos en un clon nuevo del repositorio:

- Con acceso al almacén de DVC: `dvc pull`
- Sin acceso al almacén: `dvc update datos/bank_marketing.csv.dvc` y luego `dvc repro`
