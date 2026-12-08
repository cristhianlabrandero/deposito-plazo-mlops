# Depósito a plazo: del entrenamiento a un despliegue reproducible y observable

Modelo que estima la probabilidad de que un cliente de un banco contrate un **depósito a plazo** después de una campaña de marketing telefónico, con todo el ciclo de MLOps alrededor:

- **Git + DVC**: código en Git; datos y pipeline (`dvc.yaml`) versionados con DVC.
- **MLflow**: seguimiento de 6 experimentos, Model Registry con dos versiones y alias `@produccion`.
- **Docker**: imagen propia con la API (FastAPI), la interfaz web y el modelo exportado del registro.
- **Kubernetes**: Deployment con 3 réplicas, probes de salud, Service con balanceo de carga.
- **Monitoreo**: pruebas automatizadas de **data drift** (KS y PSI) y **concept drift** (ROC AUC por lote).

Dataset: *Bank Marketing* (Moro, Cortez y Rita, 2014), disponible en UCI y Kaggle. 41.188 registros, 19 variables de entrada utilizadas, sin datos personales identificables.

![Arquitectura](docs/arquitectura.png)

---

## Requisitos

- Python **3.12** (las versiones fijadas de numpy y scipy no tienen soporte para 3.11).
- Docker Desktop con Kubernetes activado (modo **kubeadm** recomendado).
- Git (DVC se instala con `requirements.txt`).

## 1. Entorno

```powershell
git clone <url-del-repositorio>
cd deposito-plazo-mlops
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Fase 1: datos con DVC, experimentos y registro con MLflow

### Primera vez: inicializar Git y DVC

```powershell
git init
dvc init
dvc remote add -d almacen ../dvc-almacen       # almacén local de DVC, fuera del repositorio
dvc config core.autostage true                  # DVC agrega a Git sus punteros automáticamente
dvc import-url https://raw.githubusercontent.com/mesfind/datasets/master/banking.csv datos/bank_marketing.csv
dvc repro                                       # preparar -> validar -> entrenar
dvc push                                        # sube los datos al almacén
git add .
git commit -m "data: versiona dataset Bank Marketing y pipeline con DVC"
git tag datos-v1
```

### Pipeline (`dvc.yaml`)

| Etapa | Comando | Salidas |
|---|---|---|
| `preparar` | `python src/preparar_datos.py` | `datos/referencia.csv`, `datos/prueba.csv` (versionados con DVC) |
| `validar` | `python src/validar_datos.py datos/referencia.csv` | — |
| `entrenar` | `entrenar.py` + `registrar_modelo.py` + `exportar_modelo.py` | `modelo/` (queda en Git para el CI/CD) |

`dvc repro` solo vuelve a ejecutar las etapas cuyas dependencias cambiaron; `dvc dag` muestra el grafo. Las etapas también pueden ejecutarse a mano con los scripts de `src/`.

### Clonar el repositorio en otro equipo

```powershell
git clone <url-del-repositorio>
cd deposito-plazo-mlops
dvc pull                                        # si hay acceso al almacén
# sin acceso al almacén: dvc update datos/bank_marketing.csv.dvc ; dvc repro
```

### Volver a una versión anterior de los datos

```powershell
git checkout datos-v1
dvc checkout
# ... trabajar con esa versión ...
git checkout main
dvc checkout
```

Interfaz de MLflow (en otra terminal, con el entorno activado):

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Abrir <http://localhost:5000>: experimento `deposito-plazo` (runs y comparación) y pestaña **Models** (`deposito-plazo`, versiones y alias).

Para volver a una versión anterior: `python src/registrar_modelo.py --version 1` y luego `python src/exportar_modelo.py`.

## 3. Fase 2: contenedor

```powershell
docker build -t deposito-plazo-api:1.0 .
docker run -d -p 8000:8000 --name deposito deposito-plazo-api:1.0
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/api/modelo
docker rm -f deposito
```

## 4. Fase 3: Kubernetes

```powershell
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
kubectl get pods -n deposito-plazo -o wide          # 3 réplicas Running
```

Interfaz web y API: <http://localhost:30080> (modo kubeadm). En modo kind: `kubectl port-forward -n deposito-plazo service/deposito-plazo-api 8080:80` y abrir <http://localhost:8080>.

Reparto de peticiones entre réplicas (desde dentro del clúster, cada petición abre una conexión nueva):

```powershell
kubectl run reparto -n deposito-plazo --rm -i --restart=Never --image=busybox:1.36 -- sh -c 'for i in $(seq 1 30); do wget -qO- http://deposito-plazo-api/health; echo; done'
```

Autorreparación (en una terminal se vigila el servicio, en otra se elimina un pod):

```powershell
kubectl run vigia -n deposito-plazo --rm -i --restart=Never --image=busybox:1.36 -- sh -c 'while true; do wget -qO- -T 2 http://deposito-plazo-api/health || echo FALLA; echo; sleep 1; done'
kubectl delete pod -n deposito-plazo <nombre-de-un-pod>
kubectl get pods -n deposito-plazo
```

Escalado:

```powershell
kubectl scale deployment deposito-plazo-api -n deposito-plazo --replicas=5
kubectl get pods -n deposito-plazo
kubectl scale deployment deposito-plazo-api -n deposito-plazo --replicas=3
```

Limpieza: `kubectl delete namespace deposito-plazo`.

## 5. Fase 4: drift

```powershell
python src/data_drift.py normal              # mismo origen: ESTADO VERDE (código 0)
python src/data_drift.py derivado            # drift inyectado: ESTADO ROJO (código 1)
python src/concept_drift.py sin_cambio       # sin alarma
python src/concept_drift.py con_cambio       # alarma: REENTRENAR + gráfica en reportes/
python src/calibrar_umbrales.py              # justifica los umbrales con datos
pytest -v                                    # 23 pruebas: datos, modelo, drift y API
```

Cada revisión de drift queda registrada como un run del experimento `deposito-plazo-monitoreo` en MLflow.

---

## Estructura

```
deposito-plazo-mlops/
├── datos/                       # CSV versionados con DVC (en Git solo los punteros)
│   ├── bank_marketing.csv.dvc   # puntero al dataset original y su URL de origen
│   ├── referencia.csv           # 80 %: entrenamiento y baseline de drift
│   └── prueba.csv               # 20 %: evaluación y lotes simulados
├── dvc.yaml                     # pipeline: preparar -> validar -> entrenar
├── dvc.lock                     # hashes exactos de datos, código y salidas de cada etapa
├── src/
│   ├── config.py                # columnas, semilla, nombres de MLflow y umbrales
│   ├── preparar_datos.py        # limpieza y división train/test
│   ├── validar_datos.py         # verificación de columnas, vacíos y rangos
│   ├── entrenar.py              # 6 configuraciones registradas en MLflow
│   ├── registrar_modelo.py      # Model Registry y alias @produccion
│   ├── exportar_modelo.py       # exporta la versión de producción para la imagen
│   ├── app.py                   # API FastAPI + interfaz web
│   ├── simular_lotes.py         # lotes normales, derivados y con cambio de concepto
│   ├── data_drift.py            # KS (numéricas) y PSI (categóricas)
│   ├── concept_drift.py         # ROC AUC por lote y criterio de reentrenamiento
│   └── calibrar_umbrales.py     # tasa de falsas alarmas de cada umbral
├── modelo/                      # versión de producción exportada + registro.json
├── frontend/index.html          # interfaz web que consume la API
├── k8s/                         # namespace, deployment (3 réplicas) y service
├── tests/                       # pytest
├── reportes/                    # resultados de drift y gráficas
├── docs/                        # arquitectura
├── Dockerfile
├── requirements.txt             # entrenamiento, monitoreo y pruebas
├── requirements-api.txt         # solo lo que necesita la imagen
└── .github/workflows/ci-cd.yml  # CI (datos con DVC + pruebas) y CD (imagen en ghcr.io)
```

## Decisiones principales

- **Git versiona el código y DVC los datos**: los CSV no entran al historial de Git; `dvc.lock` registra el hash exacto de cada archivo, de modo que cada commit identifica qué datos se usaron. El dataset se importa con `dvc import-url`, que guarda su URL de origen.

- **Se excluye `duration`**: la duración de la llamada solo se conoce después de llamar, por lo que usarla sería fuga de información.
- **Métrica principal ROC AUC**: solo el 11,3 % de los clientes contrata; la exactitud sería engañosa.
- **El modelo se consume por el alias `@produccion`**: `exportar_modelo.py` resuelve `models:/deposito-plazo@produccion` y deja en `modelo/registro.json` la versión y el run. La imagen no necesita un servidor de MLflow para arrancar, y `/api/modelo` informa qué versión y qué run se sirven. En desarrollo, la API también puede cargar el modelo directo del registro con `MODEL_URI=models:/deposito-plazo@produccion`.
- **Umbrales de drift justificados con datos**: `calibrar_umbrales.py` mide la tasa de falsas alarmas con lotes del mismo origen.
- **El nombre del pod en cada respuesta** permite demostrar el balanceo de carga.
