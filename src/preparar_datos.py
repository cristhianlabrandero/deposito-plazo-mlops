"""Prepara los datos: limpia el dataset original y lo divide en referencia y prueba.

Uso: python src/preparar_datos.py
- Quita la columna 'duration', que no se conoce antes de llamar al cliente.
- Divide 80 % / 20 % de forma estratificada por la variable objetivo, con semilla fija.
- referencia.csv: entrenamiento del modelo y baseline para detectar data drift.
- prueba.csv: evaluación del modelo y fuente de los lotes simulados de producción.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def preparar(datos):
    """Devuelve (referencia, prueba) a partir del dataset original."""
    datos = datos.drop(columns=config.COLUMNAS_EXCLUIDAS)
    datos = datos[config.VARIABLES + [config.OBJETIVO]]
    return train_test_split(
        datos,
        test_size=config.PROPORCION_PRUEBA,
        random_state=config.SEMILLA,
        stratify=datos[config.OBJETIVO],
    )


if __name__ == "__main__":
    original = pd.read_csv(config.DATOS_ORIGINALES)
    referencia, prueba = preparar(original)
    referencia.to_csv(config.DATOS_REFERENCIA, index=False)
    prueba.to_csv(config.DATOS_PRUEBA, index=False)
    print(f"Dataset original: {len(original)} filas, {original.shape[1] - 1} variables de entrada")
    print(f"Referencia: {len(referencia)} filas ({referencia[config.OBJETIVO].mean():.1%} contratan)")
    print(f"Prueba:     {len(prueba)} filas ({prueba[config.OBJETIVO].mean():.1%} contratan)")
