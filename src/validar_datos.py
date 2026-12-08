"""Verifica que un archivo de datos tenga el formato que espera el modelo.

Uso: python src/validar_datos.py <archivo.csv>
Si encuentra problemas termina con código 1 y el pipeline se detiene.
"""
import sys

import pandas as pd

import config

MINIMO_FILAS = 100


def validar(datos, con_objetivo=True):
    """Devuelve la lista de problemas encontrados (vacía si todo está bien)."""
    esperadas = config.VARIABLES + ([config.OBJETIVO] if con_objetivo else [])
    faltantes = [c for c in esperadas if c not in datos.columns]
    if faltantes:
        return [f"faltan las columnas {faltantes}"]

    problemas = []
    if len(datos) < MINIMO_FILAS:
        problemas.append(f"hay {len(datos)} filas y se necesitan al menos {MINIMO_FILAS}")
    vacias = int(datos[esperadas].isna().sum().sum())
    if vacias:
        problemas.append(f"hay {vacias} celdas vacías")
    for columna in config.VARIABLES_NUMERICAS:
        if not pd.api.types.is_numeric_dtype(datos[columna]):
            problemas.append(f"la columna '{columna}' tiene valores que no son números")
    if not datos["age"].dropna().between(17, 100).all():
        problemas.append("hay edades fuera del rango de 17 a 100 años")
    if (datos["campaign"].dropna() < 1).any():
        problemas.append("hay valores de 'campaign' menores que 1")
    if con_objetivo and not datos[config.OBJETIVO].dropna().isin([0, 1]).all():
        problemas.append("la variable objetivo tiene valores distintos de 0 y 1")
    return problemas


if __name__ == "__main__":
    archivo = sys.argv[1] if len(sys.argv) > 1 else str(config.DATOS_REFERENCIA)
    problemas = validar(pd.read_csv(archivo))
    for problema in problemas:
        print(f"ERROR: {problema}")
    if problemas:
        sys.exit(1)
    print(f"OK: {archivo} pasó la validación")
