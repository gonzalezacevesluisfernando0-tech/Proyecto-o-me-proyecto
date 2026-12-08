"""Carga y validación inicial del World Happiness Report."""
from pathlib import Path
import pandas as pd

COLUMNAS_REQUERIDAS = [
    "Country name", "Year", "Life Ladder", "Log GDP per capita",
    "Social support", "Healthy life expectancy at birth",
    "Freedom to make life choices", "Generosity",
    "Perceptions of corruption", "Positive affect", "Negative affect",
    "Confidence in national government",
]


def obtener_rutas():
    """Obtiene rutas a partir de la raíz del repositorio, no del directorio actual."""
    raiz = Path(__file__).resolve().parents[1]
    datos = raiz / "datos" / "World Happiness Report 2005-2021.csv"
    resultados = raiz / "resultados"
    return raiz, datos, resultados


def cargar_datos(ruta):
    """Lee el CSV y valida columnas, tipos y estructura básica."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el CSV en: {ruta}\n"
            "Colócalo en datos/ con el nombre exacto indicado en el README."
        )

    df = pd.read_csv(ruta)
    faltantes = [col for col in COLUMNAS_REQUERIDAS if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {faltantes}")

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    return df


def diagnostico_inicial(df):
    """Devuelve un resumen de calidad y dimensiones del dataset."""
    return {
        "filas": int(df.shape[0]),
        "columnas": int(df.shape[1]),
        "paises": int(df["Country name"].nunique()),
        "anio_minimo": int(df["Year"].min()),
        "anio_maximo": int(df["Year"].max()),
        "duplicados_completos": int(df.duplicated().sum()),
        "duplicados_pais_anio": int(df.duplicated(["Country name", "Year"]).sum()),
        "nulos_por_columna": {k: int(v) for k, v in df.isna().sum().items()},
    }
