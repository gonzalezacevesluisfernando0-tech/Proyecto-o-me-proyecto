
"""Limpieza conservadora y documentación de valores atípicos."""
import pandas as pd


VARIABLE_OUTLIERS = "Healthy life expectancy at birth"


def limites_iqr(serie, factor=1.5):
    """Calcula los límites IQR e identifica valores atípicos."""
    valores = serie.dropna()

    q1 = valores.quantile(0.25)
    q3 = valores.quantile(0.75)
    iqr = q3 - q1

    limite_inferior = q1 - factor * iqr
    limite_superior = q3 + factor * iqr

    fuera = (valores < limite_inferior) | (valores > limite_superior)

    return {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "factor": float(factor),
        "limite_inferior": float(limite_inferior),
        "limite_superior": float(limite_superior),
        "cantidad_fuera": int(fuera.sum()),
    }


def limpiar_datos(df):
    """Limpia claves y tipos sin eliminar observaciones válidas."""
    limpio = df.copy()
    filas_iniciales = len(limpio)

    limpio["Country name"] = (
        limpio["Country name"].astype("string").str.strip()
    )
    limpio["Year"] = pd.to_numeric(
        limpio["Year"], errors="coerce"
    ).astype("Int64")

    duplicados = int(limpio.duplicated().sum())
    duplicados_clave = int(
        limpio.duplicated(["Country name", "Year"]).sum()
    )

    if duplicados:
        limpio = limpio.drop_duplicates()

    # Identificación de valores atípicos mediante IQR.
    resumen_iqr = limites_iqr(limpio[VARIABLE_OUTLIERS])

    q1 = resumen_iqr["q1"]
    q3 = resumen_iqr["q3"]
    inferior = resumen_iqr["limite_inferior"]
    superior = resumen_iqr["limite_superior"]

    mascara = (
        (limpio[VARIABLE_OUTLIERS] < inferior)
        | (limpio[VARIABLE_OUTLIERS] > superior)
    )

    registros_atipicos = limpio.loc[
        mascara,
        ["Country name", "Year", VARIABLE_OUTLIERS]
    ].sort_values(VARIABLE_OUTLIERS)

    registros_documentados = [
        {
            "pais": str(fila["Country name"]),
            "anio": int(fila["Year"]),
            "valor": float(fila[VARIABLE_OUTLIERS]),
        }
        for _, fila in registros_atipicos.iterrows()
    ]

    bitacora = {
        "filas_iniciales": int(filas_iniciales),
        "filas_finales": int(len(limpio)),
        "duplicados_completos_detectados": duplicados,
        "duplicados_pais_anio_detectados": duplicados_clave,
        "filas_eliminadas_por_duplicado_completo": int(
            filas_iniciales - len(limpio)
        ),
        "valores_nulos_conservados": {
            k: int(v) for k, v in limpio.isna().sum().items()
        },
        "decision_nulos": (
            "Se conservan; cada análisis utiliza las observaciones "
            "disponibles para sus variables."
        ),
        "analisis_outliers_iqr": {
            "variable": VARIABLE_OUTLIERS,
            **resumen_iqr,
            "registros_identificados": registros_documentados,
            "decision": (
                "Se conservan los valores atípicos. Se documentan "
                "para su revisión, sin eliminarlos ni modificarlos "
                "automáticamente."
            ),
        },
        "observacion_haiti": (
            "Los registros de Haití identificados como atípicos "
            "ya aparecen en el CSV original. Se conservan y se "
            "marcan para verificación con la fuente de origen."
        ),
    }

    return limpio, bitacora

