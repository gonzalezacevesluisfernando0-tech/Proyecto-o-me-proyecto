"""Estadística descriptiva, agrupaciones, panel temporal y correlaciones."""
import numpy as np
import pandas as pd
from .limpieza import limites_iqr

PAIS = "Country name"
ANIO = "Year"
FELICIDAD = "Life Ladder"
VARIABLES = [
    "Life Ladder", "Log GDP per capita", "Social support",
    "Healthy life expectancy at birth", "Freedom to make life choices",
    "Generosity", "Perceptions of corruption", "Positive affect",
    "Negative affect", "Confidence in national government",
]


def ejecutar_analisis(df, carpeta_resultados):
    carpeta_resultados.mkdir(parents=True, exist_ok=True)
    estadisticas = df[VARIABLES].describe().T
    estadisticas["mediana"] = df[VARIABLES].median()
    estadisticas["rango"] = df[VARIABLES].max() - df[VARIABLES].min()
    estadisticas["varianza"] = df[VARIABLES].var()
    estadisticas["sesgo"] = df[VARIABLES].skew()
    estadisticas["curtosis"] = df[VARIABLES].kurt()
    estadisticas.round(4).to_csv(carpeta_resultados / "estadistica_descriptiva.csv")

    por_anio = df.groupby(ANIO).agg(
        paises=(PAIS, "nunique"),
        felicidad_media=(FELICIDAD, "mean"),
        felicidad_mediana=(FELICIDAD, "median"),
        desviacion_felicidad=(FELICIDAD, "std"),
    )
    por_anio.to_csv(carpeta_resultados / "resumen_por_anio.csv")

    
    # Correlaciones de Pearson y Spearman.
    correlacion_pearson = df[VARIABLES].corr(method="pearson")
    correlacion_spearman = df[VARIABLES].corr(method="spearman")

    correlacion_pearson.to_csv(
        carpeta_resultados / "correlacion_pearson.csv"
    )
    correlacion_spearman.to_csv(
        carpeta_resultados / "correlacion_spearman.csv"
    )

    # Número de observaciones disponibles para cada par de variables.
    datos_validos = df[VARIABLES].notna().astype(int)
    conteo_correlaciones = datos_validos.T.dot(datos_validos)

    conteo_correlaciones.to_csv(
        carpeta_resultados / "conteo_correlaciones.csv"
    )


    # Panel balanceado: únicamente países observados en los tres años.
    periodo = df[df[ANIO].isin([2019, 2020, 2021])]
    conteo = periodo.groupby(PAIS)[ANIO].nunique()
    paises_comunes = conteo[conteo == 3].index
    panel = periodo[periodo[PAIS].isin(paises_comunes)].copy()
    panel.to_csv(carpeta_resultados / "panel_2019_2021.csv", index=False)

    ancho = panel.pivot(index=PAIS, columns=ANIO, values=FELICIDAD)
    cambios = pd.DataFrame(index=ancho.index)
    cambios["Cambio 2019-2020"] = ancho[2020] - ancho[2019]
    cambios["Cambio 2020-2021"] = ancho[2021] - ancho[2020]
    cambios.to_csv(carpeta_resultados / "cambios_por_pais.csv")

    cambios_variables = []
    for variable in VARIABLES[1:]:
        tabla = panel.pivot(index=PAIS, columns=ANIO, values=variable)
        if 2019 in tabla and 2020 in tabla:
            dif = tabla[2020] - tabla[2019]
            cambios_variables.append({
                "variable": variable,
                "correlacion_pearson_con_cambio_felicidad": dif.corr(cambios["Cambio 2019-2020"]),
                "correlacion_spearman_con_cambio_felicidad": dif.corr(cambios["Cambio 2019-2020"], method="spearman"),
                "n": int(pd.concat([dif, cambios["Cambio 2019-2020"]], axis=1).dropna().shape[0]),
            })
    pd.DataFrame(cambios_variables).to_csv(carpeta_resultados / "correlacion_cambios.csv", index=False)

    outliers = limites_iqr(df["Healthy life expectancy at birth"])
    resultados = {
        "registros": int(len(df)),
        "paises": int(df[PAIS].nunique()),
        "periodo": [int(df[ANIO].min()), int(df[ANIO].max())],
        "paises_panel_2019_2021": int(len(paises_comunes)),
        "promedio_felicidad_panel": {str(int(a)): round(float(ancho[a].mean()), 4) for a in [2019, 2020, 2021]},
        "cambio_medio_panel_2019_2020": round(float(cambios["Cambio 2019-2020"].mean()), 4),
        "paises_con_caida_2019_2020": int((cambios["Cambio 2019-2020"] < 0).sum()),
        "paises_con_aumento_2019_2020": int((cambios["Cambio 2019-2020"] > 0).sum()),
        "outliers_esperanza_vida_iqr": outliers,
        "nota_interpretacion": "Las asociaciones y cambios observados no demuestran causalidad.",
    }
    return {
        "estadisticas": estadisticas,
        "por_anio": por_anio,
        "pearson": correlacion_pearson,
        "spearman": correlacion_spearman,
        "conteo_correlaciones": conteo_correlaciones,
        "panel": panel,
        "cambios": cambios,
        "resultados": resultados,
        
        
    }
