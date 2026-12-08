"""Visualizaciones con Matplotlib y Seaborn, guardadas en resultados/graficas."""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set_theme(style="whitegrid", context="notebook")

def clasificar_ingresos(df, limites=None):
    """Clasifica el PIB per cápita usando límites comunes."""
    if limites is None:
        _, limites = pd.qcut(
            df["Log GDP per capita"].dropna(),
            q=3,
            retbins=True,
            duplicates="drop"
        )

    if len(limites) != 4:
        raise ValueError(
            "No fue posible construir exactamente tres grupos de ingreso."
        )

    resultado = df.copy()

    resultado["Grupo de ingreso"] = pd.cut(
        resultado["Log GDP per capita"],
        bins=limites,
        labels=["Ingreso bajo", "Ingreso medio", "Ingreso alto"],
        include_lowest=True
    )

    return resultado, limites




def generar_graficas(df, analisis, carpeta):
    carpeta.mkdir(parents=True, exist_ok=True)
    guardadas = []

    def guardar(fig, nombre):
        ruta = carpeta / nombre
        fig.savefig(ruta, dpi=180, bbox_inches="tight")
        plt.close(fig)
        guardadas.append(nombre)

    # Cobertura de países por año.
    cobertura = df.groupby("Year")["Country name"].nunique()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(cobertura.index, cobertura.values)
    ax.set(title="Cobertura del estudio por año", xlabel="Año", ylabel="Países observados")
    ax.tick_params(axis="x", rotation=45)
    guardar(fig, "fig1_paises_por_anio.png")

    # Evolución del promedio con muestra completa y panel balanceado.
    promedio = df.groupby("Year")["Life Ladder"].mean()
    panel = analisis["panel"]
    promedio_panel = panel.groupby("Year")["Life Ladder"].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(promedio.index, promedio.values, marker="o", label="Todos los países disponibles")
    ax.plot(promedio_panel.index, promedio_panel.values, marker="s", label="Panel común 2019-2021")
    ax.set(title="Promedio de Life Ladder: muestra disponible y panel común", xlabel="Año", ylabel="Life Ladder (0-10)")
    ax.legend()
    guardar(fig, "fig2_promedio_y_panel.png")

    # Distribución de cambios 2019-2020.
    cambios = analisis["cambios"]["Cambio 2019-2020"].dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(cambios, bins=20, kde=True, color="steelblue", ax=ax)
    ax.axvline(0, color="black", linestyle="--")
    ax.set(title="Distribución del cambio de felicidad por país (2019-2020)", xlabel="Cambio en Life Ladder", ylabel="Número de países")
    guardar(fig, "fig3_distribucion_cambios.png")

    # Afecto positivo y negativo por año.
    afecto = df.groupby("Year")[["Positive affect", "Negative affect"]].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(afecto.index, afecto["Positive affect"], marker="o", label="Afecto positivo")
    ax.plot(afecto.index, afecto["Negative affect"], marker="o", label="Afecto negativo")
    ax.set(title="Evolución de las emociones reportadas", xlabel="Año", ylabel="Promedio")
    ax.legend()
    guardar(fig, "fig4_emociones.png")

    # Cambios por terciles de ingreso, solo países del panel.
    df_clasificado, limites_ingreso = clasificar_ingresos(df)
    panel_copia, _ = clasificar_ingresos(panel, limites_ingreso)

    ingreso = panel_copia.groupby(
        ["Year", "Grupo de ingreso"],
        observed=False
    )["Life Ladder"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.lineplot(
        data=ingreso,
        x="Year",
        y="Life Ladder",
        hue="Grupo de ingreso",
        marker="o",
        ax=ax
    )

    # Mostrar únicamente los tres años analizados.
    ax.set_xticks([2019, 2020, 2021])
    ax.set_xticklabels(["2019", "2020", "2021"])

    ax.set(
        title="Satisfacción con la vida por grupo de ingreso",
        xlabel="Año",
        ylabel="Life Ladder (0-10)"
    )

    
    guardar(fig, "fig5_felicidad_por_ingreso.png")

    # Heatmap Seaborn obligatorio.
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(analisis["pearson"], annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Heatmap de correlaciones de Pearson")
    guardar(fig, "fig6_heatmap_seaborn.png")

    # Relación entre apoyo social y felicidad.
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.regplot(data=df, x="Social support", y="Life Ladder", scatter_kws={"alpha": 0.25, "s": 18}, line_kws={"color": "red"}, ax=ax)
    ax.set(title="Relación entre apoyo social y satisfacción con la vida", xlabel="Apoyo social", ylabel="Life Ladder (0-10)")
    guardar(fig, "fig7_apoyo_social_felicidad.png")

    # México frente al promedio del panel.
    mexico = panel[panel["Country name"] == "Mexico"].groupby("Year")["Life Ladder"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(promedio_panel.index, promedio_panel.values, marker="o", label="Promedio del panel")
    if not mexico.empty:
        ax.plot(mexico.index, mexico.values, marker="s", label="México")
    ax.set_xticks([2019, 2020, 2021])
    ax.set_xticklabels(["2019", "2020", "2021"])
    ax.set(title="México frente al promedio de países comparables", xlabel="Año", ylabel="Life Ladder (0-10)")
    ax.legend()
    guardar(fig, "fig8_mexico_panel.png")

    # Pairplot Seaborn obligatorio. Muestra reproducible para evitar saturación.
    columnas_pair = ["Life Ladder", "Log GDP per capita", "Social support", "Freedom to make life choices", "Positive affect"]
    muestra = df[columnas_pair].dropna().sample(n=min(500, len(df[columnas_pair].dropna())), random_state=21)
    g = sns.pairplot(muestra, corner=True, diag_kind="hist", diag_kws={"color": "steelblue"}, plot_kws={"alpha": 0.35, "s": 18})
    g.fig.suptitle("Pairplot de indicadores asociados con Life Ladder", y=1.02)
    ruta = carpeta / "fig9_pairplot.png"
    g.fig.savefig(ruta, dpi=160, bbox_inches="tight")
    plt.close(g.fig)
    guardadas.append(ruta.name)

    # Catplot Seaborn obligatorio: felicidad por tercil de PIB y periodo.
    cat, _ = clasificar_ingresos(df)
    cat = cat[["Year", "Life Ladder", "Grupo de ingreso"]].dropna().copy() 
    cat["Periodo"] = pd.cut(cat["Year"], bins=[2004, 2018, 2019, 2021], labels=["2005-2018", "2019", "2020-2021"])
    g2 = sns.catplot(data=cat, x="Grupo de ingreso", y="Life Ladder", hue="Periodo", kind="box", height=5, aspect=1.5)
    g2.fig.suptitle(
    "Distribución de Life Ladder por grupo de ingreso y periodo",
    y=1.03
    )
    g2.set_axis_labels("Grupo de ingreso", "Life Ladder (0-10)")
    ruta = carpeta / "fig10_catplot_ingreso_periodo.png"
    g2.fig.savefig(ruta, dpi=160, bbox_inches="tight")
    plt.close(g2.fig)
    guardadas.append(ruta.name)

    return guardadas
