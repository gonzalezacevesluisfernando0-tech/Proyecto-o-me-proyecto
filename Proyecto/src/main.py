"""Punto de entrada: ejecuta el pipeline completo del proyecto."""
import json
from .carga_datos import obtener_rutas, cargar_datos, diagnostico_inicial
from .limpieza import limpiar_datos
from .analisis import ejecutar_analisis
from .visualizaciones import generar_graficas


def main():
    raiz, ruta_datos, resultados = obtener_rutas()
    estadisticas_dir = resultados / "estadisticas"
    graficas_dir = resultados / "graficas"
    procesados_dir = raiz / "datos" / "procesados"
    for carpeta in [resultados, estadisticas_dir, graficas_dir, procesados_dir]:
        carpeta.mkdir(parents=True, exist_ok=True)

    print("1. Cargando dataset...")
    df = cargar_datos(ruta_datos)
    diagnostico = diagnostico_inicial(df)
    print(f"   {diagnostico['filas']} registros | {diagnostico['columnas']} columnas | {diagnostico['paises']} países")

    print("2. Limpiando y documentando...")
    limpio, bitacora = limpiar_datos(df)
    limpio.to_csv(procesados_dir / "world_happiness_limpio.csv", index=False)
    with open(estadisticas_dir / "diagnostico_inicial.json", "w", encoding="utf-8") as archivo:
        json.dump(diagnostico, archivo, indent=2, ensure_ascii=False)
    with open(estadisticas_dir / "bitacora_limpieza.json", "w", encoding="utf-8") as archivo:
        json.dump(bitacora, archivo, indent=2, ensure_ascii=False)

    print("3. Ejecutando análisis estadístico...")
    analisis = ejecutar_analisis(limpio, estadisticas_dir)
    with open(estadisticas_dir / "resultados.json", "w", encoding="utf-8") as archivo:
        json.dump(analisis["resultados"], archivo, indent=2, ensure_ascii=False)

    print("4. Generando visualizaciones Matplotlib y Seaborn...")
    graficas = generar_graficas(limpio, analisis, graficas_dir)

    print("\nPIPELINE TERMINADO")
    print(f"Resultados: {resultados}")
    print(f"Gráficas generadas: {len(graficas)}")
    for nombre in graficas:
        print(f" - {nombre}")
    print("\nResumen principal:")
    print(json.dumps(analisis["resultados"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
