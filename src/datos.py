"""Preparación reproducible de ventas diarias de Corporación Favorita.

Alcance: tienda 1, familia GROCERY I, período 2015-01-01 a 2017-08-15.
Datos requeridos: datalake/raw/train.csv y datalake/raw/holidays_events.csv.
Predicción de ventas registradas a un día (con actualización diaria).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CSV = RAIZ / "datalake" / "raw" / "train.csv"
RUTA_FESTIVOS = RAIZ / "datalake" / "raw" / "holidays_events.csv"
TIENDA = 1
FAMILIA = "GROCERY I"
INICIO = "2015-01-01"  # Ampliación respecto al histórico que iniciaba en 2016
FIN = "2017-08-15"

# Mantenemos los nueve predictores originales y añadimos tres del calendario
# nacional, para que los notebooks 03 y 04 puedan reutilizar FEATURES.
FEATURES = [
    "onpromotion", "dia_semana", "mes", "dia_anio", "fin_semana",
    "ventas_lag_1", "ventas_lag_7", "ventas_lag_14", "media_7_previa",
    "festivo_nacional", "dia_previo_festivo", "dia_posterior_festivo",
]
OBJETIVO = "sales"


def cargar_serie(ruta=RUTA_CSV, tienda=TIENDA, familia=FAMILIA,
                 inicio=INICIO, fin=FIN, chunksize=100_000):
    """Carga eficientemente la serie elegida, conservando días ausentes como ausentes."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No encontré {ruta}. Coloca train.csv en datalake/raw/."
        )
    columnas = ["date", "store_nbr", "family", "sales", "onpromotion"]
    seleccion = []
    for bloque in pd.read_csv(ruta, usecols=columnas, chunksize=chunksize):
        mascara = (bloque["store_nbr"] == tienda) & (bloque["family"] == familia)
        if mascara.any():
            seleccion.append(bloque.loc[mascara, ["date", "sales", "onpromotion"]].copy())
    if not seleccion:
        raise ValueError(f"No existen datos de tienda={tienda}, familia={familia!r}.")
    serie = pd.concat(seleccion, ignore_index=True)
    serie["fecha"] = pd.to_datetime(serie.pop("date"), errors="coerce")
    if serie["fecha"].isna().any():
        raise ValueError("Hay fechas ilegibles en train.csv.")
    serie = serie.loc[serie["fecha"].between(pd.Timestamp(inicio), pd.Timestamp(fin))]
    serie = serie.sort_values("fecha").reset_index(drop=True)
    if serie.empty:
        raise ValueError("La selección de fechas no contiene observaciones.")
    if serie["fecha"].duplicated().any():
        raise ValueError("Hay fechas duplicadas para esta tienda y familia.")
    if serie[["sales", "onpromotion"]].isna().any().any():
        raise ValueError("Hay valores nulos de ventas o promociones en los registros observados.")
    if (serie["sales"] < 0).any():
        raise ValueError("Se detectaron ventas negativas en la serie seleccionada.")
    return serie[["fecha", "sales", "onpromotion"]].copy()


def cargar_festivos_nacionales(ruta=RUTA_FESTIVOS):
    """Devuelve fechas de festivos nacionales efectivamente celebrados.

    Filtra `locale=National` y tipos Holiday, Transfer, Additional y Bridge.
    Excluye los festivos movidos (`transferred=True`), los Work Day y Event.
    Los festivos regionales/locales NO se asignan indiscriminadamente a tienda 1.
    """
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No encontré {ruta}. Descarga holidays_events.csv de la MISMA "
            "competición de Kaggle y colócalo en datalake/raw/."
        )
    columnas = ["date", "type", "locale", "transferred"]
    calendario = pd.read_csv(ruta, usecols=columnas)
    calendario["fecha"] = pd.to_datetime(calendario["date"], errors="coerce").dt.normalize()
    if calendario["fecha"].isna().any():
        raise ValueError("Hay fechas ilegibles en holidays_events.csv.")

    # Compatible con 'True'/'False', valores booleanos o cadenas minúsculas.
    trasladado = (calendario["transferred"].astype("string")
                  .str.strip().str.casefold().eq("true").fillna(False))
    nacional = calendario["locale"].astype("string").str.strip().str.casefold().eq("national")
    celebrado = calendario["type"].astype("string").str.strip().str.casefold().isin(
        ["holiday", "transfer", "additional", "bridge"]
    )
    fechas = calendario.loc[nacional & celebrado & ~trasladado, "fecha"]
    return pd.DatetimeIndex(fechas.unique()).sort_values()


def _variables_festivos(fechas, festivos):
    """Indicadores conocidos por calendario, para cualquier índice de fechas."""
    fechas = pd.DatetimeIndex(fechas).normalize()
    return pd.DataFrame({
        "festivo_nacional": fechas.isin(festivos).astype(int),
        "dia_previo_festivo": (fechas + pd.Timedelta(days=1)).isin(festivos).astype(int),
        "dia_posterior_festivo": (fechas - pd.Timedelta(days=1)).isin(festivos).astype(int),
    }, index=fechas)


def preparar_variables(serie, ruta_festivos=RUTA_FESTIVOS):
    """Crea variables para pronóstico diario, sin utilizar ventas futuras.

    Los rezagos se calculan por día CALENDARIO, no por fila. No imputamos
    ceros en fechas sin registros; se descartan filas sin histórico completo.
    """
    tabla = (serie.sort_values("fecha")
             .set_index("fecha")[["sales", "onpromotion"]]
             .asfreq("D"))

    for dias in (1, 7, 14):
        tabla[f"ventas_lag_{dias}"] = tabla["sales"].shift(dias)
    tabla["media_7_previa"] = tabla["sales"].shift(1).rolling(7, min_periods=7).mean()

    tabla["dia_semana"] = tabla.index.dayofweek
    tabla["mes"] = tabla.index.month
    tabla["dia_anio"] = tabla.index.dayofyear
    tabla["fin_semana"] = (tabla.index.dayofweek >= 5).astype(int)

    festivos = cargar_festivos_nacionales(ruta_festivos)
    indicadores = _variables_festivos(tabla.index, festivos)
    for columna in indicadores:
        tabla[columna] = indicadores[columna]

    tabla = tabla.reset_index().rename(columns={"index": "fecha"})
    incompletas = int(tabla[[OBJETIVO, *FEATURES]].isna().any(axis=1).sum())
    tabla = tabla.dropna(subset=[OBJETIVO, *FEATURES]).copy()
    if tabla.empty:
        raise ValueError("No hay filas modelables después de crear los predictores.")
    tabla["tienda"] = TIENDA
    tabla["familia"] = FAMILIA
    return tabla.reset_index(drop=True), incompletas


def dividir_temporal(datos, fin_train="2017-05-31", fin_valid="2017-06-30"):
    """Entrenamiento hasta mayo de 2017, validación junio y prueba julio-agosto."""
    tabla = datos.sort_values("fecha").copy()
    tabla["fecha"] = pd.to_datetime(tabla["fecha"])
    entrenamiento = tabla.loc[tabla["fecha"] <= pd.Timestamp(fin_train)].copy()
    validacion = tabla.loc[tabla["fecha"].between(
        pd.Timestamp(fin_train) + pd.Timedelta(days=1), pd.Timestamp(fin_valid)
    )].copy()
    prueba = tabla.loc[tabla["fecha"] > pd.Timestamp(fin_valid)].copy()
    if min(map(len, (entrenamiento, validacion, prueba))) < 15:
        raise ValueError("Alguno de los tres períodos tiene menos de 15 días modelables.")
    return entrenamiento, validacion, prueba


def entrada_siguiente_dia(serie, en_promocion=0, ruta_festivos=RUTA_FESTIVOS):
    """Calcula EXACTAMENTE FEATURES para mañana desde ventas observadas hasta hoy.

    `en_promocion` es un escenario conocido de antemano; por defecto 0.
    """
    temporal = serie.sort_values("fecha").set_index("fecha")["sales"].asfreq("D")
    fecha = temporal.index.max() + pd.Timedelta(days=1)
    ultimos = temporal.loc[fecha - pd.Timedelta(days=14):fecha - pd.Timedelta(days=1)]
    if len(ultimos) != 14 or ultimos.isna().any():
        raise ValueError("Se requieren los 14 días anteriores completos para el pronóstico.")
    predictores = {
        "onpromotion": float(en_promocion),
        "dia_semana": int(fecha.dayofweek),
        "mes": int(fecha.month),
        "dia_anio": int(fecha.dayofyear),
        "fin_semana": int(fecha.dayofweek >= 5),
        "ventas_lag_1": float(temporal.loc[fecha-pd.Timedelta(days=1)]),
        "ventas_lag_7": float(temporal.loc[fecha-pd.Timedelta(days=7)]),
        "ventas_lag_14": float(temporal.loc[fecha-pd.Timedelta(days=14)]),
        "media_7_previa": float(ultimos.iloc[-7:].mean()),
    }
    calendario_nacional = cargar_festivos_nacionales(ruta_festivos)
    predictores.update(_variables_festivos(pd.DatetimeIndex([fecha]), calendario_nacional).iloc[0].to_dict())
    return fecha, pd.DataFrame([predictores], columns=FEATURES)
