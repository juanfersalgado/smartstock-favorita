"""Lectura eficiente, validación y variables para la serie diaria de Favorita.

Alcance: predicción de ventas de un día siguiente para una tienda/familia.
No se infieren ventas en fechas que están ausentes del archivo original.
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_CSV = RAIZ / "datalake" / "raw" / "train.csv"
TIENDA = 1
FAMILIA = "GROCERY I"
INICIO = "2016-01-01"
FIN = "2017-08-15"

FEATURES = [
    "onpromotion", "dia_semana", "mes", "dia_anio", "fin_semana",
    "ventas_lag_1", "ventas_lag_7", "ventas_lag_14", "media_7_previa",
]
OBJETIVO = "sales"


def cargar_serie(ruta=RUTA_CSV, tienda=TIENDA, familia=FAMILIA,
                 inicio=INICIO, fin=FIN, chunksize=100_000):
    """Lee por bloques el CSV grande, conservando una tienda y familia.

    Devuelve exclusivamente fechas existentes en el archivo, sin rellenar huecos
    con ceros. La variable `sales` es ventas registradas, no demanda no observada.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No encontré {ruta}. Descarga train.csv del concurso de Kaggle "
            "Store Sales - Time Series Forecasting y colócalo en datalake/raw/."
        )
    columnas = ["date", "store_nbr", "family", "sales", "onpromotion"]
    seleccion = []
    for bloque in pd.read_csv(ruta, usecols=columnas, chunksize=chunksize):
        mascara = (bloque["store_nbr"] == tienda) & (bloque["family"] == familia)
        if mascara.any():
            seleccion.append(bloque.loc[mascara, ["date", "sales", "onpromotion"]].copy())
    if not seleccion:
        raise ValueError(f"No encontré datos de tienda={tienda}, familia={familia!r}.")
    serie = pd.concat(seleccion, ignore_index=True)
    serie["fecha"] = pd.to_datetime(serie.pop("date"), errors="coerce")
    if serie["fecha"].isna().any():
        raise ValueError("Hay fechas ilegibles en train.csv: revisar fuente.")
    serie = serie.loc[serie["fecha"].between(pd.Timestamp(inicio), pd.Timestamp(fin))]
    serie = serie.sort_values("fecha").reset_index(drop=True)
    if serie.empty:
        raise ValueError("No hay registros en las fechas elegidas.")
    if serie["fecha"].duplicated().any():
        raise ValueError("Se encontraron fechas repetidas para tienda/familia.")
    if serie[["sales", "onpromotion"]].isna().any().any():
        raise ValueError("Hay sales u onpromotion faltantes en la serie seleccionada.")
    return serie[["fecha", "sales", "onpromotion"]].copy()


def preparar_variables(serie):
    """Crea predictores temporales sin usar el objetivo del día a predecir.

    Los rezagos se calculan por *día calendario*; los días no observados
    siguen como NaN y las filas sin histórico suficiente se eliminan.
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
    tabla = tabla.reset_index().rename(columns={"index": "fecha"})
    incompletas = int(tabla[[OBJETIVO, *FEATURES]].isna().any(axis=1).sum())
    tabla = tabla.dropna(subset=[OBJETIVO, *FEATURES]).copy()
    if tabla.empty:
        raise ValueError("No hay filas modelables tras crear rezagos.")
    tabla["tienda"] = TIENDA
    tabla["familia"] = FAMILIA
    return tabla.reset_index(drop=True), incompletas


def dividir_temporal(datos, fin_train="2017-05-31", fin_valid="2017-06-30"):
    """Train <= mayo, validación junio, prueba julio-agosto de 2017."""
    tabla = datos.sort_values("fecha").copy()
    tabla["fecha"] = pd.to_datetime(tabla["fecha"])
    entrenamiento = tabla.loc[tabla["fecha"] <= pd.Timestamp(fin_train)].copy()
    validacion = tabla.loc[tabla["fecha"].between(
        pd.Timestamp(fin_train) + pd.Timedelta(days=1), pd.Timestamp(fin_valid))].copy()
    prueba = tabla.loc[tabla["fecha"] > pd.Timestamp(fin_valid)].copy()
    if min(map(len,(entrenamiento,validacion,prueba))) < 15:
        raise ValueError("Algún período tiene menos de 15 observaciones; revisa fechas.")
    return entrenamiento, validacion, prueba


def entrada_siguiente_dia(serie, en_promocion=0):
    """Características para mañana desde los últimos 14 días conocidos.

    Se asume que el indicador de promociones de mañana es conocido o se
    proporciona como escenario; por defecto se supone sin promoción.
    """
    temporal = serie.sort_values("fecha").set_index("fecha")["sales"].asfreq("D")
    fecha = temporal.index.max() + pd.Timedelta(days=1)
    ultimos = temporal.loc[fecha-pd.Timedelta(days=14):fecha-pd.Timedelta(days=1)]
    if len(ultimos) != 14 or ultimos.isna().any():
        raise ValueError("No hay 14 días anteriores completos para el ejemplo de pronóstico.")
    predictores = {
        "onpromotion": float(en_promocion),
        "dia_semana": fecha.dayofweek,
        "mes": fecha.month,
        "dia_anio": fecha.dayofyear,
        "fin_semana": int(fecha.dayofweek >= 5),
        "ventas_lag_1": float(temporal.loc[fecha-pd.Timedelta(days=1)]),
        "ventas_lag_7": float(temporal.loc[fecha-pd.Timedelta(days=7)]),
        "ventas_lag_14": float(temporal.loc[fecha-pd.Timedelta(days=14)]),
        "media_7_previa": float(ultimos.iloc[-7:].mean()),
    }
    return fecha, pd.DataFrame([predictores], columns=FEATURES)
