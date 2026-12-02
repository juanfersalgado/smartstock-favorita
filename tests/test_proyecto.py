import numpy as np
import pandas as pd
from src.datos import cargar_serie, preparar_variables, dividir_temporal, entrada_siguiente_dia, FEATURES
from src.modelo import crear_modelos, medir, predecir_no_negativo


def datos_ejemplo():
    fechas = pd.date_range("2016-01-01", "2017-08-15", freq="D")
    x = np.arange(len(fechas))
    ventas = np.maximum(0, 35 + x * 0.02 + 7 * np.sin(x / 7) + (x % 7 == 5) * 5)
    return pd.DataFrame({"fecha": fechas, "sales": ventas, "onpromotion": (x % 20 == 0).astype(int)})


def test_features_sin_fuga_futura():
    serie = datos_ejemplo()
    datos, _ = preparar_variables(serie)
    fila = datos.iloc[0]
    fecha = fila["fecha"]
    ventas = serie.set_index("fecha")["sales"]
    assert fila["ventas_lag_1"] == ventas.loc[fecha - pd.Timedelta(days=1)]
    assert fila["ventas_lag_7"] == ventas.loc[fecha - pd.Timedelta(days=7)]
    assert np.isclose(fila["media_7_previa"], ventas.loc[fecha-pd.Timedelta(days=7):fecha-pd.Timedelta(days=1)].mean())


def test_entrenamiento_y_evaluacion():
    tabla, _ = preparar_variables(datos_ejemplo())
    train, valid, test = dividir_temporal(tabla)
    assert train["fecha"].max() < valid["fecha"].min() < test["fecha"].min()
    for nombre, modelo in crear_modelos().items():
        modelo.fit(train[FEATURES], train["sales"])
        pred = predecir_no_negativo(modelo, valid[FEATURES])
        assert np.isfinite(pred).all()
        assert np.isfinite(list(medir(valid["sales"], pred).values())).all()


def test_siguiente_dia():
    fecha, X = entrada_siguiente_dia(datos_ejemplo())
    assert fecha == pd.Timestamp("2017-08-16")
    assert list(X.columns) == FEATURES


def test_lectura_por_bloques(tmp_path):
    datos = datos_ejemplo()
    csv = tmp_path / "train.csv"
    filas = datos.rename(columns={"fecha": "date"}).assign(store_nbr=1, family="GROCERY I")
    filas.to_csv(csv, index=False)
    resultado = cargar_serie(csv, chunksize=50)
    assert len(resultado) == len(datos)
    assert resultado["fecha"].min() == pd.Timestamp("2016-01-01")
