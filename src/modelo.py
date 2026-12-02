"""Línea base y dos algoritmos clásicos para regresión de ventas."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

SEMILLA = 42


class SemanaAnterior(BaseEstimator, RegressorMixin):
    """Predice el valor observado siete días antes (línea base estacional)."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.clip(np.asarray(X["ventas_lag_7"], dtype=float), 0, None)


def crear_modelos():
    return {
        "Semana anterior": SemanaAnterior(),
        "Ridge": Pipeline([
            ("escalado", StandardScaler()),
            ("ridge", Ridge(alpha=10.0)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=10, min_samples_leaf=3,
            random_state=SEMILLA, n_jobs=2
        ),
    }


def predecir_no_negativo(modelo, X):
    return np.clip(np.asarray(modelo.predict(X), dtype=float), 0, None)


def medir(y_real, y_estimado):
    y_real = np.asarray(y_real, dtype=float)
    y_estimado = np.asarray(y_estimado, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_real, y_estimado)),
        "RMSE": float(np.sqrt(mean_squared_error(y_real, y_estimado))),
    }
