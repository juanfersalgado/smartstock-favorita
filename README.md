# SmartStock · Pronóstico diario de ventas (Corporación Favorita)

**Trabajo final · Ruta de Fundamentación · Diplomado en Machine Learning · Universidad de Antioquia**

## Resumen del proyecto

SmartStock es un proyecto académico de **pronóstico de ventas registradas a un día de anticipación**. Utiliza información histórica de Corporación Favorita (Ecuador) para comparar una línea base estacional con modelos de regresión Ridge y Random Forest. Su propósito es evaluar si las características históricas, el calendario, las promociones y los festivos nacionales ayudan a anticipar las ventas del día siguiente.

El estudio se limita a la **tienda 1** y la familia de productos **GROCERY I**; no predice la demanda no satisfecha, los niveles de inventario ni las necesidades exactas de abastecimiento. El diseño corresponde a una evaluación de pronósticos *one-step-ahead*: para cada fecha se dispone de las ventas reales observadas hasta el día anterior, no de una predicción recursiva de múltiples días.

## Pregunta e hipótesis

**Pregunta:** ¿Es posible mejorar el pronóstico de ventas diarias de una familia de productos utilizando el historial de ventas, variables de calendario, promociones y festivos nacionales?

**Hipótesis:** La regresión Ridge o Random Forest puede reducir el error absoluto medio (**MAE**) respecto a una línea base estacional que utiliza las ventas registradas siete días antes.

## Fuentes de datos

Conjunto de datos: **[Store Sales — Time Series Forecasting (Kaggle)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)**, Corporación Favorita, Ecuador.

Para reproducir esta versión se requieren **dos archivos originales**:

| Archivo | Uso |
|---|---|
| `train.csv` | Ventas diarias por tienda y familia; contiene `date`, `store_nbr`, `family`, `sales`, `onpromotion` e `id`. |
| `holidays_events.csv` | Festivos y eventos; se utilizan los **festivos nacionales efectivamente celebrados** para construir variables de calendario. |

Descarga ambos desde Kaggle (es posible que debas iniciar sesión y aceptar las condiciones del conjunto) y colócalos **sin modificaciones** en `datalake/raw/`. Estos archivos no se distribuyen en el repositorio; verifica que `.gitignore` los excluya antes de realizar el commit.

El CSV de festivos incluye eventos nacionales, regionales y locales. Este trabajo considera los **nacionales** de tipo `Holiday`, `Transfer`, `Additional` y `Bridge`, excluyendo las fechas originales marcadas como trasladadas (`transferred=True`) y los registros `Work Day` y `Event`.

## Alcance y tratamiento de los datos

- **Tienda:** `1`.
- **Familia:** `GROCERY I`.
- **Período:** del `2015-01-01` al `2017-08-15`.
- **Lectura eficiente:** `train.csv` se procesa en bloques de 100.000 filas para no cargar todo el conjunto original en memoria simultáneamente.
- **Observaciones exploradas:** 956 fechas con registro de ventas; se detectan dos fechas del calendario sin registro (`2015-12-25` y `2016-12-25`).
- **Fechas faltantes:** se mantienen como ausencias, **no** se convierten automáticamente en ventas iguales a cero.
- **Ventas cero:** se conservan cuando están registradas como `sales = 0`.
- **Observaciones modelables:** 926, tras descartar las fechas sin observación o con información histórica insuficiente para los rezagos.

La variable objetivo es `sales`: **ventas registradas** de la familia para la tienda seleccionada. Estos valores pueden ser fraccionarios, por lo que no deben interpretarse siempre como un número entero de transacciones.

### Variables predictoras

Se utilizan 12 características:

1. `onpromotion`: artículos en promoción en la fecha objetivo, **suponiendo que el plan promocional se conoce al pronosticar**.
2. `dia_semana`, `mes`, `dia_anio`, `fin_semana`: variables de calendario.
3. `ventas_lag_1`, `ventas_lag_7`, `ventas_lag_14`: ventas observadas 1, 7 y 14 días antes.
4. `media_7_previa`: promedio de los siete días anteriores.
5. `festivo_nacional`, `dia_previo_festivo`, `dia_posterior_festivo`: indicadores construidos con el calendario nacional de Ecuador.

Los rezagos y promedios móviles **no utilizan las ventas del día que se pretende predecir**. Se calculan por día calendario, conservando los huecos de información.

### División cronológica

| Conjunto | Fechas | Observaciones modelables |
|---|---|---:|
| Entrenamiento | 2015-01-15 a 2017-05-31 | 850 |
| Validación | 2017-06-01 a 2017-06-30 | 30 |
| Prueba | 2017-07-01 a 2017-08-15 | 46 |

La selección del algoritmo se realiza mediante el MAE de **validación**. Los modelos se reajustan con entrenamiento y validación antes de producir predicciones para prueba. Los predictores históricos durante validación y prueba utilizan ventas **reales de días anteriores**, incluso cuando esos días pertenecen al mismo período de evaluación: es un protocolo de actualización diaria, no una simulación de pronóstico a 46 días sin nuevos datos.

## Modelos y resultados

Se comparan tres métodos:

- **Semana anterior (línea base):** utiliza `ventas_lag_7` como pronóstico.
- **Ridge:** regresión lineal regularizada.
- **Random Forest:** ensamble de árboles de regresión.

**Resultados de validación (junio de 2017):**

| Modelo | MAE ↓ | RMSE ↓ |
|---|---:|---:|
| Random Forest | **334,468** | **514,240** |
| Ridge | 455,143 | 564,228 |
| Semana anterior | 550,633 | 798,580 |

Random Forest fue seleccionado por su menor MAE de validación.

**Resultados de prueba (julio–agosto de 2017):**

| Modelo | MAE ↓ | RMSE ↓ | WAPE ↓ | R² ↑ |
|---|---:|---:|---:|---:|
| **Random Forest** | **190,452** | **261,350** | **7,842 %** | **0,849** |
| Semana anterior | 260,500 | 374,865 | 10,726 % | 0,689 |
| Ridge | 285,038 | 342,834 | 11,736 % | 0,740 |

Durante este período de prueba, Random Forest redujo el MAE un **26,9 %** frente a la línea base. El WAPE de 7,842 % describe el error absoluto acumulado como proporción de las ventas observadas; **no equivale a una exactitud de clasificación**.

El notebook 4 también ilustra un pronóstico para el **16 de agosto de 2017** con el escenario `onpromotion = 0`. Es un ejemplo retrospectivo, **no una estimación de las ventas actuales**.

> **Limitaciones:** los resultados corresponden a una única tienda y familia; no prueban causalidad de los festivos o promociones ni garantizan desempeño en otros negocios. Durante el desarrollo se consultaron resultados del período de prueba antes de cerrar todos los cambios en las variables, de modo que la evaluación final debe interpretarse con esa limitación. Para validar futuras mejoras conviene reservar un período nuevo, nunca utilizado en la selección de características o hiperparámetros.

## Estructura del repositorio

```text
smartstock-favorita/
├── README.md
├── requirements.txt
├── .gitignore
├── datalake/
│   ├── raw/                    # train.csv y holidays_events.csv (no se publican)
│   └── processed/              # ventas_modelables.csv generado por 02
├── src/
│   ├── datos.py                # carga, festivos e ingeniería de variables
│   └── modelo.py               # modelos y métricas
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preparacion.ipynb
│   ├── 03_entrenamiento.ipynb
│   └── 04_evaluacion.ipynb
├── models/                     # modelos .joblib generados por 03
├── reports/
│   ├── GUIA_ARTICULO.md
│   ├── figuras/
│   └── resultados/
└── tests/
```

## Entorno de Python (GitHub Codespaces / Linux)

Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install ipykernel
python -m ipykernel install --user --name smartstock-favorita --display-name "Python (SmartStock Favorita)"
```

Selecciona **Python (SmartStock Favorita)** como kernel de Jupyter. El entorno `.venv/` pertenece a cada máquina y **no debe subirse** al repositorio.

## Ejecución y reproducción

1. Descarga `train.csv` y `holidays_events.csv` y colócalos en `datalake/raw/`.
2. Activa el entorno y selecciona el kernel de Jupyter.
3. Ejecuta los notebooks **en orden** y de arriba abajo: `01_eda.ipynb` → `02_preparacion.ipynb` → `03_entrenamiento.ipynb` → `04_evaluacion.ipynb`.
4. El notebook 2 genera `datalake/processed/ventas_modelables.csv`.
5. El notebook 3 guarda los modelos y el seleccionado en `models/modelo_final.joblib`.
6. El notebook 4 genera las métricas de prueba, las gráficas y un ejemplo de pronóstico a un día.
7. Si existen las pruebas incluidas en la plantilla, ejecútalas desde la raíz con `python -m pytest -q`.

Los valores de las tablas anteriores son los **resultados obtenidos en la ejecución documentada de los notebooks con el subconjunto real de Kaggle**. Para reproducirlos se necesitan los dos archivos descargados y las mismas versiones del código y las dependencias. Las salidas se calculan al ejecutar el flujo; no se insertan manualmente en los modelos.

## Referencia de datos

Kaggle. *Store Sales — Time Series Forecasting*. Corporación Favorita, Ecuador. https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data

---

**Nota:** SmartStock es un ejercicio académico. La aplicación futura a un emprendimiento real requeriría datos propios, validación adicional y consideraciones operativas; no utiliza ni representa los registros privados del emprendimiento familiar.
