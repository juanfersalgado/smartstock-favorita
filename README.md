# SmartStock · Pronóstico diario de ventas (Corporación Favorita)

**Trabajo final · Ruta de Fundamentación · Diplomado en Machine Learning (UdeA)**

## Pregunta e hipótesis
**Pregunta:** ¿Es posible anticipar las ventas del día siguiente para una familia de productos de una tienda, usando ventas previas y calendario?

**Hipótesis:** Ridge o Random Forest puede reducir el error absoluto medio (MAE) frente a la línea base de repetir las ventas observadas siete días antes.

Se estudian **ventas registradas**, no demanda no satisfecha ni niveles de inventario. Es un ejercicio de **pronóstico a un día** con actualización diaria del historial real (backtesting one-step-ahead), **no** un pronóstico recursivo de 15 días ni una optimización de inventario.

## Fuente de datos (descarga manual)
- **Kaggle:** [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data), Corporación Favorita (Ecuador).
- Descarga los archivos del concurso en Kaggle (puede requerir aceptar sus reglas e iniciar sesión).
- **Solo necesitas `train.csv`** para esta versión simplificada.
- Guarda `train.csv` sin cambios en `datalake/raw/train.csv`.
- No subas archivos originales mayores de 50 MB a GitHub; el `.gitignore` excluye `datalake/raw/`.
- El conjunto original contiene ventas por día, tienda y familia de productos: `date`, `store_nbr`, `family`, `sales`, `onpromotion` (y `id`).

## Alcance elegido para ejecutar con pocos recursos
Se filtra por bloques de 100.000 filas, **sin cargar los 3 millones de registros a RAM al mismo tiempo**.

- Tienda: `1`.
- Familia: `GROCERY I`.
- Fechas: `2016-01-01` a `2017-08-15`.
- Variables: día de semana/mes, ventas reales 1, 7 y 14 días atrás, promedio de los 7 días anteriores y promociones del día (suponiendo que sean conocidas).
- Fechas ausentes **no** se rellenan automáticamente con ventas iguales a cero; si falta historial para un rezago, se excluye esa observación.
- **Entrenamiento:** hasta `2017-05-31`. **Validación:** junio 2017. **Prueba:** julio a agosto de 2017.
- La elección del modelo depende **solo de validación**, y el conjunto de prueba queda reservado para la evaluación final.

La combinación de tienda y familia, y el período, se pueden ajustar en `src/datos.py`. Al hacerlo, revisa que los períodos de evaluación mantengan suficientes fechas.

## Estructura

```text
smartstock-favorita/
├── README.md
├── requirements.txt
├── .gitignore
├── datalake/
│   ├── raw/                 # train.csv (descargar aparte; ignorado por Git)
│   └── processed/           # generado por el notebook 02
├── src/
│   ├── datos.py
│   └── modelo.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preparacion.ipynb
│   ├── 03_entrenamiento.ipynb
│   └── 04_evaluacion.ipynb
├── models/                  # modelos .joblib tras ejecutar 03
├── reports/
│   ├── GUIA_ARTICULO.md
│   ├── figuras/
│   └── resultados/
└── tests/
```

## Entorno de Python (Codespaces o Linux)
Desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name smartstock-favorita --display-name 'Python (SmartStock Favorita)'
```

Selecciona **Python (SmartStock Favorita)** en los notebooks de VS Code/Codespaces.
Si el comando `python3 -m venv` no estuviera disponible, usa un Codespace con Python instalado o el `uv` recomendado en el diplomado. No debes subir `.venv`.

## Ejecución

1. Descarga `train.csv` de Kaggle y colócalo en `datalake/raw/`.
2. Ejecuta **en orden y de arriba abajo**: `01_eda.ipynb` → `02_preparacion.ipynb` → `03_entrenamiento.ipynb` → `04_evaluacion.ipynb`.
3. Revisa tablas y figuras en `reports/`. **Los números de resultados no están precalculados**: se generan al ejecutar los notebooks con el CSV real.
4. El modelo final seleccionado en validación se guarda en `models/modelo_final.joblib` y se ilustra un pronóstico para el día posterior al último del historial.
5. Verifica código base con `python -m pytest -q`.

## Reproducibilidad y límites
- Semilla 42 para el modelo de bosque aleatorio; dependencias explícitas.
- Comparación de **línea base estacional + Ridge + Random Forest** (MAE y RMSE) con corte temporal.
- Los predictores de rezago en validación/prueba usan ventas reales **de días anteriores**, incluso si esos días caen dentro del período de evaluación. Esto corresponde a una predicción **un día por delante**, no a un pronóstico de varios días sin observaciones nuevas.
- No inferimos causalidad ni garantía de generalización a otro negocio.
- `sales` puede tener valores fraccionarios; se interpretan como ventas registradas y no necesariamente transacciones enteras.
- El trabajo se inspira en la futura aplicación al emprendimiento familiar, pero **no utiliza ni representa sus registros privados**.

## Referencia
Kaggle. *Store Sales — Time Series Forecasting*. Dataset de Corporación Favorita, Ecuador. https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
