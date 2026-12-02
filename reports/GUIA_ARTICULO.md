# Guía del artículo final (máximo cuatro páginas)

**Obligatorio:** exportar un PDF a `reports/articulo.pdf`. La plantilla **no** genera cifras ni afirma resultados que no se hayan calculado.

**Página 1 — Portada + resumen**
- Título, autor(es), diplomado, resumen de **hasta 200 palabras**, palabras clave.
- Introducción, motivación, pregunta e hipótesis.

**Páginas 2–3 — Datos, método, resultados**
- Fuente pública y alcance: Corporación Favorita (Kaggle), tienda 1, familia GROCERY I, 2016–2017.
- Definición de variable objetivo `sales`, datos faltantes y variables de rezago sin filtración del futuro.
- Corte entrenamiento/validación/prueba y comparación con línea base estacional.
- **Tabla obligatoria:** copiar métricas del archivo `reports/resultados/metricas_prueba.csv` tras ejecutar el notebook 04.
- **Figura obligatoria:** `reports/figuras/prueba_real_vs_predicho.png` y/o figura exploratoria.

**Página 4 — Discusión, conclusiones y referencias**
- Explicar si se cumplió la hipótesis usando MAE de prueba y selección basada en validación.
- Limitaciones: una tienda/familia, registros de ventas ≠ demanda total, promociones del día conocidas, evaluación rolling one-step-ahead.
- Referencia Kaggle y, si aplica, otras fuentes efectivamente utilizadas.

**Verificación final:** todas las cifras del PDF deben coincidir con notebooks reproducibles. No inventar resultados.
