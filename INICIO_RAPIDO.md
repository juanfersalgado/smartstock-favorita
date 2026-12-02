# Guía rápida para comenzar en GitHub Codespaces

1. **Descomprime el ZIP**; la carpeta interior `smartstock-favorita/` contiene los archivos que debes subir al repositorio nuevo. No subas el ZIP como único archivo: GitHub no lo descomprime.
2. Crea un repositorio **público y vacío** llamado `smartstock-favorita` en https://github.com/new.
3. Sube **el contenido** de la carpeta extraída a GitHub (README.md, notebooks/, src/, etc.), conservando la estructura. La opción **Add file → Upload files** permite subir archivos; para que se conserven todas las subcarpetas es más fiable usar Git local o arrastrar los archivos y carpetas en el navegador si lo permite tu navegador.
4. Abre **Code → Codespaces → Create codespace on main**.
5. Descarga `train.csv` en https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data y súbelo desde Codespaces a **`datalake/raw/train.csv`**. No lo publiques en GitHub.
6. Sigue la sección **Entorno de Python** del README para crear `.venv` y el kernel.
7. Ejecuta en orden los notebooks 01 → 02 → 03 → 04. Las métricas solo aparecerán después de ejecutarlos con datos reales.
8. Redacta `reports/articulo.pdf` usando `reports/GUIA_ARTICULO.md`.

**Sin `train.csv`, los notebooks están preparados pero no pueden generar resultados reales.**
