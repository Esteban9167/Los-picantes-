# Proyecto RSNA Knee

Trabajo sobre el challenge **RSNA Knee Abnormality Detection**: detectar 12 hallazgos en RMN de rodilla usando el **informe radiológico** (`Report`) para completar las etiquetas de `train_cursor.csv`.

## Qué hay aquí

| Archivo | Rol |
|---|---|
| [`chamba.ipynb`](chamba.ipynb) | Exploración: series, estudios, un informe, resumen de etiquetas |
| [`extract_from_report.py`](extract_from_report.py) | Extrae 12 valores `0/1` a partir del texto del informe |
| [`fill_train.py`](fill_train.py) | Rellena solo las filas que estaban vacías y deja backup |
| [`docs/datos.md`](docs/datos.md) | Dónde está la base y qué columnas tiene cada CSV |
| [`docs/etiquetas.md`](docs/etiquetas.md) | Criterios de las 12 columnas (cuándo va 1 y cuándo 0) |
| [`docs/flujo.md`](docs/flujo.md) | Cómo se rellenó `train_cursor.csv` y cómo volver a hacerlo |

## Dónde está la base actualizada

En el disco externo, archivo **`train_cursor.csv`** (no está dentro de esta carpeta):

```text
/Volumes/ADATA HD680/KAGGLE_RSNA/train_cursor.csv
```

Al lado:

- `train_original.csv` — copia de antes de rellenar
- `train_series.csv` — metadatos por secuencia
- `dataset_extraido/` — dump original de Kaggle (imágenes + `train.csv` sin nuestras etiquetas)

La ruta se configura en `.env` (`BASE_PATH` y `TRAIN_CSV`). Copia `.env.example` si hace falta.

## Cómo abrir el notebook

1. Selecciona el kernel de `.venv`.
2. Abre `chamba.ipynb` y ejecuta de arriba a abajo.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```
