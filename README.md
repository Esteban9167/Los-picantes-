# RSNA Knee — Los picantes

Challenge [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions): 12 hallazgos en RMN de rodilla (multi-label).

Las **etiquetas** salen del informe (`Report`) → `train_cursor.csv`.  
El **modelo** lee DICOM → bloques 2.5D → DenseNet121 → Attention por plano → 12 salidas.

Los DICOM **no** van en este repo (pesan demasiado). Viven en Kaggle o en el disco local.

## Archivos (no borrar)

| Archivo | Qué es |
|---|---|
| [`chamba.ipynb`](chamba.ipynb) | Pipeline completo en el **Mac** (disco `ADATA HD680`) |
| [`kaggle_rsna.ipynb`](kaggle_rsna.ipynb) | **Misma lógica**, rutas de Kaggle (`/kaggle/input`) |
| [`extract_from_report.py`](extract_from_report.py) | Extrae 12 valores `0/1` del informe |
| [`fill_train.py`](fill_train.py) | Rellena filas vacías; no toca las 58 GT humanas |
| [`knee25d.py`](knee25d.py) | DICOM, índice 2.5D, Dataset, train/val (script) |
| [`train_1000.py`](train_1000.py) | Experimento 1000 train / 200 val |
| [`RSNA_Knee_guia_Cursor.md`](RSNA_Knee_guia_Cursor.md) | Guía de arquitectura (2.5D, Attention, planos) |
| [`docs/datos.md`](docs/datos.md) | Rutas y columnas de los CSV |
| [`docs/etiquetas.md`](docs/etiquetas.md) | Cuándo cada hallazgo es 0 o 1 |
| [`docs/flujo.md`](docs/flujo.md) | Cómo se rellenó `train_cursor.csv` |
| [`.env.example`](.env.example) | Plantilla de rutas locales |

## Datos

**Kaggle** (en el notebook `kaggle_rsna.ipynb`, Add data):

- Competencia **RSNA Knee Abnormality Detection** (`train.csv`, `train_series.csv`, `train_series/`, test, submission)
- Dataset **train_cursor** (etiquetas llenas)

**Mac** (`.env`, copia de `.env.example`):

```text
BASE_PATH=/Volumes/ADATA HD680/KAGGLE_RSNA
TRAIN_CSV=train_cursor.csv
```

Imágenes: `dataset_extraido/train_series/StudyUID/SeriesUID/*.dcm`

## Cómo correr en local

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Kernel del notebook: `.venv`. Disco montado.

## Cómo correr en Kaggle

1. Sube `kaggle_rsna.ipynb`.
2. Add data: competencia + dataset `train_cursor`.
3. GPU on → Run All.

No se suben `cache/` ni `models/` (índices y pesos locales).

## Qué no va al git

- `.env` (rutas de tu máquina)
- `.venv/`
- `cache/` (índices 2.5D)
- `models/` (checkpoints `.pt`)
- DICOM / CSV de Kaggle
