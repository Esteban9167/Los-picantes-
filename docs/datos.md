# Datos

Los CSV y las imágenes viven en el disco externo. Esta carpeta del proyecto solo tiene código y documentación.

## Ruta

```text
BASE_PATH=/Volumes/ADATA HD680/KAGGLE_RSNA
TRAIN_CSV=train_cursor.csv
```

Eso está en `.env`. Si el disco no está montado, pandas no va a encontrar los archivos.

## Archivos en el disco

```text
/Volumes/ADATA HD680/KAGGLE_RSNA/
  train_cursor.csv      ← base actualizada (etiquetas desde el Report)
  train_original.csv    ← copia de antes de rellenar
  train_series.csv      ← una fila por secuencia de RMN
  dataset_extraido/     ← dump original de Kaggle (imágenes + train.csv vacío)
```

| Archivo | Filas (aprox.) | Qué representa |
|---|---|---|
| `train_cursor.csv` | 4.407 estudios | Informe + 12 hallazgos. **Esta es la base con la que trabajar.** |
| `train_original.csv` | 4.407 | Mismo archivo, columnas de hallazgo aún vacías (salvo 58) |
| `train_series.csv` | ~24.371 series | Metadatos por secuencia |
| `train_series/` | carpetas `StudyUID/SeriesUID/*.dcm` | Imágenes DICOM de entrenamiento |

Un estudio (`StudyInstanceUID`) puede tener varias series (`SeriesInstanceUID`).

## `train_cursor.csv`

| Columna | Contenido |
|---|---|
| `StudyInstanceUID` | ID del estudio |
| `Report` | Texto del informe (varios idiomas) |
| `ACL` … `Fracture` | 12 etiquetas binarias (`1` / `0`) |

De las 4.407 filas, **58** ya venían etiquetadas a mano. Las otras **4.349** se completaron a partir del `Report`. Esas 58 no se sobrescribieron.

## `train_series.csv`

| Columna | Contenido |
|---|---|
| `StudyInstanceUID` | Estudio al que pertenece la serie |
| `SeriesInstanceUID` | ID de la secuencia |
| `Fluid_Sensitive` | 1 si la secuencia es sensible a líquido |
| `Fat_Suppression` | 1 si tiene saturación de grasa |
| `Anatomical_Plane` | `Sagittal`, `Axial` o `Coronal` |

## Cómo cargarlos

```python
from pathlib import Path
import os
from dotenv import load_dotenv
import pandas as pd

load_dotenv()
BASE = Path(os.environ["BASE_PATH"])
TRAIN = BASE / os.environ["TRAIN_CSV"]

df = pd.read_csv(TRAIN)
df_series = pd.read_csv(BASE / "train_series.csv")
```
