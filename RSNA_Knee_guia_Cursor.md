# RSNA Knee MRI — Guía para organizar el notebook en Cursor

## 1. Objetivo

Construir un pipeline de deep learning para resonancia magnética de rodilla que use los estudios DICOM completos y produzca una clasificación multi-label de 12 hallazgos:

- ACL
- MCL
- Medial Meniscus
- Lateral Meniscus
- Medial OA
- Lateral OA
- PF OA
- Effusion
- Synovitis
- Baker's
- Contusion
- Fracture

La idea es aprovechar cortes, series, variantes de adquisición y los tres planos anatómicos, no una sola imagen aislada.

---

## 2. Datos disponibles

### `train_df`

Una fila por estudio.

Columnas principales:

```text
StudyInstanceUID
Report
ACL
MCL
Medial Meniscus
Lateral Meniscus
Medial OA
Lateral OA
PF OA
Effusion
Synovitis
Baker's
Contusion
Fracture
```

Tamaño validado:

```text
train_df: (4407, 14)
```

### `series_df`

Una fila por serie MRI.

```text
StudyInstanceUID
SeriesInstanceUID
Fluid_Sensitive
Fat_Suppression
Anatomical_Plane
```

Tamaño validado:

```text
series_df: (24371, 5)
```

Un estudio puede tener varias series por plano.

Ejemplo del primer estudio:

```text
Sagittal
├── serie 1: FS=1, FatSupp=1, 22 cortes
└── serie 2: FS=0, FatSupp=0, 22 cortes

Coronal
├── serie 1: FS=0, FatSupp=0, 16 cortes
└── serie 2: FS=1, FatSupp=1, 16 cortes

Axial
└── serie 1: FS=1, FatSupp=1, 18 cortes
```

---

## 3. Rutas

Base:

```text
/Volumes/ADATA HD680/KAGGLE_RSNA
```

Imágenes:

```text
/Volumes/ADATA HD680/KAGGLE_RSNA/dataset_extraido/train_series
```

Estructura:

```text
train_series/
└── StudyInstanceUID/
    └── SeriesInstanceUID/
        ├── *.dcm
        └── ...
```

---

## 4. Validaciones ya realizadas

Ya se comprobó:

```text
✅ carga de train_df
✅ carga de series_df
✅ existencia de la carpeta de imágenes
✅ relación StudyInstanceUID → SeriesInstanceUID → DICOM
✅ lectura física con pydicom
✅ coincidencia UID CSV ↔ UID DICOM
✅ tamaño DICOM 512×512
✅ presencia de Sagittal, Coronal y Axial
✅ los 4407 estudios tienen los tres planos
✅ carga de todas las series de un estudio
✅ ordenamiento anatómico de cortes
✅ visualización correcta de las series
✅ creación de volumen numpy
✅ normalización
✅ creación de bloques 2.5D
✅ resize a 224×224×3
✅ DenseNet121 funcionando
✅ extracción de features
✅ Attention entre bloques/cortes
```

Estas pruebas deben conservarse como sección de validación/debug, pero no repetirse durante el entrenamiento.

---

## 5. Decisión central: no descartar 0/0 ni 1/1

No se debe seleccionar automáticamente solo:

```text
Fluid_Sensitive=1
Fat_Suppression=1
```

Tampoco eliminar:

```text
Fluid_Sensitive=0
Fat_Suppression=0
```

### Por qué

Estas variantes no son simplemente “buena” y “mala”. Pueden resaltar estructuras o hallazgos diferentes.

Por eso la decisión del proyecto es:

```text
CONSERVAR TODAS LAS SERIES
        ↓
procesarlas individualmente
        ↓
Attention entre series
        ↓
el modelo aprende cuánto aporta cada variante
```

Cursor no debe reemplazar esta lógica por una selección manual de una sola serie.

---

## 6. Qué es 2.5D

Una CNN 2D normal ve un solo corte:

```text
corte 11
   ↓
CNN
```

Nosotros usamos tres cortes consecutivos:

```text
corte anterior
corte central
corte siguiente
       ↓
      2.5D
```

Se apilan como tres canales:

```text
Canal 0 = anterior
Canal 1 = central
Canal 2 = siguiente
```

Por ejemplo:

```text
[10, 11, 12]
```

produce:

```text
512×512×3
```

y luego:

```text
224×224×3
```

para DenseNet121.

### Por qué usar 2.5D

- aporta contexto entre cortes vecinos;
- consume mucho menos que una CNN 3D;
- permite usar transfer learning 2D;
- mantiene una arquitectura relativamente liviana.

---

## 7. Ordenamiento correcto de DICOM

No ordenar solo por nombre de archivo.

`cargar_serie()` intenta calcular posición anatómica usando:

```text
ImageOrientationPatient
ImagePositionPatient
```

y la normal del plano.

Fallbacks:

```text
1. posición anatómica calculada
2. SliceLocation
3. InstanceNumber
4. 0 si faltan todos
```

### Por qué

El 2.5D solo tiene sentido si:

```text
corte anterior
corte central
corte siguiente
```

son realmente vecinos anatómicos.

---

## 8. Estructura de `cargar_estudio()`

Debe devolver todas las series:

```python
{
    "Sagittal": [...],
    "Coronal": [...],
    "Axial": [...]
}
```

Cada serie conserva:

```text
SeriesInstanceUID
Fluid_Sensitive
Fat_Suppression
dicoms ordenados
```

---

## 9. Normalización

Se está usando normalización por percentiles:

```text
p1  = percentil 1
p99 = percentil 99
```

Después:

```python
volumen = clip(volumen, p1, p99)
volumen = (volumen - p1) / (p99 - p1)
```

Resultado aproximado:

```text
0 → 1
```

### Por qué

Las intensidades MRI pueden variar entre equipos y estudios. Esto reduce valores extremos y mantiene una escala más consistente.

---

## 10. DenseNet121

DenseNet121 se usa como extractor de características.

Entrada:

```text
224×224×3
```

Salida convolucional aproximada:

```text
1024×7×7
```

Con Adaptive Average Pooling:

```text
1024
```

Por cada bloque 2.5D:

```text
1 vector de 1024 features
```

---

## 11. Pesos actuales y RadImageNet

Por ahora se están usando pesos de ImageNet para validar el pipeline.

Eso significa:

```text
ImageNet actual = prueba técnica del pipeline
RadImageNet     = mejora posterior a evaluar
```

Cursor no debe afirmar que RadImageNet ya está implementado si todavía no lo está.

---

## 12. Attention nivel 1: entre bloques/cortes

Ejemplo:

```text
22 cortes
  ↓
20 bloques 2.5D
  ↓
DenseNet
  ↓
20×1024
  ↓
Attention
  ↓
1×1024
```

Salida:

```text
feature_serie = 1024
```

También genera pesos por bloque.

### Para qué

Para que el modelo aprenda qué zonas/cortes de una serie son más relevantes.

### Importante

Antes del entrenamiento los pesos son aleatorios. No deben interpretarse clínicamente.

---

## 13. Attention nivel 2: entre series del mismo plano

Ejemplo:

```text
Sagittal
├── serie 1 → 1024
└── serie 2 → 1024
        ↓
Attention entre series
        ↓
feature Sagittal = 1024
```

Lo mismo para Coronal y Axial.

### Para qué

Evitar seleccionar manualmente 0/0 o 1/1. El modelo recibe todas las variantes y aprende cuánto aporta cada una.

---

## 14. Arquitectura completa

```text
                        PACIENTE
                           │
            ┌──────────────┼──────────────┐
            │              │              │
            ▼              ▼              ▼
         SAGITAL         CORONAL         AXIAL
            │              │              │
       varias series  varias series  varias series
            │              │              │
            ▼              ▼              ▼
         DICOMs          DICOMs          DICOMs
            │              │              │
            ▼              ▼              ▼
       ordenar cortes  ordenar cortes  ordenar cortes
            │              │              │
            ▼              ▼              ▼
           2.5D           2.5D           2.5D
            │              │              │
            ▼              ▼              ▼
       DenseNet121     DenseNet121     DenseNet121
            │              │              │
            ▼              ▼              ▼
       Attention       Attention       Attention
       entre cortes    entre cortes    entre cortes
            │              │              │
            ▼              ▼              ▼
       feature serie   feature serie   feature serie
            │              │              │
            ▼              ▼              ▼
       Attention       Attention       Attention
       entre series    entre series    entre series
            │              │              │
            ▼              ▼              ▼
          1024           1024           1024
            └──────────────┼──────────────┘
                           ▼
                         CONCAT
                           ▼
                          3072
                           ▼
                       Dense 512
                           ▼
                        Dropout
                           ▼
                       Dense 12
                           ▼
                    12 diagnósticos
                           ▼
                       Grad-CAM
```

---

## 15. Simplificación del código

Desde ahora, las transformaciones deben encapsularse.

### `procesar_serie()`

Debe hacer:

```text
DICOM
 ↓
volumen
 ↓
normalización
 ↓
2.5D
 ↓
resize
 ↓
DenseNet
 ↓
features de bloques
 ↓
Attention entre bloques
 ↓
feature serie = 1024
```

Salida:

```python
feature_serie, pesos_cortes
```

### `procesar_plano()`

Debe hacer:

```text
todas las series del plano
 ↓
procesar_serie()
 ↓
features de series
 ↓
Attention entre series
 ↓
feature plano = 1024
```

Salida:

```python
feature_plano, pesos_series
```

### `procesar_estudio()` futura

Debe producir:

```text
Sagittal = 1024
Coronal  = 1024
Axial    = 1024
```

---

## 16. Fusión de planos

Cuando tengamos:

```text
Sagittal = 1024
Coronal  = 1024
Axial    = 1024
```

se hace:

```text
CONCAT
```

Resultado:

```text
3072
```

Después:

```text
3072
 ↓
Dense 512
 ↓
Dropout
 ↓
Dense 12
```

---

## 17. Salida multi-label

No es clasificación multiclase.

No queremos:

```text
Normal O ACL O Menisco
```

Queremos 12 probabilidades independientes.

Ejemplo:

```text
ACL                0.10
MCL                0.05
Medial Meniscus    0.91
Lateral Meniscus   0.12
Medial OA          0.84
Lateral OA         0.08
PF OA              0.20
Effusion           0.88
Synovitis          0.17
Baker's            0.11
Contusion          0.04
Fracture           0.01
```

Por tanto:

```text
12 logits
+
sigmoid
```

Pérdida recomendada conceptualmente:

```text
BCEWithLogitsLoss
```

No usar softmax para las 12 patologías.

---

## 18. Grad-CAM

Grad-CAM se añadirá después de entrenar.

Objetivo:

```text
predicción
+
mapa de calor
```

Debe conectarse a capas convolucionales de DenseNet121.

Sirve para interpretabilidad, no para sustituir el mecanismo de clasificación.

---

## 19. Memoria

No cargar los 4407 estudios completos en RAM.

No hacer:

```python
todos_los_estudios = [...]
```

ni:

```python
todos_los_bloques = [...]
```

El procesamiento final debe ser bajo demanda:

```text
Dataset
 ↓
DataLoader
 ↓
cargar estudio
 ↓
procesar
 ↓
entrenar
```

---

## 20. Split correcto

Regla crítica:

```text
split por StudyInstanceUID
```

Nunca por:

```text
SeriesInstanceUID
```

ni por DICOM individual.

### Por qué

Todas las series de un mismo paciente deben permanecer en el mismo split.

Incorrecto:

```text
Sagittal paciente X → train
Coronal paciente X  → validation
```

Correcto:

```text
Paciente X completo → un solo conjunto
```

Esto evita data leakage.

---

## 21. Estado actual

### Ya funciona

```text
✅ carga de datos
✅ rutas
✅ DICOM
✅ UIDs
✅ tres planos
✅ cargar_serie()
✅ cargar_estudio()
✅ ordenamiento
✅ visualización
✅ volumen
✅ normalización
✅ 2.5D
✅ resize
✅ DenseNet121
✅ features 1024
✅ Attention entre bloques
✅ procesar_serie()
```

### En construcción inmediata

```text
➡️ AttentionSeries
➡️ procesar_plano()
➡️ Sagittal = 1024
➡️ Coronal = 1024
➡️ Axial = 1024
```

### Después

```text
🔜 CONCAT 3072
🔜 Dense 512
🔜 salida 12 labels
🔜 Dataset/DataLoader
🔜 split
🔜 entrenamiento
🔜 métricas
🔜 RadImageNet
🔜 Grad-CAM
```

---

## 22. Estructura recomendada del notebook

```text
# 0. Objetivo

# 1. Imports y configuración

# 2. Rutas y carga de tablas

# 3. Validación de datos
    - shapes
    - columnas
    - planos
    - series
    - UIDs
    - prueba DICOM

# 4. Funciones DICOM
    - cargar_serie()
    - cargar_estudio()

# 5. Preprocesamiento
    - serie_a_volumen()
    - normalizar_volumen()
    - crear_25d()
    - redimensionar_bloque()

# 6. Visualización / QA
    - mostrar_serie()
    - mostrar 2.5D

# 7. Backbone
    - device
    - DenseNet121
    - extractor

# 8. Attention
    - AttentionCortes
    - AttentionSeries

# 9. Funciones compactas
    - procesar_serie()
    - procesar_plano()
    - procesar_estudio()

# 10. Modelo multiplanar
    - CONCAT
    - Dense 512
    - Dense 12

# 11. Dataset / DataLoader

# 12. Split por StudyInstanceUID

# 13. Entrenamiento

# 14. Evaluación

# 15. Grad-CAM
```

---

## 23. Instrucción para Cursor

```text
Organiza este notebook sin cambiar el pipeline funcional.

Mantén una sección inicial de validación donde se demuestre:
- las rutas existen,
- train_df y series_df cargan,
- StudyInstanceUID y SeriesInstanceUID coinciden con los DICOM,
- los cortes están ordenados,
- los tres planos existen,
- el 2.5D funciona,
- DenseNet produce features,
- Attention produce una representación de la serie.

Después crea una sección limpia de funciones reutilizables.

No elimines series por Fluid_Sensitive o Fat_Suppression.
Debemos conservar todas las variantes y usar Attention entre series.

Mantén la arquitectura:

DICOM
→ cortes ordenados
→ 2.5D
→ resize
→ DenseNet121
→ Attention entre bloques
→ feature de serie
→ Attention entre series
→ feature del plano
→ Sagittal + Coronal + Axial
→ CONCAT
→ Dense 512
→ 12 salidas multi-label.

No entrenes todavía hasta que procesar_plano() y el modelo multiplanar completo estén funcionando.

Evita código duplicado.

No cargues todo el dataset en RAM.

Prepara el notebook para Dataset/DataLoader.

El split futuro debe hacerse por StudyInstanceUID.

Conserva comentarios breves explicando por qué existe cada etapa.

No cambies a CNN 3D.

No selecciones solo series 1/1.

No declares RadImageNet como implementado si todavía se está usando ImageNet para validar el pipeline.
```

---

## 24. Próximo checkpoint

Después de reorganizar el notebook, probar:

```python
sagital, pesos_sagital = procesar_plano(
    estudio["Sagittal"]
)

coronal, pesos_coronal = procesar_plano(
    estudio["Coronal"]
)

axial, pesos_axial = procesar_plano(
    estudio["Axial"]
)

print(sagital.shape)
print(coronal.shape)
print(axial.shape)
```

Resultado esperado:

```text
torch.Size([1024])
torch.Size([1024])
torch.Size([1024])
```

Después:

```text
CONCAT
 ↓
3072
 ↓
Dense 512
 ↓
12 diagnósticos
```

No adelantarse todavía a entrenamiento masivo ni Grad-CAM.
