# Las 12 etiquetas

Orden fijo (el mismo de `train.csv` y de `extract_from_report.py`):

`ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture`

Cada una es **1** o **0**. No hay valores intermedios.

## Reglas generales

- **1** solo si el hallazgo está descrito como presente, lesionado, roto, degenerado o patológico.
- **0** si está ausente, normal, íntegro, o **si no se menciona**.
- No inventar diagnósticos ni inferir un hallazgo a partir de otro.
- Si el cuerpo del informe y la impresión se contradicen, manda la **impresión / conclusión**.
- No confundir estructuras ni lado (medial vs lateral, ACL vs PCL, etc.).

## Criterios

### 1. ACL

Ligamento cruzado anterior (ACL / LCA).

- **1:** rotura, desgarro, lesión, discontinuidad o alteración del ACL.
- **0:** íntegro, normal o no mencionado.

### 2. MCL

Ligamento colateral medial (MCL / LCM).

- **1:** rotura, lesión, desgarro o alteración del MCL.
- **0:** íntegro, normal o no mencionado.

### 3. Medial Meniscus

Menisco medial / interno.

- **1:** rotura, desgarro o lesión de ese menisco.
- **0:** normal o no mencionado.
- No marcar 1 por una lesión **solo** del menisco lateral.

### 4. Lateral Meniscus

Menisco lateral / externo. Misma lógica, del otro lado.

### 5. Medial OA

Artrosis del compartimento **femorotibial medial**.

- **1:** artrosis medial o cambios degenerativos claramente de ese compartimento.
- **0:** si no está o no se localiza ahí.
- Una artrosis “de rodilla” sin lado **no** basta.

### 6. Lateral OA

Igual, compartimento femorotibial **lateral**.

### 7. PF OA

Artrosis **patelofemoral / femoropatelar** (rótula, tróclea).

- **1:** artrosis, condropatía o cambios degenerativos de esa articulación.
- **0:** si no está o no se menciona.

### 8. Effusion

Derrame articular / efusión / hidartrosis / líquido articular aumentado.

### 9. Synovitis

Solo si el informe dice sinovitis, inflamación sinovial o hipertrofia sinovial.

**No** asumir sinovitis solo porque hay derrame.

### 10. Baker's

Quiste de Baker / quiste poplíteo.

### 11. Contusion

Contusión ósea / bone bruise, o edema descrito **como contusión**.

**No** marcar por necrosis avascular, osteonecrosis, edema degenerativo o edema subcondral de artrosis.

### 12. Fracture

Fractura, línea de fractura, fractura subcondral, por insuficiencia o por estrés.

**No** marcar fractura solo por necrosis avascular.

## Ejemplo

Informe:

> Técnica: RMN de la rodilla. Resultados: Rotura de menisco interno. Signo de necrosis avascular subcondral en el cóndilo femoral medial. Artrosis femorotibial medial. Derrame. Impresión: Rotura de menisco interno. Signo de necrosis avascular subcondral en el cóndilo femoral medial. Artrosis femorotibial medial. Derrame.

Salida:

```text
0,0,1,0,1,0,0,1,0,0,0,0
```

Menisco medial, artrosis medial y derrame. La necrosis avascular no es ni contusión ni fractura.
