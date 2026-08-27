# Cómo se rellenó `train.csv`

## Qué pasó

1. `train.csv` tenía **4.407** estudios. Todos tenían `Report`.
2. Solo **58** filas traían las 12 columnas llenas (etiquetas de radiólogo sobre la imagen).
3. Las otras **4.349** estaban vacías.
4. `extract_from_report.py` lee el informe (varios idiomas), aplica las reglas de [`etiquetas.md`](etiquetas.md) y devuelve 12 ceros/unos.
5. `fill_train.py` escribe esos valores **solo** en filas vacías. Las 58 originales no se tocan.
6. El resultado quedó como `train_cursor.csv`. El original está en `train_original.csv`.

## Volver a etiquetar

Solo hace falta si restauras el original o quieres repetir el proceso:

```bash
source .venv/bin/activate
python fill_train.py
```

Si `train_original.csv` ya existe, no se vuelve a sobrescribir el backup.

Para probar un informe suelto:

```bash
python extract_from_report.py
```

Eso corre el ejemplo de menisco interno + artrosis medial + derrame.

## Límites

El extractor es por **reglas y palabras clave**, no un modelo de lenguaje. Sirve para completar el CSV en lote. Informes muy ambiguos o en idiomas con poca cobertura pueden quedar en 0 (como manda la regla: si no se menciona, 0).
