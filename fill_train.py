"""Rellena las columnas vacías de train_cursor.csv a partir del Report.

Ver docs/flujo.md. Rutas: BASE_PATH y TRAIN_CSV en .env.
"""

from __future__ import annotations

import csv
import os
import shutil
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from extract_from_report import LABELS, extract_labels

load_dotenv()
BASE = Path(os.environ["BASE_PATH"])
SRC = BASE / os.environ.get("TRAIN_CSV", "train_cursor.csv")
BACKUP = BASE / "train_original.csv"


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(SRC, BACKUP)
        print(f"backup -> {BACKUP}")
    else:
        print(f"backup ya existía: {BACKUP}")

    with SRC.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    n_keep = 0
    n_fill = 0
    prev = Counter()
    for r in rows:
        already = str(r.get("ACL", "")).strip() != ""
        if already:
            n_keep += 1
            labels = [int(float(r[c])) for c in LABELS]
        else:
            labels = extract_labels(r.get("Report") or "")
            for col, val in zip(LABELS, labels):
                r[col] = str(val)
            n_fill += 1
        for col, val in zip(LABELS, labels):
            if val:
                prev[col] += 1

    tmp = SRC.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(SRC)

    print(f"filas: {len(rows)} | ya etiquetadas: {n_keep} | rellenadas: {n_fill}")
    print("positivos por columna:")
    for col in LABELS:
        print(f"  {col}: {prev[col]} ({100*prev[col]/len(rows):.1f}%)")


if __name__ == "__main__":
    main()
