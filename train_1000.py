"""1000 train / 200 val. EfficientNetB0 nueva, 5 épocas, F1 por estudio."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from knee25d import (
    CACHE,
    MODELS,
    TRAIN_IMAGES,
    Knee25DDataset,
    construir_indice,
    crear_efficientnet_b0,
    entrenar_epoch,
    load_tables,
    pos_weight_tensor,
    validar,
    collate_omitir_nulos,
)

TRAIN_INDEX_PATH = CACHE / "train_index_1000.csv"
VAL_INDEX_PATH = CACHE / "val_index_200.csv"
HIST_PATH = CACHE / "historial_1000.json"
PLOT_PATH = CACHE / "historial_1000.png"
METRICAS_PATH = CACHE / "metricas_1000.csv"
PRED_PATH = CACHE / "pred_study_200.csv"
BEST_MODEL_PATH = MODELS / "best_efficientnet_b0_1000.pt"
EPOCHS = 5


def main() -> None:
    assert TRAIN_IMAGES.exists(), TRAIN_IMAGES
    train_df, series_df, labels = load_tables()

    study_ids = train_df["StudyInstanceUID"].unique()
    train_ids, val_ids = train_test_split(study_ids, test_size=0.20, random_state=42)
    train_ids_1000 = list(map(str, train_ids[:1000]))
    val_ids_200 = list(map(str, val_ids[:200]))

    print("Train:", len(train_ids_1000))
    print("Validation:", len(val_ids_200))
    print("Intersección:", len(set(train_ids_1000) & set(val_ids_200)))

    positivos_train = train_df[train_df["StudyInstanceUID"].isin(train_ids_1000)][labels].sum()
    positivos_val = train_df[train_df["StudyInstanceUID"].isin(val_ids_200)][labels].sum()
    balance_df = pd.DataFrame(
        {
            "Etiqueta": labels,
            "Positivos_Train": positivos_train.values.astype(int),
            "Positivos_Val": positivos_val.values.astype(int),
        }
    )
    print(balance_df.to_string(index=False))
    zero_val = list(balance_df.loc[balance_df["Positivos_Val"] == 0, "Etiqueta"])
    assert not zero_val, f"Etiquetas sin positivos en val: {zero_val}"

    if TRAIN_INDEX_PATH.exists() and VAL_INDEX_PATH.exists():
        print("Cargando índice cacheado")
        train_index = pd.read_csv(TRAIN_INDEX_PATH)
        val_index = pd.read_csv(VAL_INDEX_PATH)
        train_index["StudyInstanceUID"] = train_index["StudyInstanceUID"].astype(str)
        val_index["StudyInstanceUID"] = val_index["StudyInstanceUID"].astype(str)
    else:
        print("Construyendo índice train (1000 estudios)...")
        train_index = construir_indice(series_df, train_ids_1000, 5)
        print("Construyendo índice val (200 estudios)...")
        val_index = construir_indice(series_df, val_ids_200, 5)
        train_index.to_csv(TRAIN_INDEX_PATH, index=False)
        val_index.to_csv(VAL_INDEX_PATH, index=False)

    print("Ejemplos 2.5D Train:", len(train_index))
    print("Ejemplos 2.5D Val:", len(val_index))
    print("Estudios train encontrados:", train_index["StudyInstanceUID"].nunique())
    print("Estudios val encontrados:", val_index["StudyInstanceUID"].nunique())

    targets = train_df.set_index("StudyInstanceUID")[labels].astype(np.float32).to_dict("index")
    train_dataset = Knee25DDataset(train_index, targets, labels)
    val_dataset = Knee25DDataset(val_index, targets, labels)
    print("Train Dataset:", len(train_dataset))
    print("Val Dataset:", len(val_dataset))

    x_test, y_test, study_test = train_dataset[0]
    print("Imagen:", tuple(x_test.shape))
    print("Etiquetas:", tuple(y_test.shape))
    print("Study:", study_test)
    assert tuple(x_test.shape) == (3, 224, 224)
    assert tuple(y_test.shape) == (12,)

    train_loader = DataLoader(
        train_dataset, batch_size=8, shuffle=True, num_workers=0, collate_fn=collate_omitir_nulos
    )
    val_loader = DataLoader(
        val_dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_omitir_nulos
    )
    xb, yb, _ = next(iter(train_loader))
    print("Batch imágenes:", tuple(xb.shape))
    print("Batch etiquetas:", tuple(yb.shape))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Dispositivo:", device)

    model = crear_efficientnet_b0(len(labels), freeze_features=True).to(device)
    print("Modelo:", next(model.parameters()).device)

    pos_weight = pos_weight_tensor(train_df, train_ids_1000, labels, device)
    for label, peso in zip(labels, pos_weight.cpu().numpy()):
        print(f"{label:25s}: {peso:.2f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")
    historial_1000 = []

    for epoch in range(EPOCHS):
        print(f"\n===== ÉPOCA {epoch + 1}/{EPOCHS} =====")
        train_loss = entrenar_epoch(model, train_loader, optimizer, criterion, device)
        val_result = validar(model, val_loader, criterion, device)
        val_loss = val_result["loss"]
        historial_1000.append(
            {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss}
        )
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss:   {val_loss:.4f}")
        HIST_PATH.write_text(json.dumps(historial_1000, indent=2))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("✓ Mejor modelo guardado")

    historial_1000_df = pd.DataFrame(historial_1000)
    print(historial_1000_df.to_string(index=False))

    plt.figure(figsize=(8, 5))
    plt.plot(historial_1000_df["epoch"], historial_1000_df["train_loss"], marker="o", label="Train")
    plt.plot(historial_1000_df["epoch"], historial_1000_df["val_loss"], marker="o", label="Validation")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=140)
    plt.close()
    print("Gráfica:", PLOT_PATH)

    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    print("Mejor modelo cargado")

    val_result = validar(model, val_loader, criterion, device)
    print("Validation loss:", val_result["loss"])

    pred_25d_df = pd.DataFrame(val_result["probs"], columns=labels)
    pred_25d_df.insert(0, "StudyInstanceUID", val_result["studies"])
    pred_study_df = pred_25d_df.groupby("StudyInstanceUID")[labels].mean().reset_index()
    print("Rodillas predichas:", pred_study_df.shape)
    pred_study_df.to_csv(PRED_PATH, index=False)

    true_study_df = train_df[
        train_df["StudyInstanceUID"].isin(pred_study_df["StudyInstanceUID"])
    ][["StudyInstanceUID"] + labels].copy()
    eval_df = true_study_df.merge(pred_study_df, on="StudyInstanceUID", suffixes=("_true", "_prob"))

    y_true_study = np.column_stack([eval_df[f"{label}_true"].values for label in labels])
    y_prob_study = np.column_stack([eval_df[f"{label}_prob"].values for label in labels])
    y_pred_study = (y_prob_study >= 0.5).astype(int)

    f1_macro = f1_score(y_true_study, y_pred_study, average="macro", zero_division=0)
    f1_micro = f1_score(y_true_study, y_pred_study, average="micro", zero_division=0)
    print("F1 Macro:", f1_macro)
    print("F1 Micro:", f1_micro)

    resultados = []
    for i, label in enumerate(labels):
        resultados.append(
            {
                "Etiqueta": label,
                "Positivos": int(y_true_study[:, i].sum()),
                "F1": float(f1_score(y_true_study[:, i], y_pred_study[:, i], zero_division=0)),
            }
        )
    metricas_1000_df = pd.DataFrame(resultados)
    print(metricas_1000_df.to_string(index=False))
    metricas_1000_df.to_csv(METRICAS_PATH, index=False)

    HIST_PATH.write_text(
        json.dumps(
            {
                "historial": historial_1000,
                "best_val_loss": float(best_val_loss),
                "val_loss_best": float(val_result["loss"]),
                "f1_macro": float(f1_macro),
                "f1_micro": float(f1_micro),
                "n_train_25d": int(len(train_index)),
                "n_val_25d": int(len(val_index)),
                "n_train_studies": int(train_index["StudyInstanceUID"].nunique()),
                "n_val_studies": int(pred_study_df.shape[0]),
                "metricas": resultados,
            },
            indent=2,
        )
    )
    print("OK", HIST_PATH)


if __name__ == "__main__":
    main()
