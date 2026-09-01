"""Pipeline 2.5D: DICOM → triplete → Dataset → train/val."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

BASE = Path(os.environ["BASE_PATH"])
TRAIN_CSV = BASE / os.environ.get("TRAIN_CSV", "train_cursor.csv")
SERIES_CSV = BASE / "train_series.csv"
TRAIN_IMAGES = BASE / "dataset_extraido" / "train_series"
CACHE = ROOT / "cache"
MODELS = ROOT / "models"
CACHE.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_df = pd.read_csv(TRAIN_CSV)
    series_df = pd.read_csv(SERIES_CSV)
    train_df["StudyInstanceUID"] = train_df["StudyInstanceUID"].astype(str)
    series_df["StudyInstanceUID"] = series_df["StudyInstanceUID"].astype(str)
    series_df["SeriesInstanceUID"] = series_df["SeriesInstanceUID"].astype(str)
    labels = [c for c in train_df.columns if c not in ["StudyInstanceUID", "Report"]]
    if len(labels) != 12:
        raise ValueError(f"Se esperaban 12 etiquetas, hay {len(labels)}: {labels}")
    if int(train_df[labels].isna().sum().sum()) != 0:
        raise ValueError("Hay etiquetas vacías en train_df")
    return train_df, series_df, labels


def posicion_corte(ds) -> float:
    try:
        orientacion = np.asarray(ds.ImageOrientationPatient, dtype=np.float32)
        posicion = np.asarray(ds.ImagePositionPatient, dtype=np.float32)
        normal = np.cross(orientacion[:3], orientacion[3:])
        return float(np.dot(posicion, normal))
    except Exception:
        return float(getattr(ds, "InstanceNumber", 0))


def seleccionar_centros(n_cortes: int, cantidad: int = 5) -> list[int]:
    if n_cortes < 3:
        return []
    indices = np.linspace(1, n_cortes - 2, min(cantidad, n_cortes - 2))
    return np.unique(indices.astype(int)).tolist()


def obtener_cortes_ordenados(series_path: Path) -> list[dict]:
    cortes_serie = []
    for archivo in series_path.glob("*.dcm"):
        try:
            ds = pydicom.dcmread(archivo, stop_before_pixels=True)
            cortes_serie.append({"path": archivo, "position": posicion_corte(ds)})
        except Exception as e:
            print("Error leyendo:", archivo, e)
    return sorted(cortes_serie, key=lambda x: x["position"])


def construir_indice(
    series_df: pd.DataFrame,
    study_ids,
    centros_por_serie: int = 5,
    train_images: Path | None = None,
) -> pd.DataFrame:
    train_images = train_images or TRAIN_IMAGES
    registros = []
    study_ids = set(map(str, study_ids))
    metadata = series_df[series_df["StudyInstanceUID"].isin(study_ids)]
    n_series = len(metadata)
    for i, (_, row) in enumerate(metadata.iterrows(), start=1):
        if i % 25 == 0 or i == n_series:
            print(f"  índice series {i}/{n_series}")
        series_path = train_images / row["StudyInstanceUID"] / row["SeriesInstanceUID"]
        if not series_path.exists():
            continue
        cortes_serie = obtener_cortes_ordenados(series_path)
        n = len(cortes_serie)
        if n < 3:
            continue
        for centro in seleccionar_centros(n, cantidad=centros_por_serie):
            registros.append(
                {
                    "StudyInstanceUID": row["StudyInstanceUID"],
                    "SeriesInstanceUID": row["SeriesInstanceUID"],
                    "Anatomical_Plane": row["Anatomical_Plane"],
                    "Fluid_Sensitive": row.get("Fluid_Sensitive", np.nan),
                    "Fat_Suppression": row.get("Fat_Suppression", np.nan),
                    "path_anterior": str(cortes_serie[centro - 1]["path"]),
                    "path_central": str(cortes_serie[centro]["path"]),
                    "path_siguiente": str(cortes_serie[centro + 1]["path"]),
                }
            )
    return pd.DataFrame(registros)


def _a_2d(img: np.ndarray) -> np.ndarray:
    img = np.squeeze(np.asarray(img))
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        if img.shape[-1] <= 4:
            return img[..., 0]
        return img[img.shape[0] // 2]
    raise ValueError(f"MRI con forma inesperada: {img.shape}")


def _pixel_array_robusto(ds) -> np.ndarray:
    """Algunos DICOM dicen 16 bits y traen 8 (bytes = la mitad)."""
    try:
        return np.asarray(ds.pixel_array)
    except Exception:
        pass

    rows = int(ds.Rows)
    cols = int(ds.Columns)
    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    raw = bytes(ds.PixelData)
    n_pix = rows * cols * samples
    n = min(len(raw), n_pix)
    arr = np.frombuffer(raw, dtype=np.uint8, count=n)
    if arr.size < n_pix:
        arr = np.pad(arr, (0, n_pix - arr.size))
    arr = arr[:n_pix].reshape(rows, cols) if samples == 1 else arr[:n_pix].reshape(rows, cols, samples)[..., 0]
    return arr


def leer_mri(path) -> np.ndarray:
    ds = pydicom.dcmread(path)
    img = _a_2d(_pixel_array_robusto(ds)).astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = img.max() - img
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    return (img - p1) / (p99 - p1 + 1e-8)


def crear_25d_desde_paths(path_anterior, path_central, path_siguiente) -> np.ndarray:
    imgs = [
        _a_2d(leer_mri(path_anterior)),
        _a_2d(leer_mri(path_central)),
        _a_2d(leer_mri(path_siguiente)),
    ]
    alto, ancho = imgs[1].shape[-2], imgs[1].shape[-1]
    alineadas = []
    for img in imgs:
        if img.shape != (alto, ancho):
            t = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            t = F.interpolate(t, size=(alto, ancho), mode="bilinear", align_corners=False)
            img = t.squeeze().numpy()
        alineadas.append(img)
    return np.stack(alineadas, axis=0)


class Knee25DDataset(Dataset):
    def __init__(self, indice_df, targets, labels, image_size=224):
        self.df = indice_df.reset_index(drop=True)
        self.targets = targets
        self.labels = labels
        self.image_size = image_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        study_uid = row["StudyInstanceUID"]
        try:
            img25d = crear_25d_desde_paths(
                row["path_anterior"], row["path_central"], row["path_siguiente"]
            )
        except Exception as e:
            print(f"Saltando 2.5D {idx} ({study_uid[:24]}…): {e}")
            return None
        x = torch.tensor(img25d, dtype=torch.float32).unsqueeze(0)
        x = F.interpolate(
            x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
        ).squeeze(0)
        x = (x - self.mean) / self.std
        y = torch.tensor(
            [self.targets[study_uid][label] for label in self.labels],
            dtype=torch.float32,
        )
        return x, y, study_uid


def collate_omitir_nulos(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return default_collate(batch)


def crear_efficientnet_b0(n_labels: int, freeze_features: bool = True) -> nn.Module:
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_labels)
    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False
    return model


def pos_weight_tensor(train_df, study_ids, labels, device) -> torch.Tensor:
    subset = train_df[train_df["StudyInstanceUID"].isin(list(map(str, study_ids)))]
    positivos = subset[labels].sum(axis=0)
    negativos = len(subset) - positivos
    pesos = np.clip((negativos / (positivos + 1e-6)).values, 1.0, 10.0)
    return torch.tensor(pesos, dtype=torch.float32, device=device)


def entrenar_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch_idx, batch in enumerate(loader):
        if batch is None:
            continue
        images, labels, _ = batch
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        if batch_idx % 20 == 0:
            print(f"  Batch {batch_idx} | Loss {loss.item():.4f}")
    return total_loss / max(n_batches, 1)


def validar(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_probs, all_targets, all_studies = [], [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            images, labels, studies = batch
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            n_batches += 1
            all_probs.append(torch.sigmoid(logits).cpu())
            all_targets.append(labels.cpu())
            all_studies.extend(studies)
    return {
        "loss": total_loss / max(n_batches, 1),
        "probs": torch.cat(all_probs).numpy(),
        "targets": torch.cat(all_targets).numpy(),
        "studies": all_studies,
    }
