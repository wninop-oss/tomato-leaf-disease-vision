"""Acceso a los datos del proyecto: rutas, manifiesto y lectura de imágenes.

Todos los notebooks a partir del 02 usan estas funciones, así leen exactamente
las mismas imágenes que eligió el notebook 01 (archivo data/manifest.csv).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Carpeta donde el notebook 01 descarga las imágenes de PlantVillage
IMG_SUBDIR = Path("data") / "raw" / "PlantVillage-Dataset" / "raw" / "color"

# Nombres de las clases (label -> nombre), en el mismo orden del notebook 01
CLASS_NAMES_ES = {
    0: "Mancha bacteriana",
    1: "Tizón temprano",
    2: "Sana",
    3: "Tizón tardío",
    4: "Mancha foliar por Septoria",
    5: "Virus del rizado amarillo",
}


def load_manifest(root):
    """Lee data/manifest.csv (ruta, clase y partición de las 6000 imágenes).

    Si el archivo o las imágenes no existen, avisa que primero hay que correr
    el notebook 01.
    """
    root = Path(root)
    manifest_path = root / "data" / "manifest.csv"
    if not manifest_path.exists() or not (root / IMG_SUBDIR).is_dir():
        raise FileNotFoundError(
            "No se encontró data/manifest.csv o las imágenes en data/raw/. "
            "Ejecuta primero notebooks/01_datos_y_exploracion.ipynb."
        )
    return pd.read_csv(manifest_path)


def image_path(root, rel_path):
    """Ruta completa de una imagen a partir de la ruta relativa del manifiesto."""
    return Path(root) / IMG_SUBDIR / rel_path


def read_rgb(path):
    """Lee una imagen como arreglo RGB de tipo uint8 (alto x ancho x 3)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))
