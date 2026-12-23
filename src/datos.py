"""Acceso a los datos del proyecto: rutas, manifiesto y lectura de imágenes.

Todos los notebooks a partir del 02 usan estas funciones, así leen exactamente
las mismas imágenes que eligió el notebook 01 (archivo data/manifest.csv).
"""
from pathlib import Path

import subprocess

import numpy as np
import pandas as pd
from PIL import Image

# Carpetas de PlantVillage dentro del proyecto
PV_SUBDIR = Path("data") / "raw" / "PlantVillage-Dataset"
IMG_SUBDIR = PV_SUBDIR / "raw" / "color"       # imágenes originales (notebook 01)
SEG_SUBDIR = PV_SUBDIR / "raw" / "segmented"   # versión segmentada por PlantVillage (notebook 03)

# Nombres de las clases en el orden de su etiqueta: CLASS_NAMES_ES[label]
CLASS_NAMES_ES = [
    "Mancha bacteriana",           # 0
    "Tizón temprano",              # 1
    "Sana",                        # 2
    "Tizón tardío",                # 3
    "Mancha foliar por Septoria",  # 4
    "Virus del rizado amarillo",   # 5
]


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


def segmented_ref_path(root, rel_path):
    """Ruta de la versión segmentada por PlantVillage de una imagen del manifiesto.

    PlantVillage guarda cada imagen segmentada con el mismo nombre más el
    sufijo "_final_masked.jpg", en la carpeta raw/segmented/.
    """
    rel_path = Path(rel_path)
    nombre = rel_path.stem + "_final_masked.jpg"
    return Path(root) / SEG_SUBDIR / rel_path.parent / nombre


def download_segmented(root, folders):
    """Añade al clon de PlantVillage las carpetas segmentadas de las clases indicadas.

    Usa el mismo clon parcial del notebook 01 (git sparse-checkout), así que solo
    descarga las carpetas que faltan.
    """
    pv_dir = Path(root) / PV_SUBDIR
    faltan = [f for f in folders if not (Path(root) / SEG_SUBDIR / f).is_dir()]
    if not faltan:
        print("Las imágenes segmentadas ya están descargadas.")
        return
    subprocess.run(["git", "sparse-checkout", "add", *[f"raw/segmented/{f}/" for f in faltan]],
                   cwd=pv_dir, check=True)
    print("Descarga completa:", len(faltan), "carpetas.")
