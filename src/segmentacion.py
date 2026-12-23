"""Segmentación hoja/fondo: métodos, limpieza de máscaras y métricas.

Lo usa el notebook 03 (comparación de métodos y segmentación de las 6000
imágenes) y los notebooks siguientes, que leen las máscaras guardadas.

Convención: una máscara es una imagen uint8 del mismo alto y ancho que la
original, con 255 en la hoja y 0 en el fondo.
"""
from pathlib import Path

import cv2
import numpy as np

from src.datos import image_path, read_rgb, segmented_ref_path

# Umbrales HSV en la escala de OpenCV (H: 0-179, S y V: 0-255)
HSV_LOWER_2021, HSV_UPPER_2021 = (0, 55, 40), (178, 255, 255)  # informe de 2021
HSV_LOWER, HSV_UPPER = (15, 40, 40), (95, 255, 255)            # ajustados con datos (notebook 03)


# ------------------------------------------------------------------ utilidades
def apply_mask(img, mask):
    """Pone en negro los píxeles de fondo de una imagen."""
    return img * (mask > 0)[..., None].astype(img.dtype)


def clean_mask(mask):
    """Conserva solo el objeto más grande (la hoja) y rellena sus huecos internos."""
    binaria = (mask > 0).astype(np.uint8)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    if n <= 1:                       # no hay ningún objeto
        return np.zeros_like(binaria)
    mayor = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])   # el 0 es el fondo
    hoja = np.where(etiquetas == mayor, 255, 0).astype(np.uint8)

    # Relleno de huecos: se inunda el fondo desde el borde; lo que no se alcanza es hueco
    alto, ancho = hoja.shape
    borde = cv2.copyMakeBorder(hoja, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inundado = borde.copy()
    cv2.floodFill(inundado, np.zeros((alto + 4, ancho + 4), np.uint8), (0, 0), 255)
    huecos = cv2.bitwise_not(inundado)[1:-1, 1:-1]
    return cv2.bitwise_or(hoja, huecos)


def leaf_fraction(mask):
    """Fracción de la imagen que es hoja (0 a 1)."""
    return float((mask > 0).mean())


# ------------------------------------------------------------------ métricas
def dice(a, b):
    """Coeficiente de Dice entre dos máscaras (1 = idénticas)."""
    a, b = a > 0, b > 0
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(a, b).sum() / total)


def iou(a, b):
    """Intersección sobre unión (índice de Jaccard) entre dos máscaras."""
    a, b = a > 0, b > 0
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def reference_mask(segmented_rgb, threshold=20):
    """Máscara de referencia a partir de la imagen segmentada de PlantVillage (fondo negro)."""
    return clean_mask((segmented_rgb.max(axis=2) > threshold).astype(np.uint8))


# ------------------------------------------------------------------ métodos
def _blur(img):
    """Filtro gaussiano 5x5, el elegido en el notebook 02."""
    return cv2.GaussianBlur(img, (5, 5), 0)


def otsu_mask(img):
    """Otsu sobre la escala de grises. La hoja es más oscura que el fondo."""
    gris = _blur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
    t, mask = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask, t


def otsu_saturation_mask(img):
    """Otsu sobre el canal de saturación (S de HSV). La hoja está más saturada que el fondo."""
    s = cv2.cvtColor(_blur(img), cv2.COLOR_RGB2HSV)[..., 1]
    t, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, t


def hsv_mask(img, lower=HSV_LOWER, upper=HSV_UPPER):
    """Píxeles cuyo H, S y V están dentro de los rangos [lower, upper]."""
    hsv = cv2.cvtColor(_blur(img), cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, lower, upper)


def meanshift_hsv_mask(img, sp=10, sr=25):
    """meanShift (aplana la textura y las sombras) seguido del filtro HSV."""
    return hsv_mask(cv2.pyrMeanShiftFiltering(img, sp, sr))


def kmeans_mask(img, seed=0):
    """K-means con k=2 sobre los colores HSV; la hoja es el grupo más saturado."""
    hsv = cv2.cvtColor(_blur(img), cv2.COLOR_RGB2HSV)
    datos = hsv.reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(seed)  # resultado reproducible
    criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, etiquetas, centros = cv2.kmeans(datos, 2, None, criterio, 3, cv2.KMEANS_PP_CENTERS)
    hoja = int(np.argmax(centros[:, 1]))   # columna 1 = saturación
    return np.where(etiquetas.reshape(hsv.shape[:2]) == hoja, 255, 0).astype(np.uint8)


def _grabcut_result(gc_mask):
    """Convierte las etiquetas de GrabCut en una máscara 0/255."""
    hoja = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    return np.where(hoja, 255, 0).astype(np.uint8)


def grabcut_rect(img, margin=8, iters=5):
    """GrabCut "manual": rectángulo de toda la imagen menos un margen (así se hizo en 2021)."""
    alto, ancho = img.shape[:2]
    gc = np.zeros((alto, ancho), np.uint8)
    rect = (margin, margin, ancho - 2 * margin, alto - 2 * margin)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gc, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    return _grabcut_result(gc)


def grabcut_init_mask(img, core=15, band=15):
    """Etiquetas iniciales de GrabCut a partir de la máscara HSV ajustada.

    - Hoja segura (GC_FGD): interior de la máscara HSV, erosionada `core` píxeles.
    - Probable hoja (GC_PR_FGD): resto de la máscara HSV.
    - Probable fondo (GC_PR_BGD): franja de `band` píxeles alrededor de la máscara.
    - Fondo seguro (GC_BGD): todo lo demás.
    """
    base = clean_mask(hsv_mask(img))
    kernel = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    interior = cv2.erode(base, kernel(core))
    alrededor = cv2.dilate(base, kernel(band))

    gc = np.full(base.shape, cv2.GC_BGD, np.uint8)
    gc[alrededor > 0] = cv2.GC_PR_BGD
    gc[base > 0] = cv2.GC_PR_FGD
    gc[interior > 0] = cv2.GC_FGD
    return gc


def grabcut_auto(img, iters=5):
    """GrabCut automático: se inicializa con la máscara HSV, sin intervención manual.

    Si GrabCut "colapsa" (su máscara queda en menos de la mitad del área que
    encontró HSV), se usa como respaldo el GrabCut con rectángulo. Pasa en pocas
    hojas muy pálidas, cuyo color casi no está saturado.
    """
    gc = grabcut_init_mask(img)
    area_hsv = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).mean()
    hay_hoja = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).any()
    hay_fondo = np.isin(gc, (cv2.GC_BGD, cv2.GC_PR_BGD)).any()
    if not (hay_hoja and hay_fondo):          # caso extremo: HSV no encontró la hoja
        return grabcut_rect(img, iters=iters)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    mask = clean_mask(_grabcut_result(gc))
    if leaf_fraction(mask) < 0.5 * area_hsv:  # GrabCut colapsó: respaldo con rectángulo
        return clean_mask(grabcut_rect(img, iters=iters))
    return mask


# ------------------------------------------------------------------ uso masivo
def segment_file(args):
    """Segmenta una imagen del manifiesto con GrabCut automático y guarda la máscara.

    `args` = (root, rel_path, mask_dir). Devuelve (rel_path, fracción de hoja,
    Dice frente a la referencia de PlantVillage). Pensada para usarse con un
    pool de hilos (ThreadPoolExecutor.map).
    """
    root, rel_path, mask_dir = args
    img = read_rgb(image_path(root, rel_path))
    mask = grabcut_auto(img)

    destino = (Path(mask_dir) / rel_path).with_suffix(".png")
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino), mask)

    ref = reference_mask(read_rgb(segmented_ref_path(root, rel_path)))
    return rel_path, leaf_fraction(mask), dice(mask, ref)
