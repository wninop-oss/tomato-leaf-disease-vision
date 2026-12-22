"""Preprocesamiento: escala de grises, filtros de suavizado, métricas y ruido.

Lo usan el notebook 02 (donde se comparan los filtros) y los notebooks
siguientes (que aplican el filtro elegido antes de segmentar).
"""
import cv2
import numpy as np

# Pesos de la conversión a gris (recomendación ITU-R BT.601), en orden R, G, B
GRAY_WEIGHTS = (0.2989, 0.5870, 0.1140)


def to_gray(rgb):
    """Convierte una imagen RGB (uint8) a escala de grises (uint8)."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# Filtros de suavizado: cada uno recibe la imagen y el tamaño k del kernel (k x k)
FILTERS = {
    "Promedio": lambda img, k: cv2.blur(img, (k, k)),
    "Gaussiano": lambda img, k: cv2.GaussianBlur(img, (k, k), 0),  # sigma automático según k
    "Mediana": lambda img, k: cv2.medianBlur(img, k),
}


def mse(a, b):
    """Error cuadrático medio entre dos imágenes (0 = idénticas)."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff ** 2))


def psnr(a, b, max_value=255.0):
    """Relación señal a ruido de pico, en dB (mayor = más parecidas)."""
    error = mse(a, b)
    return float("inf") if error == 0 else float(10 * np.log10(max_value ** 2 / error))


def add_gaussian_noise(img, sigma, rng=None):
    """Suma ruido gaussiano de desviación `sigma` (en niveles de gris)."""
    rng = np.random.default_rng(rng)
    noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper(img, fraction, rng=None):
    """Pone en blanco (255) o negro (0) una fracción `fraction` de los píxeles."""
    rng = np.random.default_rng(rng)
    noisy = img.copy()
    mask = rng.random(img.shape) < fraction
    noisy[mask] = rng.choice([0, 255], size=mask.sum())
    return noisy
