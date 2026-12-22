"""Diagramas de bloques sencillos con matplotlib.

Se usan en los notebooks para documentar el flujo de cada etapa del proyecto.
Cada bloque se define por su posición (x, y) en una cuadrícula y su texto; las
flechas conectan bloques por su nombre.

Ejemplo
-------
>>> bloques = {
...     "a": (0, 0, "Entrada"),
...     "b": (1, 0, "Proceso"),
... }
>>> dibujar_diagrama(bloques, [("a", "b")], titulo="Ejemplo")
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Colores por tipo de bloque (paleta suave, legible en fondo blanco)
COLORES = {
    "datos": "#dbe9f6",     # entradas / archivos
    "proceso": "#e3f1e1",   # pasos de procesamiento
    "salida": "#fbe5c8",    # resultados que usan otros notebooks
    "train": "#cfe3f3",
    "val": "#fde2b8",
    "test": "#f6c9c9",
}


def dibujar_diagrama(bloques, flechas, titulo="", ancho=2.6, alto=0.9,
                     figsize=(10, 4), archivo=None):
    """Dibuja un diagrama de bloques y, si se indica, lo guarda como imagen.

    Parámetros
    ----------
    bloques : dict
        nombre -> (x, y, texto) o (x, y, texto, tipo). `tipo` es una clave de
        COLORES (por defecto "proceso").
    flechas : list of tuple
        Pares (origen, destino) con los nombres de los bloques a conectar.
        Se puede añadir un tercer elemento "h" para que la flecha salga del
        costado del bloque aunque estén en distinta fila: (origen, destino, "h").
    titulo : str
        Título del diagrama.
    ancho, alto : float
        Tamaño de cada bloque en unidades de la cuadrícula.
    figsize : tuple
        Tamaño de la figura en pulgadas.
    archivo : str or Path, optional
        Ruta donde guardar la figura (PNG).
    """
    fig, ax = plt.subplots(figsize=figsize)

    for x, y, texto, *tipo in bloques.values():
        color = COLORES[tipo[0] if tipo else "proceso"]
        caja = FancyBboxPatch((x - ancho / 2, y - alto / 2), ancho, alto,
                              boxstyle="round,pad=0.02,rounding_size=0.12",
                              facecolor=color, edgecolor="#4a4a4a", linewidth=1.1)
        ax.add_patch(caja)
        ax.text(x, y, texto, ha="center", va="center", fontsize=9)

    for origen, destino, *modo in flechas:
        x0, y0 = bloques[origen][:2]
        x1, y1 = bloques[destino][:2]
        # La flecha sale del borde del bloque, no del centro
        if y0 == y1 or modo == ["h"]:       # conexión por los costados
            dx = ancho / 2 if x1 > x0 else -ancho / 2
            inicio, fin = (x0 + dx, y0), (x1 - dx, y1)
        else:                               # distinto nivel: de borde a borde
            dy = alto / 2 if y1 > y0 else -alto / 2
            inicio, fin = (x0, y0 + dy), (x1, y1 - dy)
        ax.add_patch(FancyArrowPatch(inicio, fin, arrowstyle="-|>",
                                     mutation_scale=14, color="#4a4a4a",
                                     linewidth=1.1))

    xs = [b[0] for b in bloques.values()]
    ys = [b[1] for b in bloques.values()]
    ax.set_xlim(min(xs) - ancho / 2 - 0.2, max(xs) + ancho / 2 + 0.2)
    ax.set_ylim(min(ys) - alto / 2 - 0.2, max(ys) + alto / 2 + 0.2)
    ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo, fontsize=11, pad=10)
    plt.tight_layout()
    if archivo is not None:
        fig.savefig(archivo, bbox_inches="tight", facecolor="white")
    plt.show()
