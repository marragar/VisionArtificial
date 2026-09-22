"""Separa el dataset fuente en entrenamiento y validación con la estructura que espera YOLO.

Lee las imágenes de dataset/fuente/imagenes/<emocion>/ y sus etiquetas de
dataset/fuente/etiquetas/, y las copia a:
    dataset/images/{train,val}
    dataset/labels/{train,val}

Borra la división anterior y omite las imágenes sin etiqueta o con la etiqueta
vacía (son fotos con caras que no se han podido anotar; usarlas como fondo
enseñaría al modelo a ignorar caras).
"""
import random
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
FUENTE_IMAGENES = RAIZ / 'dataset' / 'fuente' / 'imagenes'
FUENTE_ETIQUETAS = RAIZ / 'dataset' / 'fuente' / 'etiquetas'
DESTINO = RAIZ / 'dataset'

VAL_RATIO = 0.12  # 12% validación
EXTENSIONES = {'.jpg', '.jpeg', '.png'}
SEMILLA = 42      # para que la división sea reproducible

for split in ('train', 'val'):
    shutil.rmtree(DESTINO / 'images' / split, ignore_errors=True)
    shutil.rmtree(DESTINO / 'labels' / split, ignore_errors=True)
    (DESTINO / 'images' / split).mkdir(parents=True, exist_ok=True)
    (DESTINO / 'labels' / split).mkdir(parents=True, exist_ok=True)


def tiene_etiqueta(imagen):
    etiqueta = FUENTE_ETIQUETAS / (imagen.stem + '.txt')
    return etiqueta.exists() and etiqueta.read_text().strip() != ''


# Busca en todas las subcarpetas de emociones
todas = sorted(p for p in FUENTE_IMAGENES.rglob('*') if p.suffix.lower() in EXTENSIONES)
imagenes = [p for p in todas if tiene_etiqueta(p)]
random.Random(SEMILLA).shuffle(imagenes)

val_count = int(len(imagenes) * VAL_RATIO)
val_imagenes = set(imagenes[:val_count])

for img in imagenes:
    split = 'val' if img in val_imagenes else 'train'
    etiqueta = FUENTE_ETIQUETAS / (img.stem + '.txt')
    shutil.copy2(img, DESTINO / 'images' / split / img.name)
    shutil.copy2(etiqueta, DESTINO / 'labels' / split / etiqueta.name)

print(f"Separación terminada: {len(imagenes) - val_count} train, {val_count} val "
      f"({len(todas) - len(imagenes)} imágenes omitidas por no tener etiqueta).")
