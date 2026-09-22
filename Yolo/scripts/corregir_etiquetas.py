"""Corrige las etiquetas de dataset/fuente/etiquetas/ usando la carpeta de cada imagen.

1. Cada imagen está en dataset/fuente/imagenes/<emocion>/, así que todas sus cajas
   reciben el ID de clase de esa emoción (según el orden de data.yaml).
2. Las imágenes sin cajas (sin .txt o con el .txt vacío) se anotan automáticamente
   con el detector de caras Haar de OpenCV, ajustando la caja al estilo de las
   anotaciones manuales. Esas imágenes se listan en dataset/fuente/autoetiquetadas.txt
   para poder revisarlas.

Antes de modificar nada guarda una copia en dataset/fuente/etiquetas_backup/.
Se puede ejecutar varias veces: el resultado es siempre el mismo.
"""
import shutil
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parent.parent
FUENTE = RAIZ / 'dataset' / 'fuente'
IMAGENES = FUENTE / 'imagenes'
ETIQUETAS = FUENTE / 'etiquetas'
BACKUP = FUENTE / 'etiquetas_backup'
LISTA_AUTO = FUENTE / 'autoetiquetadas.txt'
LISTA_SIN_CARA = FUENTE / 'sin_cara_detectada.txt'

EXTENSIONES = {'.jpg', '.jpeg', '.png'}

# Carpeta -> ID de clase (mismo orden que 'names' en data.yaml)
CLASE_POR_CARPETA = {
    'happiness': 0,  # Felicidad
    'anger': 1,      # Ira
    'disgust': 2,    # Desagradado
    'surprise': 3,   # Sorpresa
    'neutral': 4,    # Neutral
    'sadness': 5,    # Triste
    'fear': 6,       # Miedo
}

# Relación media entre las cajas manuales y las de Haar (medida sobre 300 imágenes):
# las manuales son un poco más estrechas, más altas y algo desplazadas hacia arriba.
ESCALA_ANCHO = 0.94
ESCALA_ALTO = 1.24
DESPLAZAMIENTO_Y = -0.03  # en proporción a la altura de la caja de Haar

detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def leer_cajas(ruta):
    if not ruta.exists():
        return []
    return [linea.split()[1:] for linea in ruta.read_text().splitlines() if linea.strip()]


def detectar_cara(ruta_imagen):
    """Devuelve la caja (xc, yc, w, h) normalizada de la cara más grande, o None."""
    imagen = cv2.imread(str(ruta_imagen))
    if imagen is None:
        return None
    alto, ancho = imagen.shape[:2]
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    # Primero con parámetros estrictos y, si no encuentra nada, más permisivos
    for vecinos in (5, 3):
        caras = detector.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=vecinos, minSize=(30, 30))
        if len(caras):
            break
    else:
        return None
    x, y, w, h = max(caras, key=lambda c: c[2] * c[3])
    xc = (x + w / 2) / ancho
    yc = (y + h / 2 + DESPLAZAMIENTO_Y * h) / alto
    bw = min(w * ESCALA_ANCHO / ancho, 1.0)
    bh = min(h * ESCALA_ALTO / alto, 1.0)
    # Recorta la caja para que no se salga de la imagen
    x1, y1 = max(xc - bw / 2, 0.0), max(yc - bh / 2, 0.0)
    x2, y2 = min(xc + bw / 2, 1.0), min(yc + bh / 2, 1.0)
    return [f'{(x1 + x2) / 2:.6f}', f'{(y1 + y2) / 2:.6f}', f'{x2 - x1:.6f}', f'{y2 - y1:.6f}']


if not BACKUP.exists():
    shutil.copytree(ETIQUETAS, BACKUP)
    print(f'Copia de seguridad en {BACKUP.relative_to(RAIZ)}')

# Se trabaja siempre a partir de la copia original para que el script sea repetible
auto, sin_cara, corregidas = [], [], 0
for carpeta, clase in CLASE_POR_CARPETA.items():
    for imagen in sorted((IMAGENES / carpeta).iterdir()):
        if imagen.suffix.lower() not in EXTENSIONES:
            continue
        nombre_txt = imagen.stem + '.txt'
        cajas = leer_cajas(BACKUP / nombre_txt)
        if cajas:
            corregidas += 1
        else:
            caja = detectar_cara(imagen)
            if caja is None:
                sin_cara.append(f'{carpeta}/{imagen.name}')
            else:
                cajas = [caja]
                auto.append(f'{carpeta}/{imagen.name}')
        lineas = [' '.join([str(clase)] + caja) for caja in cajas]
        (ETIQUETAS / nombre_txt).write_text(''.join(linea + '\n' for linea in lineas))

LISTA_AUTO.write_text('\n'.join(auto) + '\n')
LISTA_SIN_CARA.write_text('\n'.join(sin_cara) + '\n')
print(f'{corregidas} etiquetas manuales con la clase corregida')
print(f'{len(auto)} imágenes anotadas automáticamente (ver {LISTA_AUTO.relative_to(RAIZ)})')
print(f'{len(sin_cara)} imágenes sin cara detectada, quedan como fondo (ver {LISTA_SIN_CARA.relative_to(RAIZ)})')
