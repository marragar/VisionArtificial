"""Prueba el modelo entrenado sobre imágenes, una carpeta, un vídeo o la webcam.

Uso:
    python scripts/probar.py foto.jpg                # una imagen
    python scripts/probar.py carpeta/                # todas las imágenes de una carpeta
    python scripts/probar.py video.mp4               # un vídeo
    python scripts/probar.py 0                       # webcam (en tiempo real)
    python scripts/probar.py foto.jpg --modelo runs/detect/otro/weights/best.pt

Las imágenes con las detecciones dibujadas se guardan en runs/detect/prediccion*/.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def ultimo_modelo():
    """Devuelve el best.pt del entrenamiento más reciente en runs/detect/."""
    modelos = sorted((RAIZ / 'runs' / 'detect').glob('*/weights/best.pt'), key=lambda p: p.stat().st_mtime)
    if not modelos:
        raise SystemExit('No hay ningún modelo entrenado en runs/detect/. Ejecuta antes scripts/entrenar.py')
    return modelos[-1]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('fuente', help="imagen, carpeta, vídeo o '0' para la webcam")
parser.add_argument('--modelo', type=Path, help='ruta a un .pt (por defecto, el último entrenado)')
parser.add_argument('--confianza', type=float, default=0.25, help='confianza mínima de las detecciones')
args = parser.parse_args()

ruta_modelo = args.modelo or ultimo_modelo()
print(f'Usando el modelo {ruta_modelo}')
model = YOLO(ruta_modelo)

es_webcam = args.fuente.isdigit()
resultados = model.predict(
    source=int(args.fuente) if es_webcam else args.fuente,
    conf=args.confianza,
    show=es_webcam,          # en la webcam muestra una ventana en directo (pulsa q para salir)
    save=not es_webcam,
    project=str(RAIZ / 'runs' / 'detect'),
    name='prediccion',
    stream=True,
)

for r in resultados:
    if es_webcam:
        continue
    nombre = Path(r.path).name
    if len(r.boxes) == 0:
        print(f'{nombre}: ninguna cara detectada')
    for caja in r.boxes:
        print(f'{nombre}: {r.names[int(caja.cls)]} ({float(caja.conf):.0%})')
