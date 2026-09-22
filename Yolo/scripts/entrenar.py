"""Entrena YOLOv8 para detectar emociones faciales, lo valida y lo exporta a ONNX.

Uso:
    python scripts/entrenar.py                       # entrenamiento completo (100 épocas)
    python scripts/entrenar.py --epocas 1 --imgsz 320 --fraccion 0.1   # prueba rápida
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent
DATA_YAML = RAIZ / 'data.yaml'

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--epocas', type=int, default=100)
parser.add_argument('--imgsz', type=int, default=640, help='tamaño de las imágenes de entrada')
parser.add_argument('--batch', type=int, default=16)
parser.add_argument('--fraccion', type=float, default=1.0, help='fracción del set de train a usar (0-1)')
parser.add_argument('--nombre', default='yoloexp_emociones', help='nombre del experimento en runs/detect/')
args = parser.parse_args()

# Modelo preentrenado YOLOv8 nano (se puede cambiar por yolov8s.pt, yolov8m.pt, etc.)
model = YOLO(RAIZ / 'modelos' / 'yolov8n.pt')

# Entrenar
model.train(
    data=str(DATA_YAML),
    epochs=args.epocas,
    imgsz=args.imgsz,
    batch=args.batch,
    fraction=args.fraccion,
    project=str(RAIZ / 'runs' / 'detect'),
    name=args.nombre,
)

# Validar y exportar el mejor modelo del entrenamiento
best_path = Path(model.trainer.save_dir) / 'weights' / 'best.pt'
best_model = YOLO(best_path)
metrics = best_model.val(data=str(DATA_YAML), imgsz=args.imgsz)
print(f"mAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}")

best_model.export(format='onnx', imgsz=args.imgsz, opset=20)  # opset máximo que soportan torch y onnxruntime
print(f"Modelo guardado en {best_path}")
