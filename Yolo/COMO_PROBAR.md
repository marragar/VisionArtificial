# Cómo probar el proyecto

Guía paso a paso para poner el proyecto en marcha, entrenar el modelo y probarlo con tus propias imágenes o con la webcam. Todos los comandos se lanzan desde la raíz del proyecto (`Yolo/`).

## 1. Activar el entorno virtual

```bash
source venv/bin/activate
```

> **Importante:** actívalo siempre antes de ejecutar los scripts. Si falta alguna dependencia, Ultralytics la instala automáticamente con el `pip` que haya en el `PATH`. Sin el venv activado, ese `pip` es el del sistema o el de Anaconda, y acabaría instalando paquetes allí.

Si no existe el venv (por ejemplo, tras clonar el repo):

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Para comprobar que todo está bien instalado:

```bash
yolo version        # debe mostrar 8.4.6
```

## 2. Preparar el dataset

Solo es necesario la primera vez o si cambias las imágenes o etiquetas de `dataset/fuente/`.

```bash
python scripts/corregir_etiquetas.py   # asigna a cada caja la clase de su carpeta y anota las imágenes sin etiqueta
python scripts/dividir_dataset.py      # genera dataset/images y dataset/labels (88 % train / 12 % val)
```

Salida esperada del segundo script:

```
Separación terminada: 1869 train, 254 val (162 imágenes omitidas por no tener etiqueta).
```

## 3. Prueba rápida del entrenamiento (≈ 2 minutos en CPU)

Antes de lanzar el entrenamiento completo, conviene comprobar que todo el flujo funciona: entrenar, validar y exportar a ONNX.

```bash
python scripts/entrenar.py --epocas 1 --imgsz 320 --fraccion 0.1 --nombre prueba_rapida
```

Debe terminar con algo como:

```
mAP50: 0.009  mAP50-95: 0.003
ONNX: export success ✅ ... best.onnx
Modelo guardado en .../runs/detect/prueba_rapida/weights/best.pt
```

El mAP sale casi a 0 porque solo ha entrenado una época con el 10 % de los datos. Esta prueba solo sirve para ver que no hay errores. Después puedes borrarla con `rm -rf runs/detect/prueba_rapida`.

## 4. Entrenamiento completo

```bash
python scripts/entrenar.py
```

Son 100 épocas a 640 px. **Con GPU tarda de minutos a una hora; en CPU, varias horas.** Para acortarlo en CPU:

```bash
python scripts/entrenar.py --epocas 30 --imgsz 416
```

Si se interrumpe, se puede reanudar con:

```bash
yolo train resume model=runs/detect/yoloexp_emociones/weights/last.pt
```

### Qué mirar al terminar

Todo queda en `runs/detect/yoloexp_emociones/`:

| Archivo | Qué muestra |
|---|---|
| `results.png` | Evolución de las pérdidas y del mAP por época. Las pérdidas de validación deberían bajar. |
| `confusion_matrix_normalized.png` | Qué emociones confunde entre sí. |
| `val_batch0_pred.jpg` | Predicciones sobre imágenes de validación, para comparar con `val_batch0_labels.jpg`. |
| `weights/best.pt` | Mejor modelo (el que usa `probar.py`). |
| `weights/best.onnx` | El mismo modelo en ONNX, para usarlo fuera de Python o de PyTorch. |

El script también imprime el **mAP50**, la métrica principal (de 0 a 1, cuanto más alto mejor).

## 5. Probar el modelo

`scripts/probar.py` usa automáticamente el `best.pt` del entrenamiento más reciente.

```bash
# Una imagen
python scripts/probar.py mi_foto.jpg

# Todas las imágenes de una carpeta (por ejemplo, las de validación)
python scripts/probar.py dataset/images/val

# Un vídeo
python scripts/probar.py video.mp4

# Webcam en tiempo real (pulsa q para salir)
python scripts/probar.py 0
```

Por cada imagen muestra la emoción detectada y su confianza:

```
mi_foto.jpg: Felicidad (87%)
otra.jpg: ninguna cara detectada
```

Las imágenes con las cajas dibujadas se guardan en `runs/detect/prediccion*/`.

Opciones útiles:

```bash
# Usar otro modelo (también vale el .onnx)
python scripts/probar.py mi_foto.jpg --modelo runs/detect/yoloexp_emociones/weights/best.onnx

# Mostrar también las detecciones con poca confianza (por defecto 0.25)
python scripts/probar.py mi_foto.jpg --confianza 0.1
```

## Problemas frecuentes

| Problema | Solución |
|---|---|
| `No hay ningún modelo entrenado en runs/detect/` | Ejecuta antes `scripts/entrenar.py` (paso 3 o 4). |
| `ModuleNotFoundError: No module named 'onnx'` | El venv no está activado o faltan dependencias: `source venv/bin/activate && pip install -r requirements.txt`. |
| `ninguna cara detectada` en todas las imágenes | El modelo está poco entrenado (por ejemplo, la prueba rápida). Entrena más épocas o baja `--confianza`. |
| La webcam no abre | Prueba con otro índice (`1`, `2`...) o comprueba que ningún otro programa la esté usando. |
| `Dataset images not found` | Falta el paso 2 (`dividir_dataset.py`). |
