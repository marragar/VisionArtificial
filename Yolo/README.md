# Detección de emociones faciales con YOLOv8

Proyecto de Visión Artificial que entrena un modelo **YOLOv8** para detectar caras en una imagen y clasificar la emoción que expresan en una de 7 clases:

| ID | Clase       | Sufijo en los nombres de archivo |
|----|-------------|----------------------------------|
| 0  | Felicidad   | `HAP`                            |
| 1  | Ira         | `ANG`                            |
| 2  | Desagradado | `DIS`                            |
| 3  | Sorpresa    | `SOR`                            |
| 4  | Neutral     | *(sin sufijo)*                   |
| 5  | Triste      | `SAD`                            |
| 6  | Miedo       | `MIED`                           |

Se parte del modelo preentrenado `yolov8n.pt` (nano) y se hace *fine-tuning* con un dataset propio de ~2100 imágenes con la cara anotada en formato YOLO. Al terminar, el mejor modelo se valida y se exporta a **ONNX**.

## Estructura

```
Yolo/
├── README.md
├── COMO_PROBAR.md             # Guía paso a paso para entrenar y probar el modelo
├── data.yaml                  # Configuración del dataset para YOLO (rutas y clases)
├── requirements.txt           # Dependencias de Python
├── modelos/
│   └── yolov8n.pt             # Pesos preentrenados de partida (YOLOv8 nano)
├── scripts/
│   ├── corregir_etiquetas.py  # Corrige las clases de las etiquetas y anota las imágenes sin etiqueta
│   ├── dividir_dataset.py     # Separa el dataset fuente en train / val
│   ├── entrenar.py            # Entrena, valida y exporta el modelo a ONNX
│   └── probar.py              # Prueba el modelo con imágenes, vídeo o webcam
├── dataset/                   # (no se sube a git)
│   ├── fuente/                # Datos originales
│   │   ├── imagenes/<emocion>/  # Imágenes ordenadas por emoción
│   │   ├── etiquetas/           # Etiquetas YOLO (.txt), una por imagen
│   │   ├── etiquetas_backup/    # Etiquetas originales, antes de corregirlas
│   │   ├── autoetiquetadas.txt  # Imágenes anotadas automáticamente (conviene revisarlas)
│   │   └── sin_cara_detectada.txt # Imágenes sin anotar, excluidas del entrenamiento
│   ├── images/{train,val}/    # Imágenes ya divididas (las usa YOLO)
│   └── labels/{train,val}/    # Etiquetas ya divididas (las usa YOLO)
├── runs/                      # Resultados de los entrenamientos (no se sube a git)
└── venv/                      # Entorno virtual de Python (no se sube a git)
```

> YOLO localiza la etiqueta de cada imagen cambiando `images/` por `labels/` en su ruta, por eso las carpetas de `dataset/` deben llamarse exactamente `images` y `labels`.

### Formato de las etiquetas

Cada imagen `foto.jpg` tiene un `foto.txt` con una línea por cara:

```
<id_clase> <x_centro> <y_centro> <ancho> <alto>
```

con las coordenadas normalizadas entre 0 y 1.

## Uso rápido

```bash
source venv/bin/activate                 # activar SIEMPRE el venv antes de nada
python scripts/corregir_etiquetas.py     # 1. corregir las etiquetas (solo la primera vez)
python scripts/dividir_dataset.py        # 2. dividir en train / val
python scripts/entrenar.py               # 3. entrenar (100 épocas, 640 px)
python scripts/probar.py mi_foto.jpg     # 4. probar (o "0" para la webcam)
```

La instalación, la prueba rápida del entrenamiento, cómo interpretar los resultados y los problemas frecuentes están en **[COMO_PROBAR.md](COMO_PROBAR.md)**.

## Preparación del dataset

Las imágenes vienen de bancos de fotos y están ordenadas en una carpeta por emoción (`dataset/fuente/imagenes/<emocion>/`); casi todas contienen una sola cara. Las etiquetas originales tenían los IDs de clase desordenados (por un remapeo mal aplicado) y 447 imágenes sin cajas, así que `corregir_etiquetas.py` las arregla así:

1. **Clase según la carpeta.** Cada caja recibe el ID de la emoción de la carpeta en la que está su imagen (1801 etiquetas manuales corregidas).
2. **Anotación automática.** A las imágenes sin cajas se les detecta la cara con el detector Haar de OpenCV. La caja se ajusta al estilo de las anotaciones manuales (algo más alta y estrecha), porque con ese ajuste coincide con ellas en el 93 % de los casos (IoU > 0.5). Así se anotan 322 imágenes, listadas en `autoetiquetadas.txt`. Alguna caja puede estar mal, sobre todo en collages con varias caras.
3. **Imágenes descartadas.** En 162 imágenes no se detecta ninguna cara (caras de perfil, tapadas o dibujos). `dividir_dataset.py` las excluye del entrenamiento, porque usarlas como fondo enseñaría al modelo a ignorar caras. Están en `sin_cara_detectada.txt`; si las anotas a mano (por ejemplo, con [labelImg](https://github.com/HumanSignal/labelImg) o [CVAT](https://www.cvat.ai/)) se incluirán en la siguiente división.

Las etiquetas originales se guardan en `etiquetas_backup/`, y el script parte siempre de ellas, así que se puede volver a ejecutar sin problema.

Resultado: **2123 imágenes** (1869 train + 254 val) con este reparto de caras:

| Clase | Train | Val |
|---|---|---|
| Felicidad | 320 | 40 |
| Ira | 234 | 29 |
| Desagradado | 326 | 38 |
| Sorpresa | 274 | 40 |
| Neutral | 384 | 58 |
| Triste | 234 | 42 |
| Miedo | 203 | 24 |
