# Detector de Profundidad 3D por Cámara (sin LiDAR)

Aplicación ultra-optimizada de visión por computador que estima la profundidad y distancias 3D en tiempo real usando **únicamente una cámara RGB normal** (webcam, imagen o video), sin sensor LiDAR ni cámara estéreo.

Impulsada por **Depth Anything V2 Metric**, auto-ajustada automáticamente para cualquier arquitectura: **Apple Silicon (MPS FP16)**, **NVIDIA/AMD GPU (CUDA BF16/FP16 + TF32)**, **Intel XPU** y **CPU (x86_64 / ARM64)**.

## Optimizaciones de rendimiento

- **Auto-ajuste por arquitectura** ([runtime.py](depth_detector/runtime.py)): detecta tu GPU/CPU, selecciona la precisión óptima (`FP16`/`BF16`/`FP32`), configura hilos y resolución interna recomendada automáticamente (`518 px` en CUDA, `392 px` en MPS, `280 px` en CPU).
- **Preprocesado SIMD sin PIL**: redimensionado OpenCV + normalización directa en tensor sobre la GPU (~35-50% más rápido que el pipeline estándar).
- **Pipeline asíncrono multi-hilo** ([pipeline.py](depth_detector/pipeline.py)): captura de cámara sin buffer acumulado (`LatestFrameGrabber`) + inferencia en segundo plano (`AsyncDepthWorker`), manteniendo la interfaz y el ratón fluidos incluso en CPUs modestas.
- **Estabilizador temporal adaptativo**: suaviza el parpadeo en fondos estáticos pero reacciona al instante cuando un objeto se mueve (sin estelas/"ghosting").
- **Precalentamiento de kernels (`warmup`)**: elimina el tirón del primer frame.

## Núcleo matemático de precisión ([math_core.py](depth_detector/math_core.py))

- **Filtro Guiado RGB $O(N)$** (`F`, He et al.): alinea los bordes del mapa de profundidad a los contornos reales de la cámara RGB para eliminar el sangrado de bordes al reescalar (~31.5 FPS en MPS con filtro activo).
- **Filtro de Kalman de Velocidad Constante (`[z, v]`)**: rastrea el objeto más cercano sin retardo de fase, con **gating de Mahalanobis** contra fallos de 1 frame, varianza adaptativa ($\sigma_z \propto Z^2$) e **incertidumbre estadística en vivo (`± cm`)**.
- **Eliminación de plano de soporte por RANSAC 3D + SVD** (`G` o `--filter-plane`): ajusta el plano real de la mesa o el suelo ($\mathbf{n}\cdot \mathbf{P} + d = 0$) en 3D y lo descarta **preservando intactos los objetos colocados encima**.
- **Calibración métrica afín e inversa por Huber-IRLS** (`--calibrate-samples`): ajusta automáticamente $z_{\text{real}} = a z_{\text{raw}} + b$ o $z_{\text{real}} = \frac{z_{\text{raw}}}{\alpha + \beta z_{\text{raw}}}$ de forma robusta a errores humanos, reportando `RMSE` en cm y $R^2$.
- **Estimación local MAD + Gaussiana y propagación Jacobiana de error**: rechaza píxeles atípicos con `2.5 × MAD` y propaga exactamente la incertidumbre $\pm \sigma_D$ en la regla 3D punto a punto.
- **Ultra-precisión TTA por espejo horizontal** (`U` o `--tta`): promedia el frame original y su espejo en un único batch en GPU para reducir la asimetría espacial del ViT.

## Funcionalidades principales

- **Radar 2D Virtual estilo LiDAR** (`T`): vista cenital en tiempo real con anillos de distancia (`1m`, `2m`, `3m`, `4m`) y distancia mínima por sectores Izquierda / Centro / Derecha.
- **Regla 3D punto a punto con `± cm`** (`D` + clic): haz clic en 2 o más puntos para medir la distancia aproximada en el espacio 3D (`m` / `cm`) con incertidumbre propagada.
- **Medición inteligente del objeto más cercano** (`N` / `G`): segmenta el objeto físico más próximo, calcula su **distancia 3D real a la lente** ($\sqrt{X^2+Y^2+Z^2}$) con incertidumbre `± cm`, profundidad `Z`, tamaño aproximado (`cm`), dirección (`IZQ/CENTRO/DER`), **velocidad de acercamiento (`m/s`) y tiempo estimado de impacto (`TTC`)**.
- **Alerta de proximidad** (`A`) basada en el rastreador Kalman del objeto más cercano.
- **5 modos de vista** (`1`–`5`):
  1. Dividida (`RGB | Profundidad`)
  2. Solo mapa de profundidad
  3. Superposición RGB + Profundidad
  4. **Curvas de nivel cada 0.5 m** (topografía 3D sobre el video real)
  5. **Bokeh 3D en tiempo real** (modo Retrato por profundidad sin LiDAR)
- **Resolución IA ajustable en vivo** (`+` / `-`): cambia entre `224`, `280`, `336`, `392`, `448` y `518 px` sin reiniciar.
- **Calibración persistente por cámara** (`[` / `]` escala, `,` / `.` offset y `K` para guardar en `.depth_calibration.json`).
- **Capturas con datos crudos** (`S` guarda `.png` + matriz `.npy` de profundidad) y **grabación de video MP4** (`V`).

## Uso rápido

```bash
# Ejecutar en modo webcam en tiempo real (auto-detecta GPU/CPU y crea .venv si falta)
./start.sh
```

### Comandos útiles

```bash
# Medir velocidad real (FPS y ms) en tu máquina
./start.sh --benchmark

# Ver presets de modelos disponibles
./start.sh --list-models

# Usar modelo métrico de exteriores
./start.sh --model outdoor

# Forzar precisión o resolución específica
./start.sh --precision fp16 --inference-size 518

# Calibrar tu cámara con 2 o más distancias reales conocidas (ajusta a*z + b o inversa con Huber-IRLS)
./start.sh --calibrate-samples "0.60:0.50,1.25:1.05,2.40:2.05"

# Modo máxima precisión: TTA horizontal + resolución 518 px + filtro de plano 3D RANSAC
./start.sh --tta --inference-size 518 --filter-plane

# Procesar una imagen (ventana interactiva o guardado directo)
./start.sh --image foto.jpg
./start.sh --image foto.jpg --output resultado.png

# Procesar un archivo de video
./start.sh --video video.mp4
```

## Controles en la ventana

| Tecla / Acción | Función |
| --- | --- |
| **Clic izquierdo** | Fija marcador de distancia (2+ puntos trazan regla 3D) |
| **Mover ratón** | Muestra la distancia bajo el cursor en vivo |
| **Clic derecho** o `C` | Borra todos los marcadores |
| `1` – `5` | Cambia vista: Dividida / Profundidad / Overlay / Curvas 0.5m / Bokeh 3D |
| `T` | Activa / oculta el Radar 2D Virtual estilo LiDAR |
| `N` | Activa / oculta el rastreador Kalman y tarjeta del objeto más cercano (`± cm`) |
| `G` | Activa / desactiva el filtro de plano 3D RANSAC (ignora mesa/suelo preservando objetos encima) |
| `F` | Activa / desactiva el Filtro Guiado RGB de preservación de bordes |
| `U` | Activa / desactiva Ultra-precisión TTA (ensamble con espejo horizontal) |
| `D` | Activa / desactiva la regla de distancia 3D con incertidumbre propagada |
| `A` | Activa / desactiva la alerta de proximidad (`--alert-distance`) |
| `+` / `-` | Sube o baja la resolución interna de IA en tiempo real |
| `M` | Cambia la paleta de color (`TURBO`, `INFERNO`, `MAGMA`, `PLASMA`, `VIRIDIS`) |
| `[` / `]` / `,` / `.` / `R` / `K` | Ajusta escala `a` / offset `b` / Reinicia / Guarda calibración |
| `Espacio` | Pausa / reanuda |
| `S` | Guarda captura PNG + mapa de profundidad crudo `.npy` en `captures/` |
| `V` | Inicia / detiene grabación de video MP4 en `captures/` |
| `H` | Muestra / oculta el panel de ayuda |
| `Q` o `Esc` | Salir |

## Permisos de cámara en macOS

Si aparece un error al abrir la cámara `0`, habilita el permiso en **Ajustes del Sistema → Privacidad y seguridad → Cámara** para tu terminal o IDE.

## Tests

```bash
.venv/bin/pytest -v
```

## Estructura del proyecto

```text
.
├── depth_detector/
│   ├── __init__.py
│   ├── camera_app.py   # Visor OpenCV interactivo, HUD y modos de vista
│   ├── estimator.py    # Inferencia Depth Anything V2 + preprocesado SIMD
│   ├── geometry.py     # Radar 2D virtual, rastreador del objeto más cercano y efectos 3D
│   ├── math_core.py    # Filtro Guiado, Kalman 1D, RANSAC 3D+SVD, Huber-IRLS y propagación de error
│   ├── pipeline.py     # Captura asíncrona sin lag e inferencia en segundo plano
│   └── runtime.py      # Detección de arquitectura (CUDA / MPS / XPU / CPU) y ajuste automático
├── tests/              # Suite de pruebas unitarias, matemáticas y de integración
├── .github/workflows/  # CI automática con GitHub Actions
├── main.py             # CLI principal
├── start.sh            # Lanzador automático (crea .venv e instala dependencias si faltan)
├── pyproject.toml      # Metadatos del proyecto y configuración de pytest
├── requirements.txt    # Dependencias Python
└── LICENSE             # Licencia MIT
```

## Licencia

Distribuido bajo la licencia [MIT](LICENSE).
