# Marupeke Vision Studio

Aplicación de escritorio y simulación robótica para la detección automática, resolución y visualización de tableros **Marupeke** ($6\times 6$ a $10\times 10$) mediante **100 % Visión por Computador Clásica** (sin redes neuronales ni modelos de aprendizaje automático externos), desde cámara en directo o archivo de imagen.

![Marupeke Vision Studio - Robot VR](memoria_overleaf/figuras/12_gui_robot_vr.png)

## Modos y funcionalidades

1. **Realidad Aumentada (AR):** superpone en perspectiva la solución completa directamente sobre el tablero detectado.
2. **Tutor Paso a Paso (Pistas AR):** guía las deducciones lógicas una a una con explicaciones y resaltado de tripletes en perspectiva.
3. **Robot en Realidad Virtual (AR/VR):** un brazo robótico **Franka Panda** en 3D se renderiza en PyBullet *headless* y se compone en tiempo real sobre el vídeo de la cámara mediante estimación de pose 3D (`solvePnP`).
4. **Simulador 3D (PyBullet):** abre una simulación física completa *pick-and-place* donde el brazo Franka Panda recoge y coloca físicamente las piezas (`#`, `O`, `X`) sobre el tablero.
5. **Herramientas CV en vivo:**
   - **Inspector CV 2×2:** Pose/Flujo, Canny + Adaptativo, Homografía + Perfiles 1D y Mapa de Confianza.
   - **Tríada de ejes 3D y flujo óptico:** proyección PnP de ejes XYZ y vectores Lucas-Kanade.
   - **Telemetría óptica:** enfoque Laplaciano, uniformidad de iluminación 2D, confianza media e inclinación 3D.
   - **Detector visual de errores:** resalta en perspectiva infracciones de 3 símbolos iguales consecutivos (3-en-raya).

## Estructura del proyecto

| Archivo / Carpeta | Descripción |
| :--- | :--- |
| `marupeke_camera_app.py` | Aplicación principal de escritorio (Tkinter) con cámara en vivo y los 4 modos interactivos. |
| `marupeke_vision.py` | Pipeline de visión clásica: detección de contorno, estimación de cuadrícula $N\times N$, homografía, normalización 2D y clasificación de celdas. |
| `marupeke_solver.py` | Resolutor lógico mediante propagación de restricciones, *backtracking* y generación de explicaciones paso a paso. |
| `classical_cv_studio.py` | Telemetría óptica, tríada de ejes 3D + flujo óptico, detector de infracciones, tutor AR e Inspector CV 2×2. |
| `vr_robot_ar.py` | Motor de Robot en Realidad Virtual (AR/VR) con `solvePnP` y escena PyBullet *headless* sincronizada. |
| `pick_and_place.py` | Simulación robótica física completa *pick-and-place* del Franka Panda en PyBullet desde imagen o JSON. |
| `generate_sample_marupeke.py` | Generador de puzzles Marupeke válidos con solución única e imágenes de prueba sintéticas/foto. |
| `samples/` | Imágenes de ejemplo (`marupeke_6x6_clean.png`, `marupeke_6x6_colored_tight.png`, `marupeke_6x6_photo.jpg`). |
| `memoria_overleaf/` | Memoria técnica en LaTeX ([`main.tex`](memoria_overleaf/main.tex)), figuras y documento compilado ([`main.pdf`](memoria_overleaf/main.pdf)). |

## Requisitos

- **Python 3.10+**
- Dependencias principales:
  - `opencv-python`
  - `numpy`
  - `pillow`
  - `pybullet`
  - `tkinter` (incluido habitualmente con Python; en Ubuntu/Debian puede requerir `sudo apt install python3-tk`)

Instalación rápida de paquetes Python:

```bash
pip install opencv-python numpy pillow pybullet
```

## Uso rápido

### 1. Aplicación de escritorio (cámara en vivo o imagen)

```bash
python marupeke_camera_app.py
```

Opciones disponibles:

```bash
python marupeke_camera_app.py --camera 0 --width 1280 --height 720
python marupeke_camera_app.py --image samples/marupeke_6x6_photo.jpg
```

### 2. Simulador físico Franka Panda en PyBullet

```bash
python pick_and_place.py samples/marupeke_6x6_photo.jpg
```

Para probar solo la detección y resolución sin abrir la ventana de PyBullet:

```bash
python pick_and_place.py samples/marupeke_6x6_photo.jpg --dry-run
```

### 3. Generador de tableros de prueba

```bash
python generate_sample_marupeke.py
```

## Memoria técnica

La documentación detallada de la arquitectura, fundamentos matemáticos, pipeline de visión clásica y validación experimental está disponible en [`memoria_overleaf/main.pdf`](memoria_overleaf/main.pdf) (código fuente LaTeX en [`memoria_overleaf/main.tex`](memoria_overleaf/main.tex)).
