<a id="readme-top"></a>

<div align="center">

<img src="memoria_overleaf/figuras/12_gui_robot_vr.png" alt="Marupeke Vision Studio — Modo Robot VR" width="760">

<br><br>

<h1>Marupeke Vision Studio</h1>

***Detección automática de tableros Marupeke ($6\times 6$ a $10\times 10$), Realidad Aumentada, Tutor lógico paso a paso, Robot en Realidad Virtual y simulación física Franka Panda en PyBullet mediante Visión por Computador 100 % Clásica.***

**[📄 Leer la memoria técnica UPM (PDF) →](memoria/memoria.pdf)** · **[📘 Versión previa Overleaf (PDF) →](memoria_overleaf/main.pdf)**<br>
<sub>Sin redes neuronales ni modelos de aprendizaje automático externos: OpenCV, NumPy, Tkinter y PyBullet.</sub>

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Visi%C3%B3n_Cl%C3%A1sica-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-IRLS_%26_Perfiles_1D-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![PyBullet](https://img.shields.io/badge/PyBullet-Franka_Panda_3D-E65100?style=flat-square)](pick_and_place.py)
[![Tkinter](https://img.shields.io/badge/Tkinter-Slate_Dark_Studio-1E293B?style=flat-square)](marupeke_camera_app.py)
[![Visión Clásica](https://img.shields.io/badge/Visi%C3%B3n-100%25_Cl%C3%A1sica-059669?style=flat-square)](#pipeline-cv)
[![LaTeX UPM](https://img.shields.io/badge/LaTeX-Memoria_UPM-008080?style=flat-square&logo=latex&logoColor=white)](memoria/memoria.tex)

<br>

[Acerca](#acerca) ·
[Modos](#modos) ·
[Pipeline CV](#pipeline-cv) ·
[Herramientas](#herramientas) ·
[Estructura](#estructura) ·
[Arquitectura](#arquitectura) ·
[Instalación](#instalacion) ·
[Ejecución](#ejecucion) ·
[Atajos](#atajos) ·
[Resultados](#resultados) ·
[Memoria](#memoria) ·
[Autor](#autor)

</div>

---

<a id="acerca"></a>
## Acerca del Proyecto

**Marupeke Vision Studio** es una aplicación de escritorio y simulación robótica que detecta, lee, resuelve y visualiza tableros **Marupeke** desde cámara en directo o archivo de imagen empleando únicamente **visión por computador clásica** (sin redes neuronales ni modelos externos).

En un tablero Marupeke de dimensión $N \times N$, cada casilla contiene un bloque sólido negro (`#`), una pista inicial de círculo (`O`) o cruz (`X`), o bien está vacía (`.`). El objetivo consiste en completar las celdas vacías con `O` o `X` sin formar **tres símbolos iguales consecutivos** (`O-O-O` o `X-X-X`) en horizontal, vertical ni en ninguna de las dos diagonales (los bloques `#` cortan las secuencias).

- **Autodetección de tamaño sin selector manual:** identifica automáticamente cuadrículas de **$6\times 6$ a $10\times 10$** en cámara en vivo (y de $4\times 4$ a $10\times 10$ en imagen estática cuando no se fuerza `--grid-size`).
- **Renderizado estricto sin falsos positivos:** cinco barreras consecutivas (desviación típica, contraste bruto, `peak_ratio`, `grid_score` y validación semántica) mantienen el vídeo completamente limpio cuando no hay ningún tablero válido en escena.
- **Cuatro modos de resolución integrados:** Realidad Aumentada (AR), Tutor lógico paso a paso, Robot Franka Panda en Realidad Virtual (AR/VR) compuesto sobre el vídeo real y simulador físico completo *pick-and-place* en PyBullet.

---

<a id="modos"></a>
## Modos de Resolución y Simulación

### 1. Realidad Aumentada (AR) y Tutor Paso a Paso

- **Realidad Aumentada (`render_ar_solution_overlay`):** proyecta inversamente en perspectiva la solución completa (`O` azules y `X` rojas con halo de contraste) sobre el cuadrilátero seguido en tiempo real.
- **Tutor Paso a Paso (`render_tutor_step_overlay`):** recorre `move_order` una deducción cada vez, conectando con un haz dorado el triplete causal en fila, columna o diagonal y mostrando la razón lógica en la barra inferior.

<table>
  <tr>
    <td width="50%"><img src="memoria_overleaf/figuras/05_modo_ar.png" alt="Superposición AR 6x6 en perspectiva"></td>
    <td width="50%"><img src="memoria_overleaf/figuras/06_modo_tutor.png" alt="Modo Tutor AR paso 1/25 resaltando triplete causal"></td>
  </tr>
  <tr>
    <td align="center"><sub>Solución AR en perspectiva (<code>05_modo_ar.png</code>)</sub></td>
    <td align="center"><sub>Tutor AR Paso 1/25 con triplete causal (<code>06_modo_tutor.png</code>)</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="memoria_overleaf/figuras/10_gui_ar.png" alt="Interfaz Marupeke Vision Studio con modo AR activo"></td>
    <td width="50%"><img src="memoria_overleaf/figuras/11_gui_tutor.png" alt="Interfaz Marupeke Vision Studio con modo Tutor activo"></td>
  </tr>
  <tr>
    <td align="center"><sub>GUI completa en modo AR (<code>10_gui_ar.png</code>)</sub></td>
    <td align="center"><sub>GUI en modo Tutor con explicación lógica (<code>11_gui_tutor.png</code>)</sub></td>
  </tr>
</table>

### 2. Robot en Realidad Virtual (AR/VR) y Simulador Físico Franka Panda (PyBullet)

- **Robot VR (`vr_robot_ar.py`):** estima la pose 3D del tablero mediante `cv2.solvePnPGeneric` (`SOLVEPNP_IPPE_SQUARE`, cuadrado virtual de `0.26 m`), sincroniza la cámara OpenCV con el sistema OpenGL de PyBullet y renderiza un **Franka Panda** en modo `p.DIRECT` sin suelo componiendo por máscara de segmentación (`seg >= 0`) sobre el frame real.
- **Simulador físico 3D (`pick_and_place.py`):** genera cuatro bandejas compartimentadas $N\times N$ (tablero central + cajas de `#`, `O`, `X`), ejecuta cinemática inversa con agarre por `p.createConstraint` y mide el error final milimétrico de colocación.

<table>
  <tr>
    <td width="50%"><img src="memoria_overleaf/figuras/07_modo_robot_vr.png" alt="Franka Panda 3D compuesto sobre el vídeo real en modo Robot VR"></td>
    <td width="50%"><img src="memoria_overleaf/figuras/08_simulador_pybullet.png" alt="Simulación física completa del Franka Panda en PyBullet"></td>
  </tr>
  <tr>
    <td align="center"><sub>Robot VR 3D sobre captura real (<code>07_modo_robot_vr.png</code>)</sub></td>
    <td align="center"><sub>Simulador físico PyBullet (<code>08_simulador_pybullet.png</code>)</sub></td>
  </tr>
</table>

---

<a id="pipeline-cv"></a>
## Pipeline de Visión por Computador Clásica

El núcleo visual (`marupeke_vision.py`) procesa cada frame sin ningún modelo neuronal:

1. **Segmentación multitécnica (`_extract_quad_candidates`):** umbral adaptativo Gaussiano invertido, bordes Canny dilatados (45/140) y umbral global de Otsu invertido con aproximación poligonal `approxPolyDP` y validación geométrica de convexidad y proporciones (`_is_valid_quad`).
2. **Perfiles 1D y estimación espectral de $N$ (`_compute_line_profiles_with_strength`):** combina *black-hat* morfológico estrecho ($1\times k$ y $k\times 1$) con gradientes direccionales Sobel ($+0.55\,|S|$) para detectar líneas finas sin saturarse en bloques `#`, evaluando $\text{score}(N) = \mu_{\text{picos}} + 0.45\min_{\text{picos}} - 1.45\,\mu_{\text{centros}}$.
3. **Normalización 2D de iluminación IRLS (`_normalize_illumination`):** ajusta iterativamente una superficie polinomial cuadrática sobre celdas claras (excluyendo `#`) y reescala por $250 / S(x,y)$.
4. **Clasificación invariante a escala (`classify_cell`):** detecta `#` (celda oscura completa o cuadrado sólido centrado), `.` (bajo contraste $P_{90}-P_5 < 32$ o tinta $< 1.5\,\%$) y distingue `O` frente a `X` en un lienzo $64\times 64$ combinando densidad radial, jerarquía de contornos `RETR_CCOMP` (agujero), solidez/circularidad, energía angular cardinal frente a diagonal y similitud coseno contra plantillas canónicas.
5. **Estabilización y seguimiento híbrido (`BoardTrackerController`):** votación mayoritaria en ventana deslizante de hasta 5 frames y seguimiento por flujo óptico piramidal Lucas-Kanade (`calcOpticalFlowPyrLK`) sobre esquinas Shi-Tomasi con homografía RANSAC validada por `verify_board_quad_present`.

<table>
  <tr>
    <td width="50%"><img src="memoria_overleaf/figuras/01_camara_original.png" alt="Fotograma original de la cámara 640x480"></td>
    <td width="50%"><img src="memoria_overleaf/figuras/02_deteccion_escaneo.png" alt="Detección automática 6x6 con marco AR"></td>
  </tr>
  <tr>
    <td align="center"><sub>Entrada original de cámara (<code>01_camara_original.png</code>)</sub></td>
    <td align="center"><sub>Detección automática 6×6 (<code>02_deteccion_escaneo.png</code>)</sub></td>
  </tr>
</table>

<p align="center">
  <img src="memoria_overleaf/figuras/04_pipeline_debug.png" alt="Pipeline diagnóstico en 3 paneles: contorno, tablero rectificado y solución" width="100%">
  <br>
  <sub>Salida diagnóstica en 3 paneles: detección del cuadrilátero, tablero rectificado con símbolos clasificados y solución calculada (<code>04_pipeline_debug.png</code>).</sub>
</p>

---

<a id="herramientas"></a>
## Herramientas de Análisis CV en Vivo

El módulo `classical_cv_studio.py` añade cuatro utilidades ópticas en tiempo real:

- **Inspector CV 2×2:** mosaico sincronizado con Pose 3D + Flujo Óptico, Segmentación Canny + Adaptativo, Homografía + Luz 2D + Perfiles 1D y Mapa de Confianza Geométrica.
- **Tríada de ejes 3D + flujo óptico:** proyección PnP de ejes `XYZ` (`0.095 m`) y vectores de desplazamiento Lucas-Kanade.
- **Detector visual de infracciones:** resalta en rojo cualquier secuencia de 3 símbolos iguales consecutivos (`ERROR NxN: 3 EN RAYA!`).
- **Telemetría óptica:** varianza Laplaciana (*Nítido* / *Aceptable* / *Borroso*), uniformidad 2D (*Uniforme* / *Sombra leve* / *Sombra fuerte*), confianza media e inclinación 3D.

<table>
  <tr>
    <td width="50%"><img src="memoria_overleaf/figuras/03_inspector_cv_2x2.png" alt="Mosaico 2x2 Inspector CV"></td>
    <td width="50%"><img src="memoria_overleaf/figuras/13_gui_inspector.png" alt="Inspector CV 2x2 integrado en la GUI"></td>
  </tr>
  <tr>
    <td align="center"><sub>Mosaico Inspector CV 2×2 (<code>03_inspector_cv_2x2.png</code>)</sub></td>
    <td align="center"><sub>Inspector CV integrado en la GUI (<code>13_gui_inspector.png</code>)</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="memoria_overleaf/figuras/02b_deteccion_ejes3d.png" alt="Tríada de ejes 3D y esquinas Shi-Tomasi"></td>
    <td width="50%"><img src="memoria_overleaf/figuras/09_detector_errores_3enraya.png" alt="Detector visual de error 3-en-raya O-O-O"></td>
  </tr>
  <tr>
    <td align="center"><sub>Ejes 3D (PnP) y puntos Shi-Tomasi (<code>02b_deteccion_ejes3d.png</code>)</sub></td>
    <td align="center"><sub>Detector de infracción 3-en-raya (<code>09_detector_errores_3enraya.png</code>)</sub></td>
  </tr>
</table>

---

<a id="estructura"></a>
## Estructura del Repositorio

```text
marupeke-vision/
├── README.md                          # Documentación principal (este archivo)
├── marupeke_camera_app.py             # GUI Tkinter (Slate-Dark Studio) y controlador multihilo (2061 líneas)
├── marupeke_vision.py                 # Pipeline 100 % clásico de visión por computador (1358 líneas)
├── marupeke_solver.py                 # Resolutor por propagación + backtracking + explicador (413 líneas)
├── classical_cv_studio.py             # Inspector CV 2×2, ejes 3D, telemetría, tutor y detector de errores (567 líneas)
├── vr_robot_ar.py                     # Motor Robot VR: solvePnP + PyBullet headless sin suelo (877 líneas)
├── pick_and_place.py                  # Simulador físico completo Franka Panda en PyBullet (863 líneas)
├── generate_sample_marupeke.py        # Generador de puzzles válidos y fotos sintéticas (218 líneas)
├── debug_marupeke.png                 # Salida diagnóstica sobre samples/marupeke_6x6_photo.jpg
├── debug_pybullet_final.png           # Render final alternativo de PyBullet (960×720)
├── samples/                           # Imágenes de prueba (clean, colored_tight y photo)
│   ├── marupeke_6x6_clean.png
│   ├── marupeke_6x6_colored_tight.png
│   └── marupeke_6x6_photo.jpg
├── memoria/                           # Memoria técnica con plantilla LaTeX UPM
│   ├── memoria.tex / config.tex
│   ├── memoria.pdf                    # Memoria compilada en formato UPM
│   ├── Imagenes/Logo_UPM.jpg
│   └── section/                       # Capítulos modulares (.tex)
└── memoria_overleaf/                  # Memoria original previa del repositorio
    ├── main.tex / main.pdf
    └── figuras/                       # 14 capturas experimentales (01..13)
```

---

<a id="arquitectura"></a>
## Arquitectura Concurrente

`MarupekeCameraApp` y `VirtualRobotAREngine` desacoplan captura, visión, renderizado 3D e interfaz en **cuatro hilos coordinados mediante `threading.Lock`**:

| Hilo | Responsabilidad | Detalle verificado en código |
| :--- | :--- | :--- |
| **Captura** | Lectura continua de webcam o imagen estática | `_capture_loop` sobre `cv2.VideoCapture` bajo `_frame_lock` |
| **Visión clásica** | Detección $6\times 6$–$10\times 10$, LK + RANSAC y caché | `_vision_loop` → `process_worker_frame`, cola de 5 lecturas y caché de 64 tableros |
| **PyBullet VR** | Cinemática inversa y render `ER_TINY_RENDERER` | Hilo propietario único `p.DIRECT` en `VirtualRobotAREngine._worker_loop` |
| **UI Tkinter** | Composición alpha y refresco de controles | `_ui_tick` cada `30 ms` en el hilo principal |

---

<a id="instalacion"></a>
## Requisitos e Instalación

- **Python 3.10+**
- **Paquetes Python** (`opencv-python`, `numpy`, `pillow`, `pybullet`) y **Tkinter** (`python3-tk` en Debian/Ubuntu).

> **Nota:** el repositorio no incluye un archivo `requirements.txt` con versiones fijadas; instala directamente las dependencias verificadas en los `import` de los módulos:

```bash
git clone https://github.com/eduardougartealvarez-sketch/marupeke-vision.git
cd marupeke-vision
pip install opencv-python numpy pillow pybullet
```

En distribuciones Debian/Ubuntu, si falta `tkinter`:

```bash
sudo apt install python3-tk
```

---

<a id="ejecucion"></a>
## Cómo Ejecutar

### 1. Aplicación de escritorio (cámara en vivo o imagen estática)

```bash
# Cámara por defecto (índice 0, 1280x720)
python marupeke_camera_app.py

# Seleccionando cámara y resolución
python marupeke_camera_app.py --camera 0 --width 1280 --height 720

# Cargando una imagen de ejemplo
python marupeke_camera_app.py --image samples/marupeke_6x6_photo.jpg
```

### 2. Simulador físico Franka Panda en PyBullet (`pick_and_place.py`)

```bash
# Ejecutar detección + resolución + simulación física GUI (usa samples/marupeke_6x6_photo.jpg por defecto)
python pick_and_place.py samples/marupeke_6x6_photo.jpg

# Solo visión + resolución sin abrir PyBullet
python pick_and_place.py samples/marupeke_6x6_photo.jpg --dry-run

# Modo headless sin ventana GUI, velocidad 2x y guardado de render final
python pick_and_place.py samples/marupeke_6x6_photo.jpg --no-gui --speed 2.0 --save-render debug_pybullet_final.png
```

### 3. Pipeline de visión por línea de comandos y generador de muestras

```bash
# Detectar y guardar imagen diagnóstica de 2 paneles (por defecto: debug_vision.png)
python marupeke_vision.py samples/marupeke_6x6_photo.jpg --debug-out debug_vision.png

# Generar nuevas muestras (clean, photo y colored_tight)
python generate_sample_marupeke.py --out-dir samples --grid-size 6 --seed 1

# Prueba rápida del resolutor lógico (solo biblioteca estándar de Python)
python marupeke_solver.py
```

---

<a id="atajos"></a>
## Atajos de Teclado (GUI)

Definidos en `MarupekeCameraApp._bind_shortcuts`:

| Tecla | Acción |
| :---: | :--- |
| `a` | Activar modo Solución en Realidad Aumentada (AR) |
| `t` | Activar modo Tutor Paso a Paso (Pistas AR) |
| `v` | Activar modo Robot en Realidad Virtual (AR/VR) |
| `i` | Alternar mosaico Inspector CV 2×2 |
| `e` | Alternar Ejes 3D (PnP) y Flujo Óptico Lucas-Kanade |
| `c` | Guardar captura PNG en `captures/` |
| `r` | Limpiar estado y reiniciar escaneo |
| `→` / `Espacio` | Avanzar al siguiente paso en modo Tutor AR |
| `←` | Retroceder al paso anterior en modo Tutor AR |

---

<a id="resultados"></a>
## Resultados y Estado de Verificación

### Verificado localmente en este entorno

- **Sintaxis de los 7 scripts `.py`:** validada con `ast.parse` sin errores.
- **Inventario gráfico:** 19 imágenes comprobadas (14 en `memoria_overleaf/figuras/`, 3 en `samples/`, `debug_marupeke.png` y `debug_pybullet_final.png`); no hay vídeos en el repositorio.
- **Resolutor lógico (`marupeke_solver.py`):** ejecutado localmente sobre el tablero $6\times 6$ reconocido en `01_camara_original.png` (`3` bloques `#`, `8` pistas, `25` celdas vacías): `solved=True`, solución única (`num_solutions=1`), `verify_solution=True`, **25 movimientos** en **`0.333 ms`**, primera deducción `"Evita 3 'O' en columna -> 'X' en (3, 1)"`.

### Documentado en el repositorio (no re-ejecutado localmente)

Las métricas siguientes proceden de [`memoria_overleaf/main.tex`](memoria_overleaf/main.tex) y coinciden con las lecturas visibles en las capturas de GUI/Inspector (`03`, `10`–`13`), pero **no se han re-ejecutado localmente** por ausencia de webcam física, X11, `opencv-python` y `pybullet` en el entorno de auditoría:

| Métrica | Valor documentado en el repo | Estado local |
| :--- | :--- | :--- |
| Resolución de cámara (`/dev/video0`) | `640 × 480 px` | No re-ejecutado (dimensiones confirmadas en `01_camara_original.png`) |
| Tamaño detectado | `6 × 6` (`grid_score = 0.925`) | No re-ejecutado (`Score 0.92` visible en `03_inspector_cv_2x2.png`) |
| Tiempo medio detección + lectura | `45.7 ms` / frame | No re-ejecutado |
| Nitidez (varianza Laplaciana) | `57.5` (*Aceptable*) | No re-ejecutado (*Aceptable* visible en GUI) |
| Uniformidad de iluminación 2D | `0.916` (*Uniforme*) | No re-ejecutado (*Luz: Uniforme* visible en GUI) |
| Inclinación 3D (`solvePnP`) | `59.0°` | No re-ejecutado (`3D: 59°` / `Tilt 59deg` visible en GUI) |
| Confianza geométrica media | `98.6 %` | No re-ejecutado (`Conf: 99%` visible en GUI) |
| Precisión física en PyBullet | `36/36` celdas, error máx. `1.39 mm` | No re-ejecutado |
| Batería automatizada `verify_pro.py` | 5 suites citadas en `main.tex` | **No verificado** (`verify_pro.py` no existe en el repositorio) |

---

<a id="memoria"></a>
## Memoria Técnica (Plantilla UPM)

La memoria completa adaptada a la plantilla LaTeX de la **Universidad Politécnica de Madrid** se encuentra en [`memoria/memoria.pdf`](memoria/memoria.pdf) (código fuente modular en [`memoria/memoria.tex`](memoria/memoria.tex) y [`memoria/section/`](memoria/section/)). La memoria previa incluida en el repositorio original permanece intacta en [`memoria_overleaf/main.pdf`](memoria_overleaf/main.pdf).

```bash
cd memoria
pdflatex -interaction=nonstopmode -halt-on-error memoria.tex
pdflatex -interaction=nonstopmode -halt-on-error memoria.tex
```

---

<a id="autor"></a>
## Autor

- **Eduardo Ugarte Álvarez** — [`eduardougartealvarez-sketch`](https://github.com/eduardougartealvarez-sketch)

<p align="right"><a href="#readme-top">Volver arriba ↑</a></p>
