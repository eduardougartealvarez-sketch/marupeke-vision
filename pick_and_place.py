"""
Resolución automática de puzzles Marupeke mediante Visión por Computador +
Algoritmo Resolutor + Simulación Robótica (Franka Panda en PyBullet).

Flujo completo:
  1. Toma como entrada una foto o captura de un Marupeke sin resolver.
  2. Detecta el tablero, corrige perspectiva/iluminación y clasifica cada celda
     ('#', 'O', 'X', '.') con marupeke_vision.py.
  3. Resuelve el puzzle mediante propagación de restricciones + backtracking con
     marupeke_solver.py.
  4. El brazo robótico Franka Panda coloca físicamente las piezas en el tablero
     central de PyBullet hasta completar la solución.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pybullet as p
import pybullet_data

from marupeke_solver import (
    BLOCK,
    CIRCLE,
    CROSS,
    EMPTY,
    SolveResult,
    format_board,
    solve_marupeke,
    verify_solution,
)
from marupeke_vision import extract_board_from_image, save_debug_visualization

# ==========================================
# 1. CONFIGURACIÓN GEOMÉTRICA Y PARÁMETROS
# ==========================================
DEFAULT_GRID_SIZE = 6
BOARD_TOTAL_SIZE = 6 * 0.036   # 21.6 cm totales (idéntico al 6x6 original; se adapta a cualquier N)
BOARD_HALF = BOARD_TOTAL_SIZE / 2.0

# Alturas reducidas (piezas bajas y tabiques bajos)
BASE_HALF_H  = 0.005       # Base de 1.0 cm de grosor total (Z de 0.000 a 0.010 m)
WALL_HALF_H  = 0.003       # Tabiques bajos de 6 mm de alto (Z de 0.010 a 0.016 m)
PIECE_HALF_H = 0.008       # Piezas bajas de 1.6 cm de alto total (sobresalen 1 cm)

# Posiciones [X, Y] de las 4 cuadrículas dentro del espacio de trabajo del Panda
POS_CENTER_BOARD = [0.34,  0.00]   # Tablero destino NxN (Centro)
POS_BOX_SQUARES  = [0.59,  0.00]   # Caja NxN de Cuadrados Negros (Delante)
POS_BOX_CIRCLES  = [0.44,  0.28]   # Caja NxN de Círculos Azules (Derecha desde cámara frontal)
POS_BOX_CROSSES  = [0.44, -0.28]   # Caja NxN de Cruces 'X' Rojas (Izquierda desde cámara frontal)

# Alturas Z del efector final (las puntas de la pinza quedan ~11.2 mm por debajo de EE_LINK,
# de modo que a Z=0.0385 las puntas rozan la cara superior de la pieza en Z=0.026 sin chocar
# con las piezas vecinas en las minicajas adyacentes).
SAFE_Z  = 0.145            # Altura segura de transporte
PICK_Z  = 0.0385           # Altura de agarre por la cara superior (sin colisión lateral)
PLACE_Z = 0.0395           # Altura de suelta (base de la pieza a 1.5 mm del fondo, dentro de los tabiques)
GRASP_Z_OFFSET = 0.020     # Distancia vertical de EE_LINK al centro de la pieza (Z_piece = Z_ee - 0.020)

# Límites articulares y pose de reposo del Franka Panda
LOWER_LIMITS = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
UPPER_LIMITS = [ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973]
JOINT_RANGES = [ 5.8,     3.5,     5.8,     3.0,     5.8,     3.8,     5.8]
REST_POSES   = [ 0.0,    -0.6,     0.0,    -2.2,     0.0,     1.6,     0.8]
EE_LINK = 11               # Índice de panda_grasptarget


# ==========================================
# 2. CREACIÓN DE MINICAJAS Y PIEZAS
# ==========================================
def get_cell_xy(board_center: List[float], row: int, col: int, grid_size: int = DEFAULT_GRID_SIZE) -> Tuple[float, float]:
    """Devuelve la coordenada (X, Y) del centro de la minicaja (row, col)."""
    cell_size = BOARD_TOTAL_SIZE / float(grid_size)
    start_x = board_center[0] - BOARD_HALF + cell_size / 2.0
    start_y = board_center[1] - BOARD_HALF + cell_size / 2.0
    return start_x + row * cell_size, start_y + col * cell_size


def create_compartment_grid(
    center_xy: List[float],
    base_color: List[float],
    wall_color: List[float],
    grid_size: int = DEFAULT_GRID_SIZE,
) -> int:
    """Construye una cuadrícula NxN con N^2 minicajas físicas en lotes seguros para PyBullet."""
    cell_size = BOARD_TOTAL_SIZE / float(grid_size)
    wall_half_t = min(0.0015, cell_size * 0.045)
    q_id = [0, 0, 0, 1]

    items: List[Tuple[List[float], List[float], List[float]]] = []
    # 1. Placa base
    items.append((
        [BOARD_HALF + wall_half_t, BOARD_HALF + wall_half_t, BASE_HALF_H],
        [0, 0, BASE_HALF_H],
        base_color,
    ))

    wall_z = BASE_HALF_H * 2 + WALL_HALF_H

    # 2. Tabiques divisores en X e Y
    for i in range(grid_size + 1):
        offset = -BOARD_HALF + i * cell_size
        items.append((
            [wall_half_t, BOARD_HALF + wall_half_t, WALL_HALF_H],
            [offset, 0, wall_z],
            wall_color,
        ))
        items.append((
            [BOARD_HALF + wall_half_t, wall_half_t, WALL_HALF_H],
            [0, offset, wall_z],
            wall_color,
        ))

    # PyBullet puede producir SIGSEGV si createCollisionShapeArray recibe >16 formas (N>=7)
    max_shapes_per_body = 12
    body_ids: List[int] = []
    for start in range(0, len(items), max_shapes_per_body):
        batch = items[start : start + max_shapes_per_body]
        shape_types = [p.GEOM_BOX] * len(batch)
        half_extents = [item[0] for item in batch]
        frame_positions = [item[1] for item in batch]
        frame_orientations = [q_id] * len(batch)
        colors = [item[2] for item in batch]

        col_idx = p.createCollisionShapeArray(
            shapeTypes=shape_types,
            halfExtents=half_extents,
            collisionFramePositions=frame_positions,
            collisionFrameOrientations=frame_orientations,
        )
        vis_idx = p.createVisualShapeArray(
            shapeTypes=shape_types,
            halfExtents=half_extents,
            visualFramePositions=frame_positions,
            visualFrameOrientations=frame_orientations,
            rgbaColors=colors,
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_idx,
            baseVisualShapeIndex=vis_idx,
            basePosition=[center_xy[0], center_xy[1], 0],
        )
        p.changeDynamics(body_id, -1, lateralFriction=0.8, restitution=0.0)
        body_ids.append(body_id)

    return body_ids[0]


def set_piece_dynamics(body_id: int) -> None:
    """Aplica amortiguación y fricción para evitar rebotes o giros indeseados."""
    p.changeDynamics(
        body_id,
        -1,
        lateralFriction=1.0,
        rollingFriction=0.5,
        spinningFriction=0.5,
        linearDamping=0.5,
        angularDamping=0.95,
        restitution=0.0,
    )


def create_black_square_piece(pos_xyz: List[float], cell_size: float) -> int:
    """Crea un prisma cuadrado negro que encaja dentro de una minicaja."""
    half_side = cell_size * 0.30
    extents = [half_side, half_side, PIECE_HALF_H]
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=extents)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=extents, rgbaColor=[0.12, 0.12, 0.12, 1.0])
    body_id = p.createMultiBody(
        baseMass=0.03,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos_xyz,
    )
    set_piece_dynamics(body_id)
    return body_id


def create_circle_piece(pos_xyz: List[float], cell_size: float) -> int:
    """Crea un cilindro azul vertical bajo (símbolo 'O')."""
    radius = cell_size * 0.31
    col = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=PIECE_HALF_H * 2)
    vis = p.createVisualShape(
        p.GEOM_CYLINDER,
        radius=radius,
        length=PIECE_HALF_H * 2,
        rgbaColor=[0.10, 0.55, 0.95, 1.0],
    )
    body_id = p.createMultiBody(
        baseMass=0.03,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos_xyz,
    )
    set_piece_dynamics(body_id)
    return body_id


def create_cross_piece(pos_xyz: List[float], cell_size: float) -> int:
    """Crea una pieza en forma de 'X' roja baja."""
    half_len = cell_size * 0.33
    half_width = cell_size * 0.09
    extents = [half_len, half_width, PIECE_HALF_H]
    q1 = p.getQuaternionFromEuler([0, 0, math.pi / 4])
    q2 = p.getQuaternionFromEuler([0, 0, -math.pi / 4])
    color = [0.95, 0.25, 0.25, 1.0]

    col = p.createCollisionShapeArray(
        shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
        halfExtents=[extents, extents],
        collisionFramePositions=[[0, 0, 0], [0, 0, 0]],
        collisionFrameOrientations=[q1, q2],
    )
    vis = p.createVisualShapeArray(
        shapeTypes=[p.GEOM_BOX, p.GEOM_BOX],
        halfExtents=[extents, extents],
        visualFramePositions=[[0, 0, 0], [0, 0, 0]],
        visualFrameOrientations=[q1, q2],
        rgbaColors=[color, color],
    )
    body_id = p.createMultiBody(
        baseMass=0.03,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=pos_xyz,
    )
    set_piece_dynamics(body_id)
    return body_id


def create_piece_for_symbol(symbol: str, pos_xyz: List[float], cell_size: float) -> int:
    if symbol == BLOCK:
        return create_black_square_piece(pos_xyz, cell_size)
    if symbol == CIRCLE:
        return create_circle_piece(pos_xyz, cell_size)
    if symbol == CROSS:
        return create_cross_piece(pos_xyz, cell_size)
    raise ValueError(f"Símbolo sin pieza física asociada: {symbol}")


# ==========================================
# 3. CINEMÁTICA Y EJECUCIÓN DEL MARUPEKE
# ==========================================
def _step_sleep(speed: float, use_gui: bool) -> None:
    p.stepSimulation()
    if use_gui and speed > 0.0:
        time.sleep(1.0 / (480.0 * speed))


def move_arm(
    robot_id: int,
    target_pos: List[float],
    target_orn: Tuple[float, ...],
    steps: int = 32,
    speed: float = 1.0,
    use_gui: bool = True,
    pos_tol: float = 0.0025,
    max_settle_steps: int = 80,
) -> bool:
    """Interpola la trayectoria del efector final mediante cinemática inversa y converge al objetivo."""
    if not p.isConnected():
        return False
    curr_pos = p.getLinkState(robot_id, EE_LINK)[0]

    def _apply_ik(pos: List[float]) -> None:
        joint_poses = p.calculateInverseKinematics(
            robot_id,
            EE_LINK,
            pos,
            target_orn,
            lowerLimits=LOWER_LIMITS,
            upperLimits=UPPER_LIMITS,
            jointRanges=JOINT_RANGES,
            restPoses=REST_POSES,
            maxNumIterations=80,
            residualThreshold=1e-4,
        )
        for j in range(7):
            p.setJointMotorControl2(
                robot_id,
                j,
                p.POSITION_CONTROL,
                joint_poses[j],
                force=240,
                positionGain=0.35,
                velocityGain=1.0,
            )

    for step in range(1, steps + 1):
        if not p.isConnected():
            return False
        alpha = step / float(steps)
        interp_pos = [
            curr_pos[0] + alpha * (target_pos[0] - curr_pos[0]),
            curr_pos[1] + alpha * (target_pos[1] - curr_pos[1]),
            curr_pos[2] + alpha * (target_pos[2] - curr_pos[2]),
        ]
        _apply_ik(interp_pos)
        _step_sleep(speed, use_gui)

    # Esperar convergencia exacta al punto objetivo (evita soltar piezas en el aire)
    for _ in range(max_settle_steps):
        if not p.isConnected():
            return False
        ee_pos = p.getLinkState(robot_id, EE_LINK)[0]
        err = math.sqrt(
            (ee_pos[0] - target_pos[0]) ** 2
            + (ee_pos[1] - target_pos[1]) ** 2
            + (ee_pos[2] - target_pos[2]) ** 2
        )
        if err <= pos_tol:
            break
        _apply_ik(target_pos)
        _step_sleep(speed, use_gui)

    return True


def move_arm_to_rest(robot_id: int, steps: int = 40, speed: float = 1.0, use_gui: bool = True) -> None:
    """Devuelve suavemente el brazo a su pose de reposo para despejar la vista del tablero."""
    if not p.isConnected():
        return
    curr = [p.getJointState(robot_id, j)[0] for j in range(7)]
    for step in range(1, steps + 1):
        if not p.isConnected():
            return
        alpha = step / float(steps)
        for j in range(7):
            q = curr[j] + alpha * (REST_POSES[j] - curr[j])
            p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL, q, force=240)
        _step_sleep(speed, use_gui)


def control_gripper(
    robot_id: int,
    width: float,
    steps: int = 10,
    speed: float = 1.0,
    use_gui: bool = True,
) -> bool:
    """Abre o cierra los dedos de la pinza."""
    if not p.isConnected():
        return False
    for j in [9, 10]:
        p.setJointMotorControl2(robot_id, j, p.POSITION_CONTROL, width, force=60)
    for _ in range(steps):
        if not p.isConnected():
            return False
        _step_sleep(speed, use_gui)
    return True


def pick_and_place(
    robot_id: int,
    piece_id: int,
    dst_xy: Tuple[float, float],
    down_orn: Tuple[float, ...],
    speed: float = 1.0,
    use_gui: bool = True,
) -> bool:
    """Recoge la pieza piece_id de su minicaja actual y la deposita en dst_xy."""
    if not p.isConnected():
        return False
    actual_pos, _ = p.getBasePositionAndOrientation(piece_id)
    src_x, src_y = actual_pos[0], actual_pos[1]

    # 1. Aproximación sobre la minicaja de origen
    if not control_gripper(robot_id, 0.016, steps=5, speed=speed, use_gui=use_gui):
        return False
    if not move_arm(robot_id, [src_x, src_y, SAFE_Z], down_orn, steps=28, speed=speed, use_gui=use_gui):
        return False

    # 2. Descenso a la mitad superior que sobresale de la minicaja
    if not move_arm(robot_id, [src_x, src_y, PICK_Z], down_orn, steps=20, speed=speed, use_gui=use_gui):
        return False

    # 3. Sujeción estable sin inclinar la pieza ni golpear piezas vecinas
    grasp_cid = p.createConstraint(
        parentBodyUniqueId=robot_id,
        parentLinkIndex=EE_LINK,
        childBodyUniqueId=piece_id,
        childLinkIndex=-1,
        jointType=p.JOINT_FIXED,
        jointAxis=[0, 0, 0],
        parentFramePosition=[0, 0, GRASP_Z_OFFSET],
        childFramePosition=[0, 0, 0],
        childFrameOrientation=p.getQuaternionFromEuler([math.pi, 0, 0]),
    )
    if not control_gripper(robot_id, 0.004, steps=10, speed=speed, use_gui=use_gui):
        return False

    # 4. Elevación y transporte al tablero central
    if not move_arm(robot_id, [src_x, src_y, SAFE_Z], down_orn, steps=20, speed=speed, use_gui=use_gui):
        return False
    if not move_arm(robot_id, [dst_xy[0], dst_xy[1], SAFE_Z], down_orn, steps=30, speed=speed, use_gui=use_gui):
        return False

    # 5. Descenso y liberación dentro de la minicaja destino
    if not move_arm(robot_id, [dst_xy[0], dst_xy[1], PLACE_Z], down_orn, steps=22, speed=speed, use_gui=use_gui):
        return False
    p.removeConstraint(grasp_cid)
    p.resetBaseVelocity(piece_id, [0, 0, 0], [0, 0, 0])
    if not control_gripper(robot_id, 0.016, steps=10, speed=speed, use_gui=use_gui):
        return False
    if not move_arm(robot_id, [dst_xy[0], dst_xy[1], SAFE_Z], down_orn, steps=16, speed=speed, use_gui=use_gui):
        return False
    return True


def ejecutar_solucion_marupeke(
    robot_id: int,
    solve_result: SolveResult,
    piece_pools: Dict[str, List[int]],
    down_orn: Tuple[float, ...],
    preplace_initial: bool = False,
    speed: float = 1.0,
    use_gui: bool = True,
) -> bool:
    """
    Ejecuta la construcción y resolución del tablero Marupeke con el brazo robótico:
      - Fase 1: Cuadrados negros ('#') detectados en la foto.
      - Fase 2: Pistas iniciales ('O' y 'X') detectadas en la foto.
      - Fase 3: Celdas resueltas por el algoritmo en orden lógico de deducción.
    Si preplace_initial=True, las fases 1 y 2 ya están sobre el tablero y el robot
    ejecuta únicamente la Fase 3 (la resolución).
    """
    initial = solve_result.initial_board
    n = len(initial)
    pool_idx = {BLOCK: 0, CIRCLE: 0, CROSS: 0}
    status_uid = -1

    def update_status(text: str) -> None:
        nonlocal status_uid
        print(text)
        if use_gui and p.isConnected():
            kwargs = {"textColorRGB": [0.1, 0.1, 0.1], "textSize": 1.25}
            if status_uid >= 0:
                kwargs["replaceItemUniqueId"] = status_uid
            status_uid = p.addUserDebugText(text, [0.15, 0.0, 0.25], **kwargs)

    def place_symbol(r: int, c: int, sym: str) -> bool:
        pid = piece_pools[sym][pool_idx[sym]]
        pool_idx[sym] += 1
        dst_xy = get_cell_xy(POS_CENTER_BOARD, r, c, grid_size=n)
        return pick_and_place(robot_id, pid, dst_xy, down_orn, speed=speed, use_gui=use_gui)

    if not preplace_initial:
        # Fase 1: Cuadrados negros '#'
        blocks = [(r, c) for r in range(n) for c in range(n) if initial[r][c] == BLOCK]
        update_status(f"Fase 1/3: Colocando {len(blocks)} cuadrados negros (#)...")
        for i, (r, c) in enumerate(blocks, 1):
            print(f"  [{i}/{len(blocks)}] Bloque '#' -> ({r}, {c})")
            if not place_symbol(r, c, BLOCK):
                return False

        # Fase 2: Pistas iniciales 'O' y 'X'
        clues = [(r, c, initial[r][c]) for r in range(n) for c in range(n) if initial[r][c] in (CIRCLE, CROSS)]
        update_status(f"Fase 2/3: Colocando {len(clues)} pistas iniciales (O/X)...")
        for i, (r, c, sym) in enumerate(clues, 1):
            print(f"  [{i}/{len(clues)}] Pista '{sym}' -> ({r}, {c})")
            if not place_symbol(r, c, sym):
                return False

    # Fase 3: Solución calculada en orden de deducción
    moves = solve_result.move_order
    phase_label = "Resolviendo Marupeke" if preplace_initial else "Fase 3/3: Resolviendo Marupeke"
    update_status(f"{phase_label} ({len(moves)} piezas)...")
    for i, (r, c, sym) in enumerate(moves, 1):
        update_status(f"{phase_label}: [{i}/{len(moves)}] '{sym}' -> ({r}, {c})")
        if not place_symbol(r, c, sym):
            return False

    move_arm_to_rest(robot_id, steps=40, speed=speed, use_gui=use_gui)
    update_status(f"Marupeke {n}x{n} completado con exito!")
    return True


def render_board_snapshot(output_path: str | Path, width: int = 960, height: int = 720) -> Path:
    """Captura una imagen desde la cámara frontal-superior de PyBullet."""
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.42, 0.0, 0.0],
        distance=0.88,
        yaw=90,
        pitch=-58,
        roll=0,
        upAxisIndex=2,
    )
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=52.0, aspect=width / float(height), nearVal=0.05, farVal=3.0
    )
    _, _, rgba, _, _ = p.getCameraImage(
        width, height, view_matrix, proj_matrix, renderer=p.ER_TINY_RENDERER
    )
    rgba_arr = np.reshape(rgba, (height, width, 4)).astype(np.uint8)
    bgr = cv2.cvtColor(rgba_arr, cv2.COLOR_RGBA2BGR)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), bgr)
    return out


# ==========================================
# 4. SIMULACIÓN Y EJECUCIÓN PRINCIPAL
# ==========================================
def run_robot_simulation(
    solve_result: SolveResult,
    preplace_initial: bool = False,
    speed: float = 1.0,
    use_gui: bool = True,
    save_render: Optional[str] = None,
) -> Dict[Tuple[int, int], Tuple[str, float]]:
    """
    Inicializa PyBullet con el Franka Panda, genera las cajas de piezas y ejecuta
    la resolución del Marupeke. Devuelve un resumen de errores de colocación (en metros).
    """
    initial = solve_result.initial_board
    solution = solve_result.solution
    assert solution is not None

    grid_size = len(initial)
    cell_size = BOARD_TOTAL_SIZE / float(grid_size)

    p.connect(p.GUI if use_gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    if use_gui:
        # yaw=90: el tablero queda orientado igual que la foto (fila 0 arriba, col 0 izquierda)
        p.resetDebugVisualizerCamera(
            cameraDistance=0.92,
            cameraYaw=90,
            cameraPitch=-54,
            cameraTargetPosition=[0.42, 0.0, 0.0],
        )
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)

    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True)

    for j in range(7):
        p.resetJointState(robot_id, j, REST_POSES[j])

    # Crear las 4 cuadrículas de NxN con minicajas
    create_compartment_grid(
        POS_CENTER_BOARD,
        base_color=[0.93, 0.92, 0.85, 1.0],
        wall_color=[0.35, 0.35, 0.32, 1.0],
        grid_size=grid_size,
    )
    create_compartment_grid(
        POS_BOX_SQUARES,
        base_color=[0.82, 0.82, 0.82, 1.0],
        wall_color=[0.25, 0.25, 0.25, 1.0],
        grid_size=grid_size,
    )
    create_compartment_grid(
        POS_BOX_CIRCLES,
        base_color=[0.85, 0.90, 0.96, 1.0],
        wall_color=[0.30, 0.40, 0.55, 1.0],
        grid_size=grid_size,
    )
    create_compartment_grid(
        POS_BOX_CROSSES,
        base_color=[0.96, 0.86, 0.86, 1.0],
        wall_color=[0.55, 0.30, 0.30, 1.0],
        grid_size=grid_size,
    )

    z_spawn = BASE_HALF_H * 2 + PIECE_HALF_H + 0.0005

    # Si preplace_initial=True, generar las pistas iniciales directamente en el tablero central
    preplaced_bodies: Dict[Tuple[int, int], Tuple[str, int]] = {}
    if preplace_initial:
        for r in range(grid_size):
            for c in range(grid_size):
                sym = initial[r][c]
                if sym != EMPTY:
                    bx, by = get_cell_xy(POS_CENTER_BOARD, r, c, grid_size=grid_size)
                    bid = create_piece_for_symbol(sym, [bx, by, z_spawn], cell_size)
                    preplaced_bodies[(r, c)] = (sym, bid)

    # Generar únicamente las piezas necesarias en sus cajas de origen (acelera tableros hasta 10x10)
    needed_counts = {BLOCK: 0, CIRCLE: 0, CROSS: 0}
    if preplace_initial:
        for _, _, sym in solve_result.move_order:
            if sym in needed_counts:
                needed_counts[sym] += 1
    else:
        for r in range(grid_size):
            for c in range(grid_size):
                sym = solution[r][c]
                if sym in needed_counts:
                    needed_counts[sym] += 1

    squares_ids: List[int] = []
    circles_ids: List[int] = []
    crosses_ids: List[int] = []

    box_specs = [
        (BLOCK, POS_BOX_SQUARES, squares_ids),
        (CIRCLE, POS_BOX_CIRCLES, circles_ids),
        (CROSS, POS_BOX_CROSSES, crosses_ids),
    ]
    for sym, box_pos, id_list in box_specs:
        count = needed_counts[sym]
        for idx in range(count):
            r = idx // grid_size
            c = idx % grid_size
            px, py = get_cell_xy(box_pos, r, c, grid_size=grid_size)
            id_list.append(create_piece_for_symbol(sym, [px, py, z_spawn], cell_size))

    if use_gui:
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)

    for _ in range(40):
        p.stepSimulation()

    down_orn = p.getQuaternionFromEuler([math.pi, 0, 0])
    piece_pools = {BLOCK: squares_ids, CIRCLE: circles_ids, CROSS: crosses_ids}

    completed = ejecutar_solucion_marupeke(
        robot_id=robot_id,
        solve_result=solve_result,
        piece_pools=piece_pools,
        down_orn=down_orn,
        preplace_initial=preplace_initial,
        speed=speed,
        use_gui=use_gui,
    )

    # Asentar la simulación brevemente al terminar
    for _ in range(30):
        if p.isConnected():
            p.stepSimulation()

    # Verificar la posición física de todas las piezas en el tablero central
    placement_report: Dict[Tuple[int, int], Tuple[str, float]] = {}
    if completed and p.isConnected():
        # Recolectar todos los cuerpos por tipo
        all_by_sym = {
            BLOCK: squares_ids + [bid for sym, bid in preplaced_bodies.values() if sym == BLOCK],
            CIRCLE: circles_ids + [bid for sym, bid in preplaced_bodies.values() if sym == CIRCLE],
            CROSS: crosses_ids + [bid for sym, bid in preplaced_bodies.values() if sym == CROSS],
        }
        for r in range(grid_size):
            for c in range(grid_size):
                target_sym = solution[r][c]
                tx, ty = get_cell_xy(POS_CENTER_BOARD, r, c, grid_size=grid_size)
                min_dist = min(
                    math.hypot(
                        p.getBasePositionAndOrientation(bid)[0][0] - tx,
                        p.getBasePositionAndOrientation(bid)[0][1] - ty,
                    )
                    for bid in all_by_sym[target_sym]
                )
                placement_report[(r, c)] = (target_sym, min_dist)

        if save_render:
            saved = render_board_snapshot(save_render)
            print(f"Captura del tablero final en PyBullet guardada en: {saved}")

    if use_gui:
        while p.isConnected():
            p.stepSimulation()
            time.sleep(1.0 / 240.0)
    else:
        if p.isConnected():
            p.disconnect()

    return placement_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lee una foto de un Marupeke sin resolver, lo resuelve y hace que el robot Panda lo ejecute en PyBullet."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Ruta a la foto/imagen del Marupeke sin resolver (por defecto usa samples/marupeke_6x6_photo.jpg).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=None,
        help="Forzar tamaño N de cuadrícula NxN (por defecto: autodetección).",
    )
    parser.add_argument(
        "--board-json",
        default=None,
        help="Ruta a un JSON con initial_board (y opcionalmente solution/move_order) detectado por cámara.",
    )
    parser.add_argument(
        "--preplace-initial",
        action="store_true",
        help="Coloca las pistas iniciales directamente en el tablero y hace que el robot solo coloque las celdas resueltas.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Multiplicador de velocidad de la simulación GUI (ej. 2.0 = doble de rápido, 0 = sin espera).",
    )
    parser.add_argument(
        "--debug-image",
        default="debug_marupeke.png",
        help="Ruta donde guardar la imagen de depuración (detección + solución).",
    )
    parser.add_argument(
        "--save-render",
        default=None,
        help="Guardar una captura del resultado final del robot en PyBullet.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Ejecutar PyBullet en modo headless (DIRECT) sin ventana gráfica.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Solo ejecutar visión + resolutor sin abrir PyBullet.",
    )
    return parser.parse_args()


def _load_solve_from_json(json_path: Path) -> SolveResult:
    """Carga un tablero detectado (y su solución si ya viene calculada) desde JSON."""
    if not json_path.is_file():
        raise FileNotFoundError(f"No existe el archivo JSON del tablero: {json_path}")

    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    initial_board = data.get("initial_board")
    if not isinstance(initial_board, list) or not initial_board:
        raise ValueError("El JSON debe contener 'initial_board' como matriz cuadrada no vacía.")

    n = len(initial_board)
    if any(not isinstance(row, list) or len(row) != n for row in initial_board):
        raise ValueError("El campo 'initial_board' debe ser una matriz cuadrada N x N.")

    solution = data.get("solution")
    move_order = data.get("move_order")
    if solution is not None and move_order is not None and verify_solution(initial_board, solution):
        parsed_moves = [(int(r), int(c), str(sym)) for r, c, sym in move_order]
        return SolveResult(
            solved=True,
            initial_board=initial_board,
            solution=solution,
            move_order=parsed_moves,
            num_solutions=int(data.get("num_solutions", 1)),
        )

    return solve_marupeke(initial_board, check_unique=True)


def main() -> int:
    args = parse_args()

    if args.board_json:
        json_path = Path(args.board_json)
        print(f"[1/2] Cargando tablero detectado desde JSON: {json_path} ...")
        try:
            solve_res = _load_solve_from_json(json_path)
        except Exception as exc:
            print(f"[Error] No se pudo cargar el tablero JSON: {exc}", file=sys.stderr)
            return 1

        grid_size = len(solve_res.initial_board)
        print(format_board(solve_res.initial_board, f"\nTablero recibido ({grid_size}x{grid_size}):"))
        if not solve_res.solved or solve_res.solution is None:
            print(f"[Error] No se pudo resolver el tablero recibido: {solve_res.error}", file=sys.stderr)
            return 2

        assert verify_solution(solve_res.initial_board, solve_res.solution), "Error interno: solución inválida."
        print(format_board(solve_res.solution, "\nSolución a ejecutar en PyBullet:"))
        print(f"      Celdas deducidas a colocar: {len(solve_res.move_order)}")

        if args.dry_run:
            print("\n[Dry-run] Finalizado sin lanzar simulación PyBullet.")
            return 0

        print("\n[2/2] Iniciando simulación robótica en PyBullet...")
        report = run_robot_simulation(
            solve_result=solve_res,
            preplace_initial=args.preplace_initial,
            speed=args.speed,
            use_gui=not args.no_gui,
            save_render=args.save_render,
        )
        if report:
            max_err_mm = max(dist for _, dist in report.values()) * 1000.0
            print(f"Verificación física de colocación: {len(report)}/{grid_size**2} celdas OK (error máx = {max_err_mm:.2f} mm).")
        return 0

    default_sample = Path(__file__).resolve().parent / "samples" / "marupeke_6x6_photo.jpg"
    image_path = Path(args.image) if args.image else default_sample

    if not args.image:
        print(f"[Info] No se indicó imagen; usando ejemplo por defecto: {image_path}")
        print("       Uso: python pick_and_place.py <ruta_foto_marupeke.jpg>\n")

    if not image_path.is_file():
        print(f"[Error] No existe el archivo de imagen: {image_path}", file=sys.stderr)
        return 1

    # 1. VISIÓN POR COMPUTADOR: leer el tablero desde la foto
    print(f"[1/3] Analizando imagen: {image_path} ...")
    vision_res = extract_board_from_image(image_path, grid_size=args.grid_size)
    print(format_board(vision_res.board, f"\nTablero detectado ({vision_res.grid_size}x{vision_res.grid_size}):"))

    # 2. ALGORITMO RESOLUTOR: resolver el Marupeke
    print("\n[2/3] Resolviendo Marupeke...")
    solve_res = solve_marupeke(vision_res.board, check_unique=True)

    # Guardar imagen de depuración siempre (con o sin solución para facilitar diagnóstico)
    debug_out = save_debug_visualization(vision_res, args.debug_image, solution_board=solve_res.solution)
    print(f"      Visualización guardada en: {debug_out}")

    if not solve_res.solved or solve_res.solution is None:
        print(f"[Error] No se pudo resolver el tablero detectado: {solve_res.error}", file=sys.stderr)
        print("        Revisa la imagen de depuración para verificar la lectura de celdas.", file=sys.stderr)
        return 2

    assert verify_solution(vision_res.board, solve_res.solution), "Error interno: solución inválida."
    uniqueness_msg = "única" if solve_res.num_solutions == 1 else "múltiples soluciones (usando la primera válida)"
    print(format_board(solve_res.solution, f"\nSolución encontrada ({uniqueness_msg}):"))
    print(f"      Celdas deducidas a colocar: {len(solve_res.move_order)}")

    if args.dry_run:
        print("\n[Dry-run] Finalizado sin lanzar simulación PyBullet.")
        return 0

    # 3. SIMULACIÓN ROBÓTICA EN PYBULLET
    print("\n[3/3] Iniciando simulación robótica en PyBullet...")
    report = run_robot_simulation(
        solve_result=solve_res,
        preplace_initial=args.preplace_initial,
        speed=args.speed,
        use_gui=not args.no_gui,
        save_render=args.save_render,
    )

    if report:
        max_err_mm = max(dist for _, dist in report.values()) * 1000.0
        print(f"Verificación física de colocación: {len(report)}/{vision_res.grid_size**2} celdas OK (error máx = {max_err_mm:.2f} mm).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
